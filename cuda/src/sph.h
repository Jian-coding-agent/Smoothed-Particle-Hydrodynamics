// ============================================================================
//  sph.h -- shared declarations for the CUDA port of the SPH solver (1.cpp)
//
//  The whole solver is templated on the scalar type `Real`:
//      Real = double  -> fp64 path (default, validates against the CPU build)
//      Real = float   -> fp32 path (fast, lower accuracy - see docs section 10)
//
//  Both instantiations are compiled into the executable by default; which one
//  runs is selected at start-up:
//      sph_cuda.exe --fp32        or      set SPH_PRECISION=fp32
//      sph_cuda.exe --fp64        or      set SPH_PRECISION=fp64   (default)
//  CMake can trim the build with -DSPH_ENABLE_FP64=OFF / -DSPH_ENABLE_FP32=OFF.
//
//  Design rules:
//   * arrays are component-major SoA, exactly like `double x[3][num]`;
//   * EVERY floating point literal in the physics is written Real(literal),
//     otherwise C++ promotion rules would silently turn parts of the fp32
//     path into fp64 (which on this GPU is 67x slower and defeats the point);
//   * the file is pure ASCII on purpose (cp936 locale -> C4819 noise).
// ============================================================================
#pragma once

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>

// On MSVC, <windows.h> (pulled in indirectly by CCCL/CUB) defines `near` and
// `far` as empty macros.  The cavity classification uses `near` as an ordinary
// identifier (k_cav_near, launch_cav_near), so the macro would erase it and the
// kernels would not compile.  Undefine them here, before any declaration.
#ifdef near
#undef near
#endif
#ifdef far
#undef far
#endif

// ---------------------------------------------------------------------------
// Runtime problem size.  Everything that used to be a compile-time constant
// (num / ntotal / solnum and the neighbour grid) now comes from the deck, so
// one binary runs any case.  The host fills s.d before the first launch; the
// kernels read it through the SphPtrsT they already receive.
//   [0, ntotal)        fluid       itype > 0
//   [ntotal, nall)     solid       itype < -10
//   [nall, num)        wall        -10 <= itype <= 0
// ---------------------------------------------------------------------------
struct SphDims
{
    int num;        // total particles (owned by this rank)
    int ntotal;     // fluid
    int solnum;     // solid
    int nall;       // fluid + solid
    int nwall;      // rigid
    int nx, ny, nz; // neighbour grid
    int ncell;
    double gx0, gy0, gz0;   // grid origin
    double cs;              // runtime cell edge = 3*h0*h_cap (variable-h grid)

    // ------------------------------------------------------------------
    // Domain decomposition (D1).  A rank owns [0, num) and may also hold a
    // copy of neighbouring ranks' boundary particles ("ghosts") in
    // [num, numP): first the ghost fluid, then the ghost solid, then the ghost
    // wall.  Ghosts are read by the physics kernels but never written: every
    // process loop is bounded by the owned counts above, so a ghost can never
    // race with the owner.  numP == num on a single-GPU run.
    // ------------------------------------------------------------------
    int numP;       // particles present in the arrays (num + ghosts)
    int gs0;        // first ghost-solid index (numP when there are none)
    int ngs;        // number of ghost solids
    // P11: the ghost solids come in two layers.  "Layer 1" are the ones the
    // current/reference box selects; they run their own constitution (so E2 is
    // gone) and therefore need their A3 partners, "layer 2", which are the solids
    // within 3h (reference configuration) of a layer-1 solid.  Layer 2 is only
    // ever read, never computed.  [gs0, gs0+ngs1) and [gs0+ngs1, gs0+ngs).
    int ngs1;       // layer-1 ghost solids (the ones that compute)
    int nsolC;      // solid slots that compute: solnum + ngs1
};

// ---------------------------------------------------------------------------
// The neighbour grid.  V2: the decomposed driver gives every rank the same grid
// the single-GPU run derives from the whole deck, so a particle is binned into
// exactly the same cell on every rank and in the reference run.  Without that,
// each rank derives its own origin from its own rows and the traversal order --
// hence the rounding -- depends on K.
// ---------------------------------------------------------------------------
struct SphGridBox
{
    double org[3] = { 0.0, 0.0, 0.0 };   // gx0, gy0, gz0
    int nx = 0, ny = 0, nz = 0;
    bool ok() const { return nx > 0 && ny > 0 && nz > 0; }
};

// ---------------------------------------------------------------------------
// Physical / scheme constants (1.cpp main())
// ---------------------------------------------------------------------------
#ifndef SPH_HSML
#define SPH_HSML   0.01
#endif
#ifndef SPH_DT
#define SPH_DT     0.00001
#endif
#define SPH_C0     48.0
#define SPH_LAMD   13333333.0
#define SPH_MUYOU  2222222.0
#define SPH_MAXV   30.0
#define SPH_PI_    3.141592653589793

// Neighbour grid: cell edge = 3*hsml, origin/dims computed from the deck.
#define SPH_CS    (3.0 * SPH_HSML)
#define SPH_PIA_STRIDE 12

// ---------------------------------------------------------------------------
// D1: the domain decomposition keeps a rank's ghost set complete by selecting
// every particle within 3h of its box, plus a skin (C9).  The skin is what the
// displacement trigger spends before a rebuild, so it is in metres; the default
// is one and a half smoothing lengths.
// ---------------------------------------------------------------------------
#define SPH_D1_SKIN_DEFAULT (1.5 * SPH_HSML)

// ---------------------------------------------------------------------------
// D1 exchange records (doubles per particle).  One record type per exchange
// point, holding only the fields the receiving kernels actually read (P9):
//
//   E1  fluid  x, vx, rho, SurFD                                    (8)
//   E1  solid  x, vx, rho, u                                        (10)
//   init solid/wall  A[9], vecn[3]                                  (12)
//
// The solid record carries the fp32 displacement u: a layer-1 ghost solid runs
// its own pass1_solid/constitution, and the fp32 F - I form is built from
// u_q - u_p.  Recomputing u = x - X0 on the ghost would round differently from
// the owner's compensated u, so it is exchanged exactly.  In fp64 u is unused
// (the kernel uses x - X0 there) and the three extra doubles are harmless.
//
// One exchange point per step is all that is left: E3 (fluid PIJW, identically
// zero) is gone (P8), and E2 is gone because the layer-1 ghost solids run their
// own constitution (P11) and therefore produce the very rho/Pia E2 used to ship.
//
// p and irho are pure functions of rho, so the receiving side rebuilds them
// with the identical expressions instead of paying two doubles per particle
// (launch_xch_fixup).
// ---------------------------------------------------------------------------
#define SPH_XCH_REC_F   8
#define SPH_XCH_REC_S   10
#define SPH_XCH_REC_ST  12

// P1: slots per fluid particle in the neighbour list.  This deck's worst fluid
// particle has 115 neighbours (mean 104); the build kernel counts what does not
// fit and the body kernel falls back to the fused traversal for that particle,
// so the value is a memory/speed trade-off and never a correctness limit.
#define SPH_FLIST_SLOTS 192

// ---------------------------------------------------------------------------
// which instantiations exist (CMake usually defines both)
// ---------------------------------------------------------------------------
#ifndef SPH_HAVE_FP64
#define SPH_HAVE_FP64 1
#endif
#ifndef SPH_HAVE_FP32
#define SPH_HAVE_FP32 1
#endif

// ---------------------------------------------------------------------------
// Device arrays.  Tensors are flat, component-major: M[(r*3+c)*SPH_NUM + i]
// matching 1.cpp's nine arrays A11..A33 / F11..F33 / ...
// ---------------------------------------------------------------------------
template <class Real>
struct SphPtrsT
{
    SphDims d;      // runtime sizes / grid, filled by the host before any launch
    Real* x;        // [3*NUM]
    Real* vx;       // [3*NUM]
    Real* X0;       // [3*NUM]
    Real* vecn;     // [3*NUM]
    Real* PIJW;     // [3*NUM]
    Real* SForce;   // [3*NUM]
    Real* dvxdt;    // [3*NUM]
    Real* viscos;   // [3*NUM]

    Real* rho;
    Real* irho;     // 1/rho, refreshed in k_prepare / k_constitution
    Real* rho0;
    Real* mass;
    Real* p;
    Real* itype;
    Real* SurF;
    Real* SurFD;
    Real* drhodt;
    // Per-particle smoothing length (fluid: h0*(rho0/rho)^(1/3), capped;
    // solids/walls: h0).  The neighbour grid uses cs = 3*h0*h_cap.
    Real* h;
    // Light-phase transport velocity (Rezavand 2020 Eq. 11-12): the correction
    // dv = vt_transport - v of every gas particle, component-major [3*NUM].
    // The multi-phase pass 1 writes this step's correction into vtn and reads
    // the previous step's from vt (the A = rho v (x) dv extra stress of the
    // neighbours), so no thread reads a slot another thread is writing; the
    // host swaps the two pointers after every step.  Liquid entries stay 0.
    Real* vt;       // [3*NUM]  previous step (read)
    Real* vtn;      // [3*NUM]  this step (written by pass 1, read by update_pos)
    // Multi-phase: per-particle sound speed of the phase EOS (liquid: frozen
    // mixture c_l / sqrt(1 - alpha); gas: sqrt(gamma (p + p_atm) / rho)),
    // refreshed by k_prepare.  Read only by the multi-phase pair kernel, so the
    // single-phase path never touches it.  See review/Claude/MULTIPHASE-2026-12-08.md.
    Real* c;
    // SPH_PHASE3: vapour volume fraction of a liquid particle (homogeneous
    // liquid-vapour mixture, 0 <= alpha <= alpha_max).  Solver state, carried by
    // the checkpoint.  SPH_CAV_ALPHA (single phase) uses the same array as its
    // numerical cavity marker; the two are mutually exclusive.
    Real* alpha;
    // Diagnostic only (Adami/legacy rigid walls): weighted sum of the fluid-wall
    // interface pressure PM and its kernel weight.  After pass1 the finalize
    // kernel turns p[q] into the contact pressure so the result writer can show
    // the fluid load on the pipes / impeller.  Never read by the physics.
    Real* wallW;

    Real* A;        // [9*NUM]
    Real* F;        // [9*NUM]
    Real* DFdt;     // [9*NUM]
    // Pia is stored array-of-structs: 12 Reals per solid particle (9 used + 3
    // padding) at index (p - NTOTAL).  12*sizeof(Real) is a multiple of 16, so a
    // neighbour's 3x3 stress can be fetched with 16-byte loads instead of nine
    // scattered 8-byte ones (pass2_solid is load bound).
    Real* Pia;      // [12*SOLNUM]

    // static per-solid pack: {X0[3], A[9], rho0, mass} at index (q - NTOTAL)
    // built once; turns 14 scattered loads per solid neighbour into 1-2 lines
    Real* solidPack; // [14*SOLNUM]

    // ------------------------------------------------------------------
    // A3: static solid pair list (see docs section 12).  The solid kernels
    // evaluate the kernel gradient at the *reference* positions, which never
    // change, so their neighbour set and per-pair weights are constants.  The
    // list is built once, from a cell list binned from X0 (review finding C1),
    // and stored slot-major (ELL, finding P2) instead of CSR: entry j of solid
    // particle k lives at
    //     e = j*SOLNUM + k        with  0 <= j < sCnt[k] <= swidth
    // so a warp walking step j touches 32 consecutive slots.  The nine tensor
    // components are stored in separate arrays (component c at c*L + e), which
    // makes each of those loads a contiguous 32-lane access.
    // ------------------------------------------------------------------
    int   npair;    // valid pairs stored (sum of sCnt), padding excluded
    int   swidth;   // ELL width: max sCnt[k]
    int   sw;       // swidth * SOLNUM (slot count = length of one component array)
    int*  sCnt;     // [SOLNUM]  valid entries of each solid particle
    int*  sQ;       // [sw]      partner particle index
    Real* sG;       // [3*sw]    w0 * gradW(X0_q - X0_p)   -> DFdt, PIJW
    Real* sB;       // [3*sw]    w0 * (A_p gradW)          -> F
    Real* sD;       // [3*sw]    w0 * (A_q (-gradW))       -> PIJW

    // ------------------------------------------------------------------
    // P1: per-fluid-particle neighbour list (fp64 only; the fp32 path is
    // traversal-bound and keeps the fused kernel).  Slot-major like A3:
    // slot j of fluid particle p is fnbr[j*NTOTAL + p].  Rebuilt every step
    // by k_fluid_nbr_build, in exactly the order the fused kernel would visit
    // the neighbours, so the summation order (and the bits) are unchanged.
    // fcnt[p] < 0 means "did not fit in fwidth" and the step falls back to the
    // fused traversal for that particle.
    // ------------------------------------------------------------------
    int*  fnbr;     // [fwidth*NTOTAL]
    int*  fcnt;     // [NTOTAL]
    int   fwidth;   // slots per particle (0 = list disabled)

    int* cellStart; // [NCELL+1]
    int* cellCur;   // [NCELL]
    int* cellSolid; // [NCELL] number of solid particles per cell
    int* cellFluid; // [NCELL] number of fluid particles per cell
    int* sorted;    // [NUM]

    // A4: float copy of the live positions, refreshed by k_update_pos (and once
    // after load_input).  The neighbour test uses it as a cheap pre-filter in
    // front of the exact Real test; see sph_neigh() for the margin argument.
    float* xf;      // [3*NUM]

    // fp32 accuracy support -- allocated for both precisions, used only when
    // Real = float (the fp64 path is untouched and stays bit-identical):
    Real* u;        // [3*NUM] displacement x - X0 of the solid-type particles
    Real* xc;       // [3*NUM] running compensation of the position/displacement sum
    Real* rhoc;     // [NUM]   running compensation of the density sum

    // ------------------------------------------------------------------
    // D1: global particle id of every local slot: the deck index for an owned
    // particle, the id it was copied from for a ghost.  nullptr on a
    // single-GPU run, where the local index IS the global id -- the two
    // kernels that need the reference solver's "higher indexed particle" rule
    // (the eta selection in pass1_fluid) then keep using the local index and
    // their behaviour is unchanged bit for bit.
    // ------------------------------------------------------------------
    int* gid;       // [NUM] (or [NUM_P] with ghosts)
};

// The reference solver's eta rule takes the SurFD of the *higher indexed* of
// the two particles (the second of the two assignments in 1.cpp wins, and the
// original always has i < j).  With DomainDecomposition a ghost slot is
// appended after every owned one, so the local index no longer reproduces the
// deck order; s.gid restores it.
template <class Real>
__device__ __forceinline__ int sph_pair_hi(const SphPtrsT<Real>& s, int p, int q)
{
    if (s.gid != nullptr)
        return (s.gid[p] > s.gid[q]) ? p : q;
    return (p > q) ? p : q;
}

// ---------------------------------------------------------------------------
// Three-phase (docs/THREEPHASE_PUMP.md): the phase is carried in `itype`,
// which already separates solid (-20), wall/rotor ([-10,0]) and fluid (>0).
// The fluid block is split into liquid (2) and gas (3), so every existing
// `itype > 0` dispatch keeps working without a new array or a new deck column.
// ---------------------------------------------------------------------------
template <class Real>
__device__ __forceinline__ bool sph_is_gas(const SphPtrsT<Real>& s, int q)
{
    return s.itype[q] > Real(2.5);
}
template <class Real>
__device__ __forceinline__ bool sph_is_liq(const SphPtrsT<Real>& s, int q)
{
    const Real t = s.itype[q];
    return t > Real(0.0) && t <= Real(2.5);
}

// ---------------------------------------------------------------------------
// Multi-phase model (SPH_PHASE3): liquid water carrying a vapour volume
// fraction (itype 2) and a discrete gas, air (itype 3), next to the solids.
// The algorithm and its references are in review/Claude/MULTIPHASE-2026-12-08.md.
// In short:
//   EOS       liquid  p = c_l^2 (rho_l - rho0),  rho_l = (rho - alpha rho_v)/(1 - alpha),
//                     floored at p_vap (gauge)
//             gas     p = p_atm ((rho/rho0)^gamma - 1)  (ideal gas, gauge), or the
//                     linear R20 form c_g^2 (rho - rho0) when SPH_C_GAS is given
//   pairs     acoustic (impedance) Riemann solver, Rezavand et al. 2020 Eq. 8,
//             for every pair; wall ghosts take the fluid's own phase
//   density   liquid: continuity; gas: normalised summation rho0 sigma/sigma0
//   gas       transport-velocity formulation (R20 Eq. 11-12)
//   tension   each particle's pressure in its own forces is max(p_i, p_f),
//             p_f = 5 kPa (tensile instability control with a floor)
//   voids     the support of a liquid particle is completed with vapour at
//             p_vap, that of a gas particle with the atmosphere (0 gauge)
//   vapour    alpha follows the vapour volume; Schnerr-Sauer (or relaxation)
//             transfer bounded by the equilibrium fraction
// 0 leaves every expression of the single-phase solver untouched, bit for bit.
// ---------------------------------------------------------------------------
extern int sph_phase3;
struct SphPhase3Params
{
    int    on = 0;
    double c_liq = SPH_C0;      // liquid sound speed (the build's c0)
    double p_atm = 101325.0;    // absolute ambient pressure [Pa]; the gauge zero
    double gas_gamma = 1.0;     // polytropic exponent of the gas (1 = isothermal)
    double c_gas_lin = 0.0;     // > 0: linear gas EOS with this c (R20 "same c")
    double rho_vap = 0.0173;    // saturated vapour density [kg/m3] (20 C)
    double alpha_max = 0.5;     // largest vapour volume fraction of a particle
    double cav_tau = 1.0e-4;    // relaxation time of the equilibrium transfer [s]
    int    cav_rp = 0;          // 1 = Schnerr-Sauer transfer rate
    double cav_n0 = 1.0e13;     // bubble number density [1/m3]
    double cav_cv = 1.0;        // vaporisation coefficient
    double cav_cc = 1.0;        // condensation coefficient
    double alpha_nuc = 4.19e-5; // nucleation volume fraction (R0 = 1 um at n0)
    int    tvf = 1;             // light-phase transport velocity
    double tvf_pb = 0.0;        // > 0: background pressure p_b [Pa]; 0: 4 rho0 c_g0^2
    double sigma0 = 0.0;        // lattice number density sum_j W_ij (incl. self)
    double dp = 0.0;            // a liquid within dp of p_vap borders vapour [Pa]; 0: max(1000, -p_vap/2)
    int    open = 1;            // 1: a liquid void may be the atmosphere (open tanks); 0: always vapour
    int    pb_tic = 1;          // 1: per-particle background max(0, pb_floor - p_i) (default)
    double pb_floor = 5000.0;   // its floor of the effective pressure [Pa]
    double pb_mom = -1.0;       // pb_tic == 0: constant background [Pa]; < 0: p_atm
};
void sph_set_phase3(const SphPhase3Params& P);
void sph_apply_phase3();
// Zhang et al. (2022) Eq. (20)-(22) solid-boundary penalty force (SPH_PENALTY).
void sph_set_penalty(int on, double hs, double scale);
void sph_apply_penalty();
// The wall extras (SPH_WALL_N, SPH_PENALTY) run in their own pass-1
// instantiation; this host mirror tells the launcher.
extern int sph_wallx_host;

// ---------------------------------------------------------------------------
// P13: Pia and solidPack hold one slot per *solid* particle, not one per index
// >= ntotal.  Owned solids take [0, solnum), the ghost solids [solnum, solnum +
// ngs); walls and ghost fluids take no slot at all.  Before this, a slot existed
// for every wall and every ghost fluid or wall, which is 92 MiB on the 1203k
// deck and about 1.5 GiB on the 19.3 M one.
// ---------------------------------------------------------------------------
template <class Real>
__device__ __forceinline__ bool sph_has_sol_slot(const SphPtrsT<Real>& s, int q)
{
    if (q >= s.d.ntotal && q < s.d.nall) return true;               // owned solid
    return q >= s.d.gs0 && q < s.d.gs0 + s.d.ngs;                   // ghost solid
}

template <class Real>
__device__ __forceinline__ int sph_sol_slot(const SphPtrsT<Real>& s, int q)
{
    return (q < s.d.nall) ? (q - s.d.ntotal)
                          : (s.d.solnum + (q - s.d.gs0));
}

// inverse of sph_sol_slot: the particle index that owns slot k.  The kernels that
// compute (A3 pair build, pass1_solid, constitution) are launched over slots so
// that the owned solids and the layer-1 ghosts are one contiguous range.
template <class Real>
__device__ __forceinline__ int sph_sol_particle(const SphPtrsT<Real>& s, int k)
{
    return (k < s.d.solnum) ? (s.d.ntotal + k) : (s.d.gs0 + (k - s.d.solnum));
}

// 2-wide vector type used to pull the Pia block with 16-byte loads
template <class Real> struct SphVec2T;
template <> struct SphVec2T<double> { typedef double2 type; };
template <> struct SphVec2T<float>  { typedef float2  type; };

typedef SphPtrsT<double> SphPtrsD;
typedef SphPtrsT<float>  SphPtrsF;

// ---------------------------------------------------------------------------
// Rounded add/multiply that the compiler must NOT fuse into an FMA.
// The neighbour-list membership test lands exactly on r = 3*hsml for a large
// part of the lattice, so the test is knife-edge; keeping the rounding
// explicit makes the fp64 pair set identical to direct_find().
// ---------------------------------------------------------------------------
__device__ __forceinline__ double sph_add_rn(double a, double b) { return __dadd_rn(a, b); }
__device__ __forceinline__ float  sph_add_rn(float a, float b)   { return __fadd_rn(a, b); }
__device__ __forceinline__ double sph_mul_rn(double a, double b) { return __dmul_rn(a, b); }
__device__ __forceinline__ float  sph_mul_rn(float a, float b)   { return __fmul_rn(a, b); }

// ---------------------------------------------------------------------------
// Device helpers -- verbatim transcriptions of the host functions in 1.cpp.
// ---------------------------------------------------------------------------
// 1/h and the kernel coefficients are compile-time constants: keep them out of
// the inner loop.  (FP64 division on this GPU is a software routine costing
// ~20-40 instructions -- 17 of them per neighbour visit was the hot spot.)
template <class Real>
__device__ __forceinline__ constexpr Real sph_inv_h()
{
    return Real(1.0) / (Real(1.5) * Real(SPH_HSML));
}

template <class Real>
__device__ __forceinline__ Real sph_kernel_q(Real q)
{
    const Real h = Real(1.5) * Real(SPH_HSML);
    const Real coe = Real(21.0) / (Real(256.0) * h * h * h * Real(SPH_PI_));
    if (q >= Real(0.0) && q <= Real(2.0))
        return coe * (Real(1.0) + Real(2.0) * q) * (Real(2.0) - q) * (Real(2.0) - q)
               * (Real(2.0) - q) * (Real(2.0) - q);
    return Real(0.0);
}

template <class Real>
__device__ __forceinline__ Real sph_dwdr_q(Real q)
{
    const Real h = Real(1.5) * Real(SPH_HSML);
    const Real coe = Real(42.0) / (Real(256.0) * h * h * h * h * Real(SPH_PI_));
    if (q >= Real(0.0) && q <= Real(2.0))
        return coe * ((Real(2.0) - q) * (Real(2.0) - q) * (Real(2.0) - q) * (Real(2.0) - q)
                      - Real(2.0) * (Real(1.0) + Real(2.0) * q) * (Real(2.0) - q)
                        * (Real(2.0) - q) * (Real(2.0) - q));
    return Real(0.0);
}

// The dwdr and dwdx kernels share the same polynomial; evaluating it once and
// reusing it for dwdr + the three dwdx components saves ~24 FP64 ops per
// neighbour visit (the kernel is arithmetic bound, see docs section 11).
template <class Real>
__device__ __forceinline__ Real sph_wq_coe()
{
    const Real h = Real(1.5) * Real(SPH_HSML);
    return Real(42.0) / (Real(256.0) * h * h * h * h * Real(SPH_PI_));
}

template <class Real>
__device__ __forceinline__ Real sph_wq(Real q)
{
    const Real coe = sph_wq_coe<Real>();
    if (q >= Real(0.0) && q <= Real(2.0))
        return coe * ((Real(2.0) - q) * (Real(2.0) - q) * (Real(2.0) - q) * (Real(2.0) - q)
                      - Real(2.0) * (Real(1.0) + Real(2.0) * q) * (Real(2.0) - q)
                        * (Real(2.0) - q) * (Real(2.0) - q));
    return Real(0.0);
}

// dx/dr is passed in as dx * (1/dr) so the caller can hoist the reciprocal
template <class Real>
__device__ __forceinline__ Real sph_dwdx_q(Real dx, Real q, Real inv_dr)
{
    const Real h = Real(1.5) * Real(SPH_HSML);
    const Real coe = Real(42.0) / (Real(256.0) * h * h * h * h * Real(SPH_PI_));
    if (q >= Real(0.0) && q <= Real(2.0))
        return coe * ((Real(2.0) - q) * (Real(2.0) - q) * (Real(2.0) - q) * (Real(2.0) - q)
                      - Real(2.0) * (Real(1.0) + Real(2.0) * q) * (Real(2.0) - q)
                        * (Real(2.0) - q) * (Real(2.0) - q))
               * (dx * inv_dr);
    return Real(0.0);
}

// 1.cpp defines max()/min() with if/else; keep the exact NaN/inf semantics.
template <class Real>
__device__ __forceinline__ Real sph_max(Real mi, Real mj) { return mi >= mj ? mi : mj; }
template <class Real>
__device__ __forceinline__ Real sph_min(Real mi, Real mj) { return mi >= mj ? mj : mi; }

// Cell index, with the same clamping as direct_find()
template <class Real>
__device__ __forceinline__ int sph_cell(const SphPtrsT<Real>& s, Real x, Real y, Real z)
{
    const Real inv = Real(1.0) / Real(s.d.cs);
    const SphDims& d = s.d;
    int ix = (int)floor((x - Real(d.gx0)) * inv); if (ix < 0) ix = 0; if (ix >= d.nx) ix = d.nx - 1;
    int iy = (int)floor((y - Real(d.gy0)) * inv); if (iy < 0) iy = 0; if (iy >= d.ny) iy = d.ny - 1;
    int iz = (int)floor((z - Real(d.gz0)) * inv); if (iz < 0) iz = 0; if (iz >= d.nz) iz = d.nz - 1;
    return (iz * d.ny + iy) * d.nx + ix;
}

// y = M * v  for the component-major 3x3 stored in M at particle i
template <class Real>
__device__ __forceinline__ void sph_matvec(const SphPtrsT<Real>& s, const Real* M, int i,
                                           Real v0, Real v1, Real v2,
                                           Real& y0, Real& y1, Real& y2)
{
    // C15: the tensors are numP-strided (owned + ghosts), not num-strided
    const int N = s.d.numP;
    y0 = M[0 * N + i] * v0 + M[1 * N + i] * v1 + M[2 * N + i] * v2;
    y1 = M[3 * N + i] * v0 + M[4 * N + i] * v1 + M[5 * N + i] * v2;
    y2 = M[6 * N + i] * v0 + M[7 * N + i] * v1 + M[8 * N + i] * v2;
}

// ---------------------------------------------------------------------------
// Kernels / launch wrappers (defined in sph_kernels.cu, instantiated for
// double and float there)
// ---------------------------------------------------------------------------
// A3 switch: 1 = use the static solid pair list (default), 0 = walk the cell
// list every step like before A3 (kept for A/B verification; SPH_SOLDDYN=1).
extern int sph_use_static_solid;
// A6 switch: 1 = the static list stores only the partner index (sQ) and the
// per-pair weights are recomputed from solidPack every step (default), so the
// list costs 4 B/pair instead of 88 B/pair; 0 = store sG/sB/sD like A3 did
// (kept for A/B verification and as the faster-but-fatter mode; SPH_A3_FULL=1).
// Both modes are bit-identical: the lean path evaluates the same expressions,
// in the same order, as k_solid_pair_fill did when it filled the arrays.
extern int sph_a3_lean;
// C12: the auto lean/fat decision must be the same on every rank of a D1 run,
// so the decomposed driver installs this hook.  build_solid_lists() offers its
// own fat size and gets back the agreed maximum (all ranks meet at the rank
// barrier); a null hook means "single rank, decide locally".
extern double (*sph_a3_fat_hook)(double fat_mb);
// M8: 1 = reflect only outward motion at the z = 1 plane (default), 0 = 1.cpp's
// unconditional flip (SPH_REFLECT=flip; the two agree on this deck)
extern int sph_reflect_guard;
// A5 switch: 1 = factored inner loop of pass1_fluid (default), 0 = the literal
// transcription of 1.cpp (kept for verification; SPH_LITERALFLUID=1).
extern int sph_fast_fluid_loop;
// P1 switch: 1 = two-phase fp64 pass1_fluid (default), 0 = fused traversal.
// Ignored in fp32, where the fused kernel is faster (SPH_FLUIDLIST=0).
extern int sph_use_fluid_list;
// S1: launch the fluid kernels over the *cell-sorted* order instead of the
// particle id, so the 32 lanes of a warp are spatially adjacent.  The
// per-particle summation order is unchanged (every particle still walks the
// same 27 cells in the same order), so the result is bit-identical.  -1 = auto
// (on in fp32, where the traversal is latency bound; off in fp64, where the
// two-phase list is faster).  SPH_SORTEDTHREADS=0/1 forces it.  Single-GPU path
// only: sorted[] also holds ghosts on a decomposed run.
extern int sph_sorted_threads;
// Solid wall box clamp (1.cpp:196).  The reference zeroes the velocity of a
// solid particle that lies on the tank floor or against a side wall; without it
// a structure in a dry region free-falls.  The default bounds follow the 3.7M
// case (floor z<=0.01, side walls y<=0.00 / y>=3.31); the 1.2M deck uses
// 0.01/0.00/1.31 and the 237k deck 0.01/0.01/0.49.  SPH_SOLDBOX="z,y0,y1"
// overrides, SPH_SOLDBOX=off disables the clamp.  Values are double because a
// float 0.01 is not 0.01 and loses the whole first lattice layer in fp64.
extern int sph_use_soldbox;
void sph_set_soldbox(int on, double z, double y0, double y1);
// ---------------------------------------------------------------------------
// Prescribed rotor (single-GPU path).  Every step, before the position update,
// the particles whose itype equals the rotor tag get the velocity of a rigid
// rotation about the given axis:
//     v = omega * (axis x (x - center))
// The pass1_fluid wall branch then uses the wall's velocity in the mirror term
// (a wall at rest is bit-identical to before) and accumulates the equal-and-
// opposite fluid force on rotor particles into a per-particle torque scratch.
// SPH_ROTOR="cx,cy,cz,ax,ay,az,omega", SPH_ROTOR_TAG=itype (default -3).
// Not supported on the decomposed (SPH_RANKS) path or with checkpoints.
// ---------------------------------------------------------------------------
void sph_set_rotor(int on, double cx, double cy, double cz,
                   double ax, double ay, double az, double omega, double tag);
void sph_set_rotor_torq(void* dev_ptr);
void sph_set_rotor_vecn0(void* dev_ptr);
void sph_apply_rotor();
// Re-copy the clamp to the current device's __device__ symbols (D1: one per
// rank, after cudaSetDevice; each device has its own copy).
void sph_apply_soldbox();
// ---------------------------------------------------------------------------
// Vacuum / vapour-cavity model (SPH_CAV; default off, and then byte-identical).
// See review/Claude/VACUUM-2026-12-04.md (C24-C26) and the pump note.
//
// The default EOS (k_prepare) clamps p < 0 to 0, so the liquid cannot carry
// tension, and every particle-free region (a void) is a free surface at the
// EOS zero, p = 0 gauge = 1 atm: the symmetric pair term treats the missing
// part of a kernel support as a void at -p_i.  That is right for a surface
// open to the air and wrong for a void with no path to the air (pump eye,
// casing, suction pipe), which is vapour at p_vap - p_atm ~ -99 kPa.  Lowering
// the clamp alone (mode 1, or SPH_P_VAP) does not change the pressure of a
// void; it only lets the liquid carry tension, the symmetric pair term then
// turns attractive (tensile instability), and the clumps open micro-voids that
// are still at 1 atm.
//
//   SPH_CAV=<p_cav>[,mode]  p_cav in Pa gauge (e.g. -99000).  mode 2 (default):
//                           vapour floor + vapour void; mode 1: floor only
//                           (for comparison: it fails, see above)
//   SPH_CAV_RHOMIN=<rho>    density floor of a class-V particle (default
//                           min(960, 1000 + p_cav/c0^2))
//   SPH_CAV_DP=<Pa>         smallest pair pressure in liquid under tension
//                           (default 1000)
//   SPH_CAV_EVERY=<n>       steps between two classifications (default 20)
//   SPH_CAV_REPORT=<n>      print the voxel counts and the vapour volume every
//                           n classifications (default: only the first)
//   SPH_CAV_DUMP=<file>     write the voxel masks at each printed report
//   SPH_CAV_AIR=x,y,z[;x,y,z...]  points that are air even though the space
//                           around them is closed (a tank with a lid): the
//                           flood also starts there
//   SPH_CAV_AIRBOX=x0,x1,y0,y1,z0,z1[;...]  (up to 8) boxes where the HEAD
//                           model applies: every void in them is air and all
//                           the liquid in them is class A.  Give every tank and
//                           pool open to the atmosphere one, down to where the
//                           pump's pipes begin: liquid in a tank cannot carry
//                           tension, and spray there must not close off
//                           "vapour" pockets.  Keep them clear of the pump.
//   SPH_CAV_OCC=<n>         fluid particles a 3x3x3 voxel block must hold for
//                           its centre voxel to count as liquid (default 9 of
//                           the 27 of a full block, 1..27)
//
// Which voids are air is decided geometrically, every SPH_CAV_EVERY steps: on a
// voxel grid (edge = hsml) the empty voxels connected to the boundary of the
// box (or to an SPH_CAV_AIR point, or inside an SPH_CAV_AIRBOX) are air -- the
// outside of the walls, the space above an open pool -- and every other empty
// voxel is vapour (and inside an SPH_CAV_AIRBOX all liquid is class A).  A
// voxel is occupied when a wall particle is in it or next
// to it (walls seal), or when the 3x3x3 block around it holds SPH_CAV_OCC fluid
// particles or more: liquid occupies, spray does not, so spray in an air space
// cannot close it off into "vapour" pockets.  Check the first "[cav]" report:
// a primed case should show almost no vapour.  A fluid particle within the
// kernel support of air is class A, every other one is class V.
//   EOS       class A: p = max(0, c0^2 (rho - 1000))  (HEAD)   k_prepare
//             class V: p = max(p_cav, c0^2 (rho - 1000))
//   momentum  HEAD pair term + (p_i + c)/rho_i sum_q V_q gradW: the truncated
//             support is completed with a void at pressure c.  c = p_cav at a
//             vapour void (class V, |SurFD| < 2.5); elsewhere c = -p_i (HEAD,
//             no change), except that for class V with the liquid around p
//             under tension c = min(-p_i, pmin - SPH_CAV_DP), so that every
//             pair force stays repulsive.  Class A always keeps c = -p_i: the
//             air next to it is at 0 gauge.               sph_cav_complete
//   walls     the ghost / mirror pressure of a wall pair enters the momentum
//             no lower than 0 for class A (no wall suction next to air) and
//             no lower than p_cav for class V, and counts in pmin
//   rho floor SPH_CAV_RHOMIN for class V, sph_rho_min for class A
// Mode 2 changes nothing where the liquid is in compression, away from a
// vapour void and with every wall ghost >= 0.  Single GPU only (the
// classification needs the whole domain); not combined with SPH_P_VAP,
// SPH_CAV_ALPHA or SPH_CAV_BC, which are the experiments it replaces.
// ---------------------------------------------------------------------------
struct SphVox
{
    int nx, ny, nz;          // voxels
    double ox, oy, oz;       // origin: the neighbour grid's, less half an edge
    double inv;              // 1 / voxel edge
};
struct SphAirBoxes           // SPH_CAV_AIRBOX
{
    int n;
    double b[8][6];          // x0 x1 y0 y1 z0 z1
};
extern int sph_cav_mode;            // host copy: 0 off, 1 floor only, 2 floor + void
void sph_set_cav(int mode, double p_cav, double rho_min, double dp);
// Re-copy the model to the current device (D1: per rank, after cudaSetDevice).
void sph_apply_cav();
void sph_cav_bind(const SphVox& v, unsigned char* d_near);
// occ and cnt must be zero on entry
template <class Real> void launch_cav_occupy(SphPtrsT<Real> s, const SphVox& v,
                                             unsigned char* occ, unsigned int* cnt,
                                             int thr, cudaStream_t st);
void launch_cav_seed(const SphVox& v, const unsigned char* occ, unsigned char* lab,
                     const SphAirBoxes& bx, cudaStream_t st);
void launch_cav_flood(const SphVox& v, const unsigned char* occ, unsigned char* lab,
                      int* changed, cudaStream_t st);
void launch_cav_near(const SphVox& v, const unsigned char* occ, const unsigned char* lab,
                     unsigned char* near, int R, const SphAirBoxes& bx, cudaStream_t st);
// C8: particles whose gradient-correction matrix fell back to the identity.
// Non-zero makes the fp32 displacement form (F - I) invalid; checked at start-up.
int gra_fallback_count();

template <class Real> void launch_cell_hist(SphPtrsT<Real> s, int* d_count, int* d_solid, int* d_fluid, cudaStream_t st);
// Prescribed rotor: v = omega * (axis x (x - center)) for itype == rotor tag,
// and the per-step reduction of the accumulated rotor torque (see sph_set_rotor).
// theta is the current rotation angle omega * (absolute step) * dt: k_rotor_v
// rotates the particles' initial surface normals by it so the mirror boundary
// condition follows the rotating geometry.
template <class Real> void launch_rotor_v(SphPtrsT<Real> s, Real theta, Real omega, Real dtheta, cudaStream_t st);
template <class Real> void launch_rotor_unrotate(SphPtrsT<Real> s, Real theta, cudaStream_t st);
void sph_set_nu(double nu);
// Artificial pair viscosity (interior, surface/wall).  Defaults are the two
// constants of the reference solver (2e-5 / 1e-3 m^2/s); SPH_ETA overrides them
// so that a micro-scale case can run on its physical SPH_NU alone.
void sph_set_eta(double eta_int, double eta_surf);
void sph_set_rotor_omega(double om);
// Angular acceleration of a prescribed rotor (SPH_ROTOR_RAMP), for the Adami
// wall acceleration a_w = alpha (axis x r) - omega^2 r_perp.  0 at full speed.
void sph_set_rotor_alpha(double al);
// 1 = dynamic boundary particles for rigid walls (Crespo et al. 2007).
void sph_set_wall_dbp(int on);
// 1 = Adami et al. (2012) generalized wall ghost state (thin-wall alternative).
void sph_set_wall_adami(int on);
// Optional cavitation / p_vap platform.  p_vap is the vapor-cavity pressure in
// Pa gauge (<= 0; 0 reproduces the shipped p>=0 free-surface clamp exactly).
// rho_min is the density floor of the continuity update (default 960).  The two
// are consistent when rho_min = 1000 + p_vap/c0^2; the host derives rho_min from
// SPH_P_VAP when SPH_RHO_MIN is not given.
void sph_set_p_vap(double p_vap);
void sph_set_rho_min(double rho_min);
// Numerical cavitation density for the alpha-seeded cavity particles (EoSB
// volume closure).  Default = rho_min (the old 4.5 % behaviour).
void sph_set_rho_cav(double rho_cav);
// 1 = impose the vapor pressure p_vap on the free-surface particles inside the
// pump cavity zone (a p_vap cavity boundary, i.e. the boundary half of the
// EoSB model).  0 = off (shipped behaviour).  Active only when p_vap < 0.
void sph_set_cav_bc(int on);
// 1 = alpha cavity marker: every particle inside the geometric seed radius
// (SPH_CAV_SEED_R, default 0.045 m around the eye; 0.105 m covers the casing)
// is marked as a numerical vapor cavity, given rho_cav and blended toward
// p_vap.  The open tank is outside the seed radius.
void sph_set_cav_alpha(int on);
void sph_set_cav_seed_r(double r);
// Relaxation time of the dynamic alpha cavitation source (seconds).
void sph_set_cav_tau(double tau);
// Variable-h cap: h_i/h0 is clamped to [1/cap, cap]; the grid cell is
// 3*h0*cap.  Default 1.5 (volume ratio up to 3.4x).
void sph_set_h_cap(double cap);
template <class Real> void launch_torq_reduce(const Real* torq, int num, double* out, cudaStream_t st);
// P15: device-wide CUB scan; d_tmp/	mp_bytes are the caller's scratch
void launch_cell_scan(int* d_cellStart, int* d_count, int ncell, int*& d_tmp,
                      size_t& tmp_bytes, cudaStream_t st);
void launch_cell_sort(const int* d_cellStart, int* d_sorted, int ncell,
                      const int* d_gid, cudaStream_t st);
template <class Real> void launch_cell_scatter(SphPtrsT<Real> s, int* d_cursor, cudaStream_t st);
template <class Real> void launch_count_pairs(SphPtrsT<Real> s, int* d_niac, cudaStream_t st);
template <class Real> void launch_nbr_count(SphPtrsT<Real> s, int* d_out, cudaStream_t st);
template <class Real> void launch_nbr_list(SphPtrsT<Real> s, int target, int* d_out, int* d_n, cudaStream_t st);

template <class Real> void launch_bench_loads(SphPtrsT<Real> s, Real* out, bool scatter, cudaStream_t st);
template <class Real> void launch_build_solid_pack(SphPtrsT<Real> s, cudaStream_t st);
// A4: refresh the float position copy the neighbour test pre-filters with
template <class Real> void launch_copy_xf(SphPtrsT<Real> s, cudaStream_t st);
// Seed the alpha cavity marker from the neighbour count (call after build_cells)
template <class Real> void launch_cavity_seed(SphPtrsT<Real> s, cudaStream_t st);
// A3: two passes over the reference configuration (count, then fill)
template <class Real> void launch_solid_pair_count(SphPtrsT<Real> s, int* d_cnt, cudaStream_t st);
template <class Real> void launch_solid_pair_fill(SphPtrsT<Real> s, int* d_cur, cudaStream_t st);
// P1: record the fluid neighbour lists, then run pass1_fluid over them
template <class Real> void launch_fluid_nbr_build(SphPtrsT<Real> s, cudaStream_t st);
template <class Real> void launch_pass1_fluid_over_list(SphPtrsT<Real> s, cudaStream_t st);
template <class Real> void launch_prepare(SphPtrsT<Real> s, cudaStream_t st);
// Shepard density filter over same-phase liquid neighbours (SPH_REINIT_EVERY):
//     rho_i <- sum_j m_j W_ij / sum_j (m_j / rho_j) W_ij        (j = i included)
// The new values go through a scratch array (drhodt), so no thread reads a
// density another thread has already overwritten.
template <class Real> void launch_density_reinit(SphPtrsT<Real> s, cudaStream_t st);
// Multi-phase: the gas density from the normalised summation rho0 sigma/sigma0
// (Rezavand 2020 Eq. 4), after the positions have moved.
template <class Real> void launch_gas_density(SphPtrsT<Real> s, cudaStream_t st);
// Z22 Eq. 15-17: fluid-solid Riemann along the wall normal + no-suction ghost.
void sph_set_wall_n(int on);
void sph_apply_wall_n();
template <class Real> void launch_pass1(SphPtrsT<Real> s, cudaStream_t st);
// individual kernels (used by the benchmark mode)
template <class Real> void launch_pass1_fluid(SphPtrsT<Real> s, cudaStream_t st);
template <class Real> void launch_pass1_solid(SphPtrsT<Real> s, cudaStream_t st);
template <class Real> void launch_pass2_fluid(SphPtrsT<Real> s, cudaStream_t st);
template <class Real> void launch_pass2_solid(SphPtrsT<Real> s, cudaStream_t st);
template <class Real> void launch_update_fluid(SphPtrsT<Real> s, cudaStream_t st);
template <class Real> void launch_update_wall(SphPtrsT<Real> s, cudaStream_t st);
template <class Real> void launch_finalize_wall_p(SphPtrsT<Real> s, cudaStream_t st);
template <class Real> void launch_update_solid(SphPtrsT<Real> s, cudaStream_t st);
template <class Real> void launch_update_pos(SphPtrsT<Real> s, cudaStream_t st);
template <class Real> void launch_constitution(SphPtrsT<Real> s, cudaStream_t st);
template <class Real> void launch_pass2(SphPtrsT<Real> s, cudaStream_t st);
template <class Real> void launch_update(SphPtrsT<Real> s, cudaStream_t st);

template <class Real> void launch_nor_sumvecn(SphPtrsT<Real> s, Real* d_sumvecn, cudaStream_t st);
template <class Real> void launch_nor_normalize(SphPtrsT<Real> s, Real* d_sumvecn, cudaStream_t st);
template <class Real> void launch_gra_correc(SphPtrsT<Real> s, Real* d_a, cudaStream_t st);
template <class Real> void launch_gra_invert(SphPtrsT<Real> s, Real* d_a, cudaStream_t st);

// ---------------------------------------------------------------------------
// D1: exchange kernels.  One gather kernel per record type packs the owned
// particles of a link into a device staging block, the host copies the whole
// block once, relays the peers' blocks with plain memcpy, and one scatter
// kernel per record type writes the ghost slots.  The staging block and the
// relocation lists are double even when the solver is fp32: the physics is
// fp32, the exchange keeps the exact float values in a double container (a
// float is exact in a double), and V2's byte-identity holds for both
// precisions.  See sph_kernels.cu.
// ---------------------------------------------------------------------------
template <class Real>
void launch_xch_gather(SphPtrsT<Real> s, int mode, const int* d_idx, const int* d_off,
                       int n, double* d_stage, cudaStream_t st);
template <class Real>
void launch_xch_scatter(SphPtrsT<Real> s, int mode, const int* d_idx, const int* d_off,
                        int n, const double* d_base, cudaStream_t st);
// TASK 2 / P9: rebuild 1/rho (and, for the ghost fluid block, p) after E1
// instead of sending either of them
template <class Real>
void launch_xch_fixup(SphPtrsT<Real> s, cudaStream_t st);
// C9: max |x - x_build| over the owned particles, as the IEEE bit pattern of a
// non-negative double so it can be reduced with atomicMax
template <class Real>
void launch_disp_max(const SphPtrsT<Real> s, const double* d_xbuild,
                     unsigned long long* d_max, cudaStream_t st);
// P17: drop the reduced maximum into a double slot (the tail of the E1 block)
void launch_disp_store(const unsigned long long* d_max, double* d_out, cudaStream_t st);
