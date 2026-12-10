// ============================================================================
//  sph_kernels.cu -- device kernels for the CUDA port of 1.cpp
//
//  Everything here is templated on Real (double / float); the launch wrappers
//  are explicitly instantiated for both types at the bottom of this file.
//
//  Architecture (see docs/CUDA_PORT_ANALYSIS.md):
//    * one thread per particle, each particle "gathers" its own half of every
//      pair interaction  ->  no atomics on the physics, no per-thread buffers,
//      no reduction passes at all;
//    * neighbour search = fixed uniform grid (same domain / cell size / clamp
//      rule as direct_find), 27 neighbour cells scanned per particle;
//    * every branch below is a literal transcription of the corresponding
//      block in 1.cpp (the pair symmetry that makes gather possible, and the
//      one quantity that is NOT symmetric -- eta -- are documented inline).
// ============================================================================
#include "sph.h"
#include <cub/cub.cuh>

// MSVC: CUB/CCCL pulls in <windows.h>, which defines `near` and `far` as empty
// macros.  The cavity classification below uses `near` as a parameter name, so
// the macros would erase it (sph.h undefines them, but it is included first).
#ifdef near
#undef near
#endif
#ifdef far
#undef far
#endif

// errors in this file are fatal: the host driver's CUDA_CHECK is not visible here
#define CUDA_CHECK(x)                                                          \
    do {                                                                       \
        cudaError_t err_ = (x);                                                 \
        if (err_ != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error: %s (%s:%d)\n",                         \
                    cudaGetErrorString(err_), __FILE__, __LINE__);              \
            exit(1);                                                            \
        }                                                                       \
    } while (0)
#define CUB_CHECK(x)                                                           \
    do {                                                                       \
        cudaError_t err_ = (x);                                                 \
        if (err_ != cudaSuccess) {                                              \
            fprintf(stderr, "CUB error: %s (%s:%d)\n",                          \
                    cudaGetErrorString(err_), __FILE__, __LINE__);              \
            exit(1);                                                            \
        }                                                                       \
    } while (0)
#define CUDA_FREE(p) do { cudaFree(p); (p) = nullptr; } while (0)

#define N (s.d.numP)

// C8: number of particles whose gradient-correction matrix is singular and fell
// back to A = I (k_gra_invert).  Declared here so the kernel below can bump it;
// the host reads it through gra_fallback_count().
static __device__ int sph_gra_fallbacks = 0;

// Solid wall box clamp (1.cpp:196 of the new case), see sph_set_soldbox().
// Kept in double: the comparison is `x <= threshold` against the particle
// position, and in fp64 a float threshold is not the number the reference
// compares against -- (float)0.01 = 0.00999999977648258, so the 1700 solid
// particles that sit exactly on z = 0.01 failed the test in the fp64 build while
// they passed it in fp32, and the two precisions did different physics.
__device__ double sph_soldbox_z  = 0.01;
__device__ double sph_soldbox_y0 = 0.00;
__device__ double sph_soldbox_y1 = 3.31;
__device__ int    sph_soldbox_on = 1;

// Vacuum / vapour-cavity model, see sph.h (SPH_CAV).  The defaults are the
// HEAD behaviour: off.
__device__ int    sph_cav_on     = 0;          // 0 off, 1 floor only, 2 floor + vapour void
__device__ double sph_cav_p      = -99000.0;   // Pa gauge
__device__ double sph_cav_rhomin = 957.03125;  // density floor of a class-V particle
__device__ double sph_cav_dp     = 1000.0;     // tension margin, see sph_cav_complete
// Voxel classification (k_cav_*): near[v] = 1 when voxel v is within the kernel
// support of an empty voxel connected to the outside (air).
__device__ SphVox         sph_vox;
__device__ unsigned char* sph_cav_near = nullptr;

// true = class V: the particle cannot see air within its kernel support, so
// any void it borders is vapour.  false = class A (air within reach).
__device__ __forceinline__ bool sph_cav_vapour(double x, double y, double z)
{
    const SphVox& v = sph_vox;
    int ix = (int)floor((x - v.ox) * v.inv);
    int iy = (int)floor((y - v.oy) * v.inv);
    int iz = (int)floor((z - v.oz) * v.inv);
    ix = ix < 0 ? 0 : (ix >= v.nx ? v.nx - 1 : ix);
    iy = iy < 0 ? 0 : (iy >= v.ny ? v.ny - 1 : iy);
    iz = iz < 0 ? 0 : (iz >= v.nz ? v.nz - 1 : iz);
    return sph_cav_near[((size_t)iz * v.ny + iy) * v.nx + ix] == 0;
}

// Prescribed rotor (single-GPU path), see sph_set_rotor() below and sph.h.
// Kept in double so the fp32 and fp64 builds rotate with the same parameters.
// Every step k_rotor_v sets v = omega * (axis x (x - center)) for the particles
// whose itype equals the rotor tag, and the pass1_fluid wall branch accumulates
// the equal-and-opposite fluid force on those particles into the torque scratch
// (torque about the axis, per particle, in N*m).
__device__ int    sph_rotor_on = 0;
__device__ double sph_rotor_cx = 0.0, sph_rotor_cy = 0.0, sph_rotor_cz = 0.0;
__device__ double sph_rotor_ax = 0.0, sph_rotor_ay = 0.0, sph_rotor_az = 1.0;
__device__ double sph_rotor_om = 0.0;
__device__ double sph_rotor_tag = -3.0;
// angular acceleration (SPH_ROTOR_RAMP); 0 at constant speed.  The host copy
// picks the fluid kernels: only the RAMP instantiations read it (see
// sph_wall_accel), so a run without a spin-up runs the HEAD kernels.
__device__ double sph_rotor_al = 0.0;
static double sph_rotor_al_host = 0.0;
// Physical (laminar) kinematic viscosity nu in m^2/s; 0 disables the term.
// Added *on top of* the artificial eta term in k_pass1_fluid / _body, in the
// same Shao & Lo (2003) Laplacian form (see the av accumulations there).
__device__ double sph_nu = 0.0;
// Artificial (Monaghan) pair viscosity, i.e. the two constants 1.cpp selects
// from |SurFD|: 2e-5 in a full neighbourhood, 1e-3 at a surface or wall.  They
// are a *numerical* viscosity calibrated for the 1 cm / 1 m dam-break and gate
// cases; at a 0.1 mm particle spacing they are 20x (bulk) to 1000x (wall) the
// kinematic viscosity of water, which swamps any micro-channel flow.  These
// globals can be overridden with SPH_ETA (see sph_set_eta) so that a
// micro-scale run is governed by the physical SPH_NU instead.  Defaults keep
// the reference values, so the shipped behaviour is unchanged.
__device__ double sph_eta_int  = 2e-5;
__device__ double sph_eta_surf = 1e-3;
// Dynamic boundary particles (Crespo, Gomez-Gesteira & Dalrymple 2007).
// 0 = legacy zero-order mirror wall (bit-identical to the shipped solver);
// 1 = rigid walls are real SPH particles with their own rho/p and a continuity
//     update, and the fluid-wall Riemann state uses that wall state.
__device__ int sph_wall_dbp = 0;
// Adami et al. (2012) generalized wall ghost state: per-fluid-particle ghost
// pressure p_g = p_i + rho_i (g - a_w).(r_g-r_i) and ghost velocity
// v_g = 2 v_w - v_i.  No wall density state; this is the thin-wall alternative
// to DBP.  Mutually exclusive with sph_wall_dbp.
__device__ int sph_wall_adami = 0;
// Cavitation / p_vap platform (optional; default reproduces the shipped
// p>=0 free-surface clamp and the rho>=960 floor exactly).  p_vap is a gauge
// pressure: -99 kPa is a 2.3 kPa absolute vapor cavity, i.e. the textbook
// cavitation plateau p = max(p_vap, c0^2 (rho-rho0)).
__device__ double sph_p_vap = 0.0;
__device__ double sph_rho_min = 960.0;
__device__ double sph_rho_cav = 960.0;
// 1 = p_vap cavity boundary on the pump-zone free surface (EoSB boundary half)
__device__ int sph_cav_bc = 0;
// 1 = alpha cavity marker seeded from a geometric radius around the eye
__device__ int sph_cav_alpha = 0;
__device__ double sph_cav_seed_r = 0.045;
// Dynamic alpha relaxation time: alpha -> alpha_eq on this time scale.
__device__ double sph_cav_tau = 2e-4;
// Variable-h cap: h_i/h0 in [1/cap, cap]; the grid cell is 3*h0*cap.
__device__ double sph_h_cap = 1.5;

// ---------------------------------------------------------------------------
// Multi-phase model (SPH_PHASE3): liquid water with a vapour volume fraction
// (itype 2) and air (itype 3).  The algorithm is summarised in sph.h and set out
// in review/Claude/MULTIPHASE-2026-12-08.md.  Nothing below is read unless the
// host turned the model on: every kernel that uses it takes a template switch,
// and the single-phase instantiations are the code from before the model.
// ---------------------------------------------------------------------------
int    sph_phase3 = 0;                   // host mirror (launchers, checkpoint flag)
int    sph_wallx_host = 0;               // host mirror: SPH_WALL_N or SPH_PENALTY
__device__ int    sph_mp_on   = 0;
__device__ double sph_mp_cl   = SPH_C0;  // liquid sound speed
__device__ double sph_mp_patm = 101325.0;// absolute ambient pressure (the gauge zero)
__device__ double sph_mp_gam  = 1.0;     // polytropic exponent of the gas
__device__ double sph_mp_clin = 0.0;     // > 0: linear gas EOS c^2 (rho - rho0)
__device__ double sph_mp_rhov = 0.0173;  // saturated vapour density
__device__ double sph_mp_amax = 0.5;     // largest vapour fraction of a particle
__device__ double sph_mp_relax = 0.0;    // exp(-dt/tau): relaxation transfer factor
__device__ int    sph_mp_rp   = 0;       // 1 = Schnerr-Sauer transfer rate
__device__ double sph_mp_rbk  = 0.0;     // 3/(4 pi n0): R_B^3 = rbk alpha/(1-alpha)
__device__ double sph_mp_cv   = 1.0;     // vaporisation coefficient
__device__ double sph_mp_cc   = 1.0;     // condensation coefficient
__device__ double sph_mp_anuc = 4.19e-5; // nucleation volume fraction
__device__ int    sph_mp_tvf  = 0;       // light-phase transport velocity
__device__ double sph_mp_pb   = 0.0;     // its background pressure p_b [Pa]
__device__ double sph_mp_isig = 0.0;     // 1/sigma0, the lattice number density
__device__ double sph_mp_dp   = 1000.0;  // p_i < p_vap + dp counts as cavitating
__device__ int    sph_mp_open = 1;       // 0: the liquid has no open surface, every void is vapour
__device__ double sph_mp_pbm  = 101325.0;// constant background of the momentum equation (sph_mp_pbt == 0)
__device__ int    sph_mp_pbt  = 1;       // 1: per-particle background max(0, pfl - p_i) (TIC)
__device__ double sph_mp_pfl  = 5000.0;  // its floor of the effective pressure
// Zhang et al. (2022) wall extras, compiled into their own pass-1 instantiation
// (XM bit 2): the fluid-solid Riemann along the wall normal with a no-suction
// ghost (Eq. 15-17, SPH_WALL_N) and the penalty force (Eq. 20-22, SPH_PENALTY).
// sph_penalty_c is the 0.01 hs/hf coefficient, sph_penalty_invhs is 1/hs.
__device__ int    sph_wall_n = 0;
__device__ int    sph_penalty_on = 0;
__device__ double sph_penalty_c = 0.01;
__device__ double sph_penalty_invhs = 200.0;   // 1/hs for hs = 5 mm

// Gas EOS, gauge pressure: the ideal gas p = p_atm ((rho/rho0)^gamma - 1), whose
// sound speed is c^2 = gamma (p + p_atm)/rho (isothermal, gamma = 1: c^2 =
// p_atm/rho0, 290.6 m/s for air at 1.2 kg/m3); or, with SPH_C_GAS, the linear
// weakly compressible form c^2 (rho - rho0) of Rezavand et al. (2020).
template <class Real>
__device__ __forceinline__ void sph_mp_gas_eos(Real rho, Real rho0, Real& p, Real& c)
{
    if (sph_mp_clin > 0.0)
    {
        const Real cg = Real(sph_mp_clin);
        p = cg * cg * (rho - rho0);
        c = cg;
        return;
    }
    const Real pa = Real(sph_mp_patm);
    const Real ratio = rho / rho0;
    if (sph_mp_gam == 1.0)
    {
        p = pa * (ratio - Real(1.0));
        c = sqrt(pa / rho0);
    }
    else
    {
        const Real g = Real(sph_mp_gam);
        const Real pr = pow(ratio, g);
        p = pa * (pr - Real(1.0));
        c = sqrt(g * pa * pr / rho);
    }
}

// Liquid EOS of the homogeneous liquid-vapour mixture.  A particle of density
// rho (mass over volume) holds the vapour fraction alpha at the saturated vapour
// density, so its liquid is at rho_l = (rho - alpha rho_v)/(1 - alpha) and
//     p = c_l^2 (rho_l - rho0),  floored at p_vap,
// with the frozen mixture sound speed c = c_l/sqrt(1 - alpha).  For alpha = 0
// this is the single-phase EOS (rho0 = 1000) bit for bit.  praw is the pressure
// before the floor: below p_vap the liquid is in tension and vaporises.
template <class Real>
__device__ __forceinline__ Real sph_mp_liq_praw(Real rho, Real rho0, Real a)
{
    const Real cl = Real(sph_mp_cl);
    const Real rl = (a > Real(0.0)) ? (rho - a * Real(sph_mp_rhov)) / (Real(1.0) - a) : rho;
    return cl * cl * (rl - rho0);
}

// The density of a particle whose liquid sits at the saturation pressure, and
// the vapour fraction at which a particle of density rho has p = p_vap:
//     rho = (1 - alpha) rho_sat + alpha rho_v   ->   alpha_eq.
template <class Real>
__device__ __forceinline__ Real sph_mp_rho_sat(Real rho0)
{
    const Real cl = Real(sph_mp_cl);
    return rho0 + Real(sph_p_vap) / (cl * cl);
}
template <class Real>
__device__ __forceinline__ Real sph_mp_alpha_eq(Real rho, Real rsat)
{
    Real a = (rsat - rho) / (rsat - Real(sph_mp_rhov));
    const Real amax = Real(sph_mp_amax);
    if (a > amax) a = amax;
    return (a > Real(0.0)) ? a : Real(0.0);
}

// Pressure, sound speed and smoothing length of fluid particle i from its
// density (and vapour fraction).  The smoothing length uses the particle's own
// rest density, so the gas at rest keeps h0.
template <class Real>
__device__ __forceinline__ void sph_mp_state(SphPtrsT<Real>& s, int i)
{
    const Real r = s.rho[i], r0 = s.rho0[i];
    Real p, c;
    if (sph_is_gas(s, i))
    {
        sph_mp_gas_eos(r, r0, p, c);
    }
    else
    {
        // The liquid holds any pressure down to p_vap: below the ambient is
        // physical here (a siphon, the pump eye, water hanging under a lid).
        // A surface particle with no neighbour beyond it (truncated support,
        // |SurF| < 2.5, the previous pass 1) that carries no vapour borders
        // the atmosphere the deck left implicit, and keeps the single-phase
        // free surface p >= 0 against the tensile instability -- unless the
        // deck has no open liquid surface (SPH_MP_OPEN=0), where every void is
        // vapour.  Next to gas, walls or other liquid the support is full.
        const Real a = s.alpha[i];
        p = sph_mp_liq_praw(r, r0, a);
        Real pmin = Real(sph_p_vap);
        const Real sf = s.SurFD[i];
        if (sph_mp_open != 0 && a == Real(0.0) && fabs(sf) < Real(2.5) && pmin < Real(0.0))
            pmin = Real(0.0);
        if (p < pmin) p = pmin;
        c = Real(sph_mp_cl) / sqrt(Real(1.0) - a);
    }
    s.p[i] = p;
    s.c[i] = c;
    s.irho[i] = Real(1.0) / r;
    Real hh = Real(SPH_HSML) * pow(r0 / r, Real(1.0 / 3.0));
    const Real hmax = Real(SPH_HSML) * Real(sph_h_cap);
    const Real hmin = Real(SPH_HSML) / Real(sph_h_cap);
    if (hh > hmax) hh = hmax;
    if (hh < hmin) hh = hmin;
    s.h[i] = hh;
}

__device__ void*  sph_torq_ptr = nullptr;
// Copy of the rotor particles' surface normals at t = 0 (vecn is computed
// once at init from the initial geometry; a rotating wall needs its normal
// rotated with it -- k_rotor_v rebuilds vecn = R(theta) * vecn0 each step).
__device__ void*  sph_rotor_vecn0 = nullptr;

// A4 pre-filter: is candidate q certainly outside 3*hsml?  Compiled only for
// Real = double -- for Real = float the exact test below is already fp32, so a
// float pre-filter would just add three loads and six operations per candidate
// (measured: pass1_fluid 0.74 -> 0.83 ms in the fp32 build).
template <class Real>
__device__ __forceinline__ bool sph_reject_far(const SphPtrsT<Real>& s, int q,
                                               float f0p, float f1p, float f2p, float lim2)
{
    if constexpr (sizeof(Real) > sizeof(float))
    {
        const float f0 = f0p - s.xf[q];
        const float f1 = f1p - s.xf[N + q];
        const float f2 = f2p - s.xf[2 * N + q];
        return (f0 * f0 + f1 * f1 + f2 * f2) >= lim2;
    }
    else
    {
        return false;
    }
}

// ---------------------------------------------------------------------------
// neighbour loop: visits every q inside 3*hsml, with d = x_p - x_q (the same
// difference the original code forms as x[i]-x[j] for the i side)
//
// A4: each candidate is first rejected by a float distance estimate
//     r2f >= r2max * (1 + 1e-4)  ->  skip
// and only the survivors take the exact sph_add_rn/sph_mul_rn test below, which
// is what decides membership.  The float estimate can only be *larger* than the
// exact r2 up to a bounded rounding error: with |x| <= 1.2 m the bound is
// 3.5*ulp_float(1.2)/(3*hsml) = 1.4e-5 of r2max for this domain, and the margin
// is 1e-4, i.e. 7x inside it.  So no true neighbour is ever skipped and the
// accepted set (and every result bit) stays identical -- verified on this data
// as well (500 and 3000 steps, see docs section 11).
// ---------------------------------------------------------------------------
template <class Real, class F>
__device__ __forceinline__ void sph_neigh(const SphPtrsT<Real>& s, int p,
                                          Real xp0, Real xp1, Real xp2, F&& body)
{
    const Real hp = s.h[p];
    const Real r2max = (Real(3.0) * hp) * (Real(3.0) * hp);
    const float lim2 = (float)r2max * 1.0001f;
    const float f0p = (float)xp0, f1p = (float)xp1, f2p = (float)xp2;
    const int c = sph_cell(s, xp0, xp1, xp2);
    const int ix = c % s.d.nx;
    const int iy = (c / s.d.nx) % s.d.ny;
    const int iz = c / (s.d.nx * s.d.ny);
    for (int dz = -1; dz <= 1; ++dz)
    {
        const int jz = iz + dz; if (jz < 0 || jz >= s.d.nz) continue;
        for (int dy = -1; dy <= 1; ++dy)
        {
            const int jy = iy + dy; if (jy < 0 || jy >= s.d.ny) continue;
            for (int dx = -1; dx <= 1; ++dx)
            {
                const int jx = ix + dx; if (jx < 0 || jx >= s.d.nx) continue;
                const int c2 = (jz * s.d.ny + jy) * s.d.nx + jx;
                const int a0 = s.cellStart[c2];
                const int a1 = s.cellStart[c2 + 1];
                for (int a = a0; a < a1; ++a)
                {
                    const int q = s.sorted[a];
                    if (q == p) continue;
                    if (sph_reject_far(s, q, f0p, f1p, f2p, lim2)) continue;
                    const Real d0 = xp0 - s.x[q];
                    const Real d1 = xp1 - s.x[N + q];
                    const Real d2 = xp2 - s.x[2 * N + q];
                    // The lattice places many pairs exactly at r = 3*hsml, so the
                    // membership test is knife-edge.  sph_mul_rn/sph_add_rn prevent
                    // FMA contraction and reproduce the reference rounding, which
                    // keeps the fp64 pair set identical to direct_find().
                    const Real r2 = sph_add_rn(sph_add_rn(sph_mul_rn(d0, d0), sph_mul_rn(d1, d1)),
                                               sph_mul_rn(d2, d2));
                    if (r2 >= r2max) continue;
                    body(q, d0, d1, d2, r2);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// generic 27-cell walk: body(q) for every candidate in the neighbourhood of
// cell c, in the same visiting order as sph_neigh.  No distance test -- the
// caller decides.  Used only by the one-off reference-configuration passes.
// ---------------------------------------------------------------------------
template <class Real, class F>
__device__ __forceinline__ void sph_neigh_cells(const SphPtrsT<Real>& s, int c, F&& body)
{
    const int ix = c % s.d.nx;
    const int iy = (c / s.d.nx) % s.d.ny;
    const int iz = c / (s.d.nx * s.d.ny);
    for (int dz = -1; dz <= 1; ++dz)
    {
        const int jz = iz + dz; if (jz < 0 || jz >= s.d.nz) continue;
        for (int dy = -1; dy <= 1; ++dy)
        {
            const int jy = iy + dy; if (jy < 0 || jy >= s.d.ny) continue;
            for (int dx = -1; dx <= 1; ++dx)
            {
                const int jx = ix + dx; if (jx < 0 || jx >= s.d.nx) continue;
                const int c2 = (jz * s.d.ny + jy) * s.d.nx + jx;
                const int a0 = s.cellStart[c2];
                const int a1 = s.cellStart[c2 + 1];
                for (int a = a0; a < a1; ++a) body(s.sorted[a]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// grid bookkeeping
// ---------------------------------------------------------------------------
template <class Real>
__global__ void k_cell_hist(SphPtrsT<Real> s, int* __restrict__ cnt,
                            int* __restrict__ csolid, int* __restrict__ cfluid)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= s.d.numP) return;
    const int c = sph_cell(s, s.x[p], s.x[N + p], s.x[2 * N + p]);
    atomicAdd(&cnt[c], 1);
    if (s.itype[p] < Real(-10.0)) atomicAdd(&csolid[c], 1);
    if (s.itype[p] > Real(0.0))   atomicAdd(&cfluid[c], 1);
}

// ---------------------------------------------------------------------------
// static pack for the solid kernels: {X0[3], A[9], rho0, mass} per solid
// particle, contiguous in *slot* order (P13): owned solids first, then the ghost
// solids.  Built once (after GraCorrec), never updated.
// ---------------------------------------------------------------------------
template <class Real>
__global__ void k_build_solid_pack(SphPtrsT<Real> s, int pbase, int slotbase, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int p = pbase + i;
    Real* d = s.solidPack + (size_t)(slotbase + i) * 14;
    d[0] = s.X0[p]; d[1] = s.X0[N + p]; d[2] = s.X0[2 * N + p];
    for (int c = 0; c < 9; ++c) d[3 + c] = s.A[(size_t)c * N + p];
    d[12] = s.rho0[p];
    d[13] = s.mass[p];
}

// ---------------------------------------------------------------------------
// A3: reference-configuration geometry of one solid/solid pair.
// g0 = dwdr(Dr/h) * (X0_p - X0_q)/Dr with Dr = |X0_p - X0_q|, exactly what
// k_pass1_solid / k_pass2_solid evaluate every step.  Returns false when the
// kernel gradient vanishes, i.e. when the pair contributes nothing at all.
// ---------------------------------------------------------------------------
template <class Real>
__device__ __forceinline__ bool solid_pair_geom(const SphPtrsT<Real>& s, int q,
                                                Real Xp0, Real Xp1, Real Xp2,
                                                Real& g0x, Real& g0y, Real& g0z)
{
    const Real gX0 = Xp0 - s.X0[q];
    const Real gX1 = Xp1 - s.X0[N + q];
    const Real gX2 = Xp2 - s.X0[2 * N + q];
    const Real Dr = sqrt(gX0 * gX0 + gX1 * gX1 + gX2 * gX2);
    // C2: the lattice puts a large part of the solid/solid pairs exactly on
    // r = 3*hsml.  There qr rounds to 2 - 1ulp for some of them, so wq returns
    // a denormal ~1e-40 instead of 0 and the pair is stored only to add a
    // quantity that cannot change a single bit of the result (it is below the
    // ulp of every accumulator).  Rejecting them geometrically shortens the ELL
    // width and the per-step streaming by 15-20 %, with identical output.  A
    // magnitude threshold does not work; in fp32 wq(~2) is ~1e-20, not 0.
    // The margin has to be representable in Real: 1e-9 is below the fp32
    // epsilon, so fp32 needs 1e-6 (still a 3e-8 m band, where wq ~ 1e-17).
    const Real margin = (sizeof(Real) < sizeof(double)) ? Real(1e-6) : Real(1e-9);
    if (!(Dr < Real(3.0) * Real(SPH_HSML) * (Real(1.0) - margin))) return false;
    const Real qr = Dr * sph_inv_h<Real>();
    const Real wc = sph_wq<Real>(qr);
    if (wc == Real(0.0)) return false;          // also catches q == p (Dr = 0)
    const Real pinvDr = Real(1.0) / Dr;
    g0x = wc * (gX0 * pinvDr);
    g0y = wc * (gX1 * pinvDr);
    g0z = wc * (gX2 * pinvDr);
    return true;
}

// ---------------------------------------------------------------------------
// A6: the same per-pair weight vector, recomputed on the fly from the static
// solid pack instead of being read back from sG.  This reproduces the exact
// arithmetic of k_solid_pair_fill (same operands, same order, same roundings),
// so the lean list is bit-identical to the stored one; it trades 88 B/pair of
// list storage for a sqrt + the kernel polynomial per visit.
// The geometric rejection and the margin test are not repeated: every stored
// pair already passed them when the list was built.
// ---------------------------------------------------------------------------
template <class Real>
__device__ __forceinline__ void solid_pair_G_lean(const Real* pk,
                                                  Real Xp0, Real Xp1, Real Xp2,
                                                  Real& Gx, Real& Gy, Real& Gz)
{
    const Real gX0 = Xp0 - pk[0];
    const Real gX1 = Xp1 - pk[1];
    const Real gX2 = Xp2 - pk[2];
    const Real Dr = sqrt(gX0 * gX0 + gX1 * gX1 + gX2 * gX2);
    const Real qr = Dr * sph_inv_h<Real>();
    const Real wc = sph_wq<Real>(qr);
    const Real pinvDr = Real(1.0) / Dr;
    const Real w0 = pk[13] / pk[12];
    Gx = w0 * (wc * (gX0 * pinvDr));
    Gy = w0 * (wc * (gX1 * pinvDr));
    Gz = w0 * (wc * (gX2 * pinvDr));
}

// pass 1 of 2: number of stored pairs per solid particle
template <class Real>
__global__ void k_solid_pair_count(SphPtrsT<Real> s, int* __restrict__ cnt)
{
    // P11: launched over *slots*, so the owned solids and the layer-1 ghost solids
    // form one contiguous range; a ghost builds exactly the list its owner builds.
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= s.d.nsolC) return;
    const int p = sph_sol_particle(s, k);

    const Real Xp0 = s.X0[p], Xp1 = s.X0[N + p], Xp2 = s.X0[2 * N + p];
    int n = 0;
    sph_neigh_cells(s, sph_cell(s, Xp0, Xp1, Xp2), [&](int q)
    {
        if (q == p || s.itype[q] >= Real(-10.0)) return;
        Real g0x, g0y, g0z;
        if (solid_pair_geom(s, q, Xp0, Xp1, Xp2, g0x, g0y, g0z)) ++n;
    });
    cnt[k] = n;
}

// pass 2 of 2: write the per-pair constants at slot j*SOLNUM + k (ELL, P2).
// One thread owns one solid particle, so the slot index needs no atomics.
//   G = w0 * g0,  B = w0 * (A_p g0),  D = w0 * (A_q (-g0)),  w0 = m_q/rho0_q
// cur[k] is written back so the host can assert (C3) that this pass stored
// exactly as many entries as k_solid_pair_count counted.
template <class Real, bool LEAN>
__global__ void k_solid_pair_fill(SphPtrsT<Real> s, int* __restrict__ cur)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= s.d.nsolC) return;
    const int p = sph_sol_particle(s, k);

    const Real Xp0 = s.X0[p], Xp1 = s.X0[N + p], Xp2 = s.X0[2 * N + p];
    const Real Ap0 = s.A[p],         Ap1 = s.A[N + p],     Ap2 = s.A[2 * N + p];
    const Real Ap3 = s.A[3 * N + p], Ap4 = s.A[4 * N + p], Ap5 = s.A[5 * N + p];
    const Real Ap6 = s.A[6 * N + p], Ap7 = s.A[7 * N + p], Ap8 = s.A[8 * N + p];

    int j = 0;
    sph_neigh_cells(s, sph_cell(s, Xp0, Xp1, Xp2), [&](int q)
    {
        if (q == p || s.itype[q] >= Real(-10.0)) return;
        Real g0x, g0y, g0z;
        if (!solid_pair_geom(s, q, Xp0, Xp1, Xp2, g0x, g0y, g0z)) return;

        const Real w0 = s.mass[q] / s.rho0[q];
        const Real Gx = w0 * g0x, Gy = w0 * g0y, Gz = w0 * g0z;

        const Real Bx = Ap0 * Gx + Ap1 * Gy + Ap2 * Gz;
        const Real By = Ap3 * Gx + Ap4 * Gy + Ap5 * Gz;
        const Real Bz = Ap6 * Gx + Ap7 * Gy + Ap8 * Gz;

        const Real Aq0 = s.A[q],         Aq1 = s.A[N + q],     Aq2 = s.A[2 * N + q];
        const Real Aq3 = s.A[3 * N + q], Aq4 = s.A[4 * N + q], Aq5 = s.A[5 * N + q];
        const Real Aq6 = s.A[6 * N + q], Aq7 = s.A[7 * N + q], Aq8 = s.A[8 * N + q];
        const Real Dx = -(Aq0 * Gx + Aq1 * Gy + Aq2 * Gz);
        const Real Dy = -(Aq3 * Gx + Aq4 * Gy + Aq5 * Gz);
        const Real Dz = -(Aq6 * Gx + Aq7 * Gy + Aq8 * Gz);

        const size_t e = (size_t)j * s.d.nsolC + k;
        // C3 in the kernel: never write past the slot array.  If the count pass
        // and this pass disagree by one pair at a knife edge, the entry used to
        // land in the next particle's slots (silent corruption); stopping here
        // leaves cur[k] short of h[k], which is exactly what the host's C3 check
        // reports.
        if (e >= (size_t)s.sw) return;
        s.sQ[e]      = q;
        if constexpr (!LEAN)
        {
            const size_t L = (size_t)s.sw;      // length of one component array
            s.sG[e]      = Gx; s.sG[L + e]      = Gy; s.sG[2 * L + e]      = Gz;
            s.sB[e]      = Bx; s.sB[L + e]      = By; s.sB[2 * L + e]      = Bz;
            s.sD[e]      = Dx; s.sD[L + e]      = Dy; s.sD[2 * L + e]      = Dz;
        }
        ++j;
    });
    cur[k] = j;
}

// deterministic order inside each cell (insertion sort by particle index).
// Without it the neighbour sum order follows the atomic scatter arrival order,
// so runs are not bit-identical and an optimisation cannot be verified by bits.
//
// V2: with ghosts (gid != null) the key is the *global* id, so a rank visits the
// particles of a cell in exactly the order the single-GPU run does.  On one rank
// gid is null and the local index is the global one, which is why K > 1 can now be
// byte-identical to K = 1.
__global__ void k_cell_sort(const int* __restrict__ start, int* __restrict__ sorted,
                            int ncell, const int* __restrict__ gid)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ncell) return;
    const int a0 = start[c], a1 = start[c + 1];
    for (int a = a0 + 1; a < a1; ++a)
    {
        const int v = sorted[a];
        const int kv = gid ? gid[v] : v;
        int b = a - 1;
        while (b >= a0 && (gid ? gid[sorted[b]] : sorted[b]) > kv)
        {
            sorted[b + 1] = sorted[b];
            --b;
        }
        sorted[b + 1] = v;
    }
}

template <class Real>
__global__ void k_cell_scatter(SphPtrsT<Real> s, int* __restrict__ cursor)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= s.d.numP) return;
    const int c = sph_cell(s, s.x[p], s.x[N + p], s.x[2 * N + p]);
    const int pos = atomicAdd(&cursor[c], 1);
    s.sorted[pos] = p;
}

// per-particle neighbour count (debug)
template <class Real>
__global__ void k_nbr_count(SphPtrsT<Real> s, int* __restrict__ out)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= s.d.num) return;
    int n = 0;
    sph_neigh(s, p, s.x[p], s.x[N + p], s.x[2 * N + p],
              [&](int, Real, Real, Real, Real) { n += 1; });
    out[p] = n;
}

// neighbour list of one particle (debug)
template <class Real>
__global__ void k_nbr_list(SphPtrsT<Real> s, int target, int* __restrict__ out, int* __restrict__ n)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    int k = 0;
    sph_neigh(s, target, s.x[target], s.x[N + target], s.x[2 * N + target],
              [&](int q, Real, Real, Real, Real) { out[k++] = q; });
    *n = k;
}

// number of unordered pairs (only used for the "particles pairs" console line)
template <class Real>
__global__ void k_count_pairs(SphPtrsT<Real> s, int* __restrict__ niac)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= s.d.num) return;
    int n = 0;
    sph_neigh(s, p, s.x[p], s.x[N + p], s.x[2 * N + p],
              [&](int, Real, Real, Real, Real) { n += 1; });
    atomicAdd(niac, n);                     // host divides by 2
}

// ---------------------------------------------------------------------------
// profiling probe: identical neighbour traversal, reads the same 13 fields a
// real pass1_fluid visit reads, but does no arithmetic.  SCATTER=true reads
// the neighbour (the real access pattern); SCATTER=false reads a coalesced
// window across the warp, which isolates the cost of the scattered access.
// ---------------------------------------------------------------------------
template <class Real, bool SCATTER>
__global__ void k_bench_loads(SphPtrsT<Real> s, Real* __restrict__ out)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= s.d.ntotal) return;
    const Real xp0 = s.x[p], xp1 = s.x[N + p], xp2 = s.x[2 * N + p];
    Real acc = Real(0.0);
    int it = 0;
    sph_neigh2(s, p, xp0, xp1, xp2, [&](int q, Real, Real, Real, Real)
    {
        int base = p + (it & 7); ++it;
        const int icoal = (base >= s.d.num) ? (base - s.d.num) : base;
        const int idx = SCATTER ? q : icoal;
        acc += s.x[idx] + s.x[N + idx] + s.x[2 * N + idx]
             + s.vx[idx] + s.vx[N + idx] + s.vx[2 * N + idx]
             + s.rho[idx] + s.irho[idx] + s.mass[idx] + s.p[idx]
             + s.itype[idx] + s.SurFD[idx] + s.vecn[idx];
    });
    out[p] = acc;
}
// ---------------------------------------------------------------------------
// ILP variant: exactly the same neighbour set and the same per-particle
// accumulation order, but two neighbours are processed per loop iteration so
// the two independent sqrt/divide chains can overlap in the pipeline.
// ---------------------------------------------------------------------------
template <class Real, class F>
__device__ __forceinline__ void sph_neigh2(const SphPtrsT<Real>& s, int p,
                                           Real xp0, Real xp1, Real xp2, F&& body)
{
    const Real hp = s.h[p];
    const Real r2max = (Real(3.0) * hp) * (Real(3.0) * hp);
    const float lim2 = (float)r2max * 1.0001f;      // A4 pre-filter, see sph_neigh
    const float f0p = (float)xp0, f1p = (float)xp1, f2p = (float)xp2;
    const int c = sph_cell(s, xp0, xp1, xp2);
    const int ix = c % s.d.nx;
    const int iy = (c / s.d.nx) % s.d.ny;
    const int iz = c / (s.d.nx * s.d.ny);
    for (int dz = -1; dz <= 1; ++dz)
    {
        const int jz = iz + dz; if (jz < 0 || jz >= s.d.nz) continue;
        for (int dy = -1; dy <= 1; ++dy)
        {
            const int jy = iy + dy; if (jy < 0 || jy >= s.d.ny) continue;
            for (int dx = -1; dx <= 1; ++dx)
            {
                const int jx = ix + dx; if (jx < 0 || jx >= s.d.nx) continue;
                const int c2 = (jz * s.d.ny + jy) * s.d.nx + jx;
                const int a0 = s.cellStart[c2];
                const int a1 = s.cellStart[c2 + 1];
                int a = a0;
                for (; a + 1 < a1; a += 2)
                {
                    const int q1 = s.sorted[a];
                    const int q2 = s.sorted[a + 1];
                    const bool k1 = (q1 != p) && !sph_reject_far(s, q1, f0p, f1p, f2p, lim2);
                    const bool k2 = (q2 != p) && !sph_reject_far(s, q2, f0p, f1p, f2p, lim2);
                    if (!k1 && !k2) continue;
                    if (k1)
                    {
                        const Real e00 = xp0 - s.x[q1];
                        const Real e01 = xp1 - s.x[N + q1];
                        const Real e02 = xp2 - s.x[2 * N + q1];
                        const Real ra = sph_add_rn(sph_add_rn(sph_mul_rn(e00, e00), sph_mul_rn(e01, e01)), sph_mul_rn(e02, e02));
                        if (ra < r2max) body(q1, e00, e01, e02, ra);
                    }
                    if (k2)
                    {
                        const Real e10 = xp0 - s.x[q2];
                        const Real e11 = xp1 - s.x[N + q2];
                        const Real e12 = xp2 - s.x[2 * N + q2];
                        const Real rb = sph_add_rn(sph_add_rn(sph_mul_rn(e10, e10), sph_mul_rn(e11, e11)), sph_mul_rn(e12, e12));
                        if (rb < r2max) body(q2, e10, e11, e12, rb);
                    }
                }
                for (; a < a1; ++a)
                {
                    const int q = s.sorted[a];
                    if (q == p) continue;
                    if (sph_reject_far(s, q, f0p, f1p, f2p, lim2)) continue;
                    const Real d0 = xp0 - s.x[q];
                    const Real d1 = xp1 - s.x[N + q];
                    const Real d2 = xp2 - s.x[2 * N + q];
                    const Real r2 = sph_add_rn(sph_add_rn(sph_mul_rn(d0, d0), sph_mul_rn(d1, d1)), sph_mul_rn(d2, d2));
                    if (r2 >= r2max) continue;
                    body(q, d0, d1, d2, r2);
                }
            }
        }
    }
}
// ---------------------------------------------------------------------------
// Adami 2012 wall acceleration at a boundary particle q:
//     a_w = omega x (omega x r) = omega^2 ((axis.r) axis - r)
// (prescribed rotor).  A static wall or a constant-velocity piston returns
// zero.  The free-rotor mode uses the initial SPH_ROTOR omega here, so Adami +
// SPH_ROTOR_FREE is not supported (the pump/turbine use prescribed rotors).
// RAMP: while SPH_ROTOR_RAMP spins the rotor up, a_w also has the tangential
// term alpha (axis x r).  It is compiled only into the RAMP kernels, which
// launch_pass1_fluid uses while alpha != 0: in the others the extra live values
// made the 64-register fluid kernels spill (+12 % per step, measured).
// ---------------------------------------------------------------------------
template <class Real, bool RAMP = false>
__device__ __forceinline__ void sph_wall_accel(const SphPtrsT<Real>& s, int q,
                                               Real& a0, Real& a1, Real& a2)
{
    a0 = Real(0.0); a1 = Real(0.0); a2 = Real(0.0);
    if (sph_rotor_on == 0) return;
    if (s.itype[q] != Real(sph_rotor_tag)) return;
    const Real rx = s.x[q]         - Real(sph_rotor_cx);
    const Real ry = s.x[N + q]     - Real(sph_rotor_cy);
    const Real rz = s.x[2 * N + q] - Real(sph_rotor_cz);
    const Real ax = Real(sph_rotor_ax), ay = Real(sph_rotor_ay), az = Real(sph_rotor_az);
    const Real om = Real(sph_rotor_om);
    const Real ad = ax * rx + ay * ry + az * rz;
    a0 = om * om * (ax * ad - rx);
    a1 = om * om * (ay * ad - ry);
    a2 = om * om * (az * ad - rz);
    if constexpr (RAMP)
    {
        if (sph_rotor_al != 0.0)
        {
            // a spinning-up rotor (SPH_ROTOR_RAMP): + alpha (axis x r)
            const Real al = Real(sph_rotor_al);
            a0 += al * (ay * rz - az * ry);
            a1 += al * (az * rx - ax * rz);
            a2 += al * (ax * ry - ay * rx);
        }
    }
}

// ---------------------------------------------------------------------------
// Cavitation / p_vap platform.
//
// The shipped solver clamps fluid pressure at p = 0 for rho < rho0.  That is
// the textbook no-tension *free-surface* closure: p = 0 gauge is 1 atm, which
// is right for a surface open to the atmosphere but wrong for a confined
// suction line, where the pressure must be allowed to fall below atmospheric.
//
// SPH_P_VAP = p_vap (Pa gauge, <= 0) replaces the hard 0 with the cavitation
// plateau p = max(p_vap, c0^2 (rho-rho0)); SPH_RHO_MIN is the matching density
// floor (rho0 + p_vap/c0^2).  With p_vap = 0 both helpers reduce exactly to the
// old expressions, so the default behaviour is unchanged.
// ---------------------------------------------------------------------------
template <class Real>
__device__ __forceinline__ Real sph_pressure_eos(Real rho, Real C0)
{
    Real p = C0 * C0 * (rho - Real(1000.0));
    const Real pmin = Real(sph_p_vap);
    if (p < pmin) p = pmin;
    return p;
}

// A wall ghost must not carry tension either: at a dry wall / free surface the
// hydrostatic (and rotating-wall) extrapolation can give p_g < 0, which makes
// the Riemann pressure PM negative and lets the wall *pull* the fluid.  The
// limit is only active in cavitation mode (p_vap < 0) so the shipped runs stay
// bit-identical.
template <class Real>
__device__ __forceinline__ void sph_limit_wall_ghost(Real& PR, Real& rhoR)
{
    if (sph_p_vap >= 0.0) return;
    const Real pmin = Real(sph_p_vap);
    if (PR < pmin) PR = pmin;
    const Real rmin = Real(sph_rho_min);
    if (rhoR < rmin) rhoR = rmin;
}

// ---------------------------------------------------------------------------
// Seed the numerical alpha cavity marker.  Every fluid particle inside the
// geometric seed radius around the eye (R < sph_cav_seed_r; 0.045 = eye,
// 0.105 = casing) is marked alpha = 1 and assigned the numerical cavitation
// density rho_cav, so its volume really grows.  No neighbour-count filter:
// the whole eye/casing is the cavity, not just the spray orphans.
// ---------------------------------------------------------------------------
template <class Real>
__global__ void k_cavity_seed(SphPtrsT<Real> s)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.d.ntotal) return;
    const Real x = s.x[i], y = s.x[N + i], z = s.x[2 * N + i];
    const Real dx = x - Real(0.02), dy = y - Real(0.20), dz = z + Real(0.36);
    const Real r = Real(sph_cav_seed_r);
    const bool zone = (dx * dx + dz * dz < r * r) && (fabs(dy) < Real(0.08));
    s.alpha[i] = zone ? Real(1.0) : Real(0.0);
    if (zone)
        s.rho[i] = Real(sph_rho_cav);
}

// ---------------------------------------------------------------------------
// The pressure of an expanded fluid particle (rho < 1000, pv = c0^2 (rho-1000)
// < 0) under SPH_CAV: a particle that cannot see air (class V) carries tension
// down to the vapour pressure, max(p_cav, pv); one within reach of air (class
// A) keeps the HEAD clamp, which is the free-surface condition there (and keeps
// spray from sticking together).  Shared by k_prepare and k_xch_fixup.
// ---------------------------------------------------------------------------
template <class Real>
__device__ __forceinline__ Real sph_p_expanded(const SphPtrsT<Real>& s, int i, Real pv)
{
    if (!sph_cav_vapour((double)s.x[i], (double)s.x[N + i], (double)s.x[2 * N + i]))
        return Real(0.0);
    return sph_max(pv, Real(sph_cav_p));
}

// ---------------------------------------------------------------------------
// SPH_CAV mode 2: the momentum of fluid particle p, after the pair loop.
//
// The HEAD pair term -2 V_q PM/rho_i gradW is the symmetric form; summed over a
// truncated support it acts as if the missing part held a void at pressure
// -p_i.  Completing the support with a void at pressure c instead adds
//     (p_i + c)/rho_i * E,   E = sum_q V_q gradW_pq  (fluid and walls),
// which is the same as replacing every pair pressure PM by PM - (p_i + c)/2,
// i.e. a pair force ~ (p_q - c).  c is chosen per particle:
//   * at a vapour void (truncated support, |SurFD| < 2.5, class V): c = p_cav,
//     so the void pulls the liquid with p - p_cav, not with p - 0;
//   * elsewhere, for class V, c = -p_i (HEAD, the added term is zero) unless
//     that would make a pair attractive: with pressures down to pmin around p
//     (fluid, and the wall ghosts as they enter the momentum), c is lowered to
//     pmin - dp so every pair force stays repulsive (p_q - c >= dp).  That
//     removes the tensile instability of liquid under tension without a fixed
//     background pressure, so c is continuous through the liquid and a
//     compressed region (pmin >= 0) runs the HEAD term exactly;
//   * class A always keeps c = -p_i (HEAD).  Its truncated support is air at
//     0 gauge, and its own p is clamped at >= 0: lowering c there would make
//     the air push the surface away from liquid under tension below it, the
//     tension would grow, and the surface would be blown off (seen on the
//     pump's open lower tank: a small expansion wave from the suction pipe ran
//     away to -70 kPa and spray left the domain).
// The wall pairs enter with their ghost pressure floored at sph_cav_wall_floor:
// 0 next to air (a wall must not pull liquid that cannot carry tension -- the
// unbounded Adami ghost p_i + rho (g - a_w).r does, pump_v6 3.2) and p_cav for
// liquid that can.  The floor acts on the momentum only (PM), not on the
// continuity term, and the rotor torque sees the same floored PM.
// ---------------------------------------------------------------------------
template <class Real>
__device__ __forceinline__ bool sph_cav_vapour_iface(const SphPtrsT<Real>& s, int p, bool classV)
{
    // SurFD = last step's SurF: known before the pair loop
    return classV && fabs(s.SurFD[p]) < Real(2.5);
}

template <class Real>
__device__ __forceinline__ void sph_cav_complete(bool classV, bool vap_iface, Real pi_, Real irhoi, Real pmin,
                                                 Real e0, Real e1, Real e2,
                                                 Real& a0, Real& a1, Real& a2)
{
    Real c = -pi_;
    if (vap_iface)
        c = Real(sph_cav_p);
    else if (classV && pmin < Real(0.0))
        c = sph_min(c, pmin - Real(sph_cav_dp));
    const Real k = (pi_ + c) * irhoi;
    a0 += k * e0; a1 += k * e1; a2 += k * e2;
}

// ---------------------------------------------------------------------------
// step 2.0 : SurFD := SurF ; p := c0^2 (rho-1000) clamped at p_vap (0 = legacy)
//            (SPH_CAV: at p_cav for liquid that cannot see air, sph_p_expanded)
// ---------------------------------------------------------------------------
template <class Real, bool MP = false>
__global__ void k_prepare(SphPtrsT<Real> s)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.d.num) return;
    const Real C0 = Real(SPH_C0);
    s.SurFD[i] = s.SurF[i];
    s.p[i] = sph_pressure_eos<Real>(s.rho[i], C0);
    if (sph_cav_on != 0 && i < s.d.ntotal && s.rho[i] < Real(1000.0))
        s.p[i] = sph_p_expanded(s, i, C0 * C0 * (s.rho[i] - Real(1000.0)));
    // Alpha cavity marker: blend a seeded cavity particle toward p_vap.  The
    // marker is 0 in the bulk and at the open tank surface, so the blend is a
    // no-op there.
    if (sph_cav_alpha != 0 && sph_p_vap < 0.0 && s.alpha[i] > Real(0.0))
    {
        const Real a = s.alpha[i];
        s.p[i] = (Real(1.0) - a) * s.p[i] + a * Real(sph_p_vap);
    }
    // EoSB boundary half: the eye cavity interface sits at p_vap, not at
    // 0 gauge.  The zone is the eye only (R < 0.045): the casing/volute keep
    // their own pressure, and the open tank surfaces stay at p = 0.  SurFD is
    // the previous step's surface field; at t = 0 it is zero for every
    // particle, so the first prepare stays at the EOS value.
    if (sph_cav_bc != 0 && i < s.d.ntotal && sph_p_vap < 0.0
        && s.SurFD[i] != Real(0.0) && fabs(s.SurFD[i]) < Real(2.5))
    {
        const Real dx = s.x[i] - Real(0.02);
        const Real dy = s.x[N + i] - Real(0.20);
        const Real dz = s.x[2 * N + i] + Real(0.36);
        if (dx * dx + dz * dz < Real(0.002025) && fabs(dy) < Real(0.08))
            s.p[i] = Real(sph_p_vap);
    }
    s.irho[i] = Real(1.0) / s.rho[i];

    // Variable smoothing length: h_i = h0 * (rho0/rho_i)^(1/3), clamped to
    // [h0/cap, h0*cap].  The grid cell is 3*h0*cap, so the 27-cell walk is
    // conservative for every particle.  Solids and walls keep h0.
    if (i < s.d.ntotal)
    {
        const Real ratio = Real(1000.0) / s.rho[i];
        Real hh = Real(SPH_HSML) * pow(ratio, Real(1.0 / 3.0));
        const Real hmax = Real(SPH_HSML) * Real(sph_h_cap);
        const Real hmin = Real(SPH_HSML) / Real(sph_h_cap);
        if (hh > hmax) hh = hmax;
        if (hh < hmin) hh = hmin;
        s.h[i] = hh;
    }
    else
    {
        s.h[i] = Real(SPH_HSML);
    }

    // Multi-phase: the fluid particles take the EOS of their phase instead (the
    // gas is refreshed once more by k_gas_density after the cell sort, from the
    // particle summation).  Walls and solids keep the lines above.
    if constexpr (MP)
    {
        if (i < s.d.ntotal) sph_mp_state(s, i);
    }
}

// ---------------------------------------------------------------------------
// Multi-phase: the gas density from the particle number density,
//     rho_i = rho0_i sigma_i / sigma0,     sigma_i = sum_j W_ij  (j = i included),
// Rezavand et al. (2020) Eq. (4).  sigma0 is the same sum over the deck's lattice,
// so a gas at rest on the lattice reads exactly rho0 (the plain m sum W is 0.3 %
// high at 3 dx support, 300 Pa in the isothermal gas).  Every particle counts:
// liquid, gas, walls and solids share the lattice, so the sum is complete next
// to the liquid and the walls.  Where the support is truncated (|SurF| < 2.5 at
// the end of the previous pass 1, or a fluid neighbour's) the gas borders the
// atmosphere and the missing neighbours are not an expansion: there the density
// is not let below rho0, the counterpart of the liquid's p >= 0 free surface.
// SurF = 0 is an empty support and counts as truncated: an isolated gas
// particle would otherwise sum to its self term alone, 0.148 kg/m3 (-88.8 kPa),
// and take that into its first contact (a one-step pull of ~10^7 m/s^2).  At
// t = 0, before any pass 1, every SurF is 0, so for that one step every gas
// particle is held at >= rho0 and every multi-phase support counts as
// truncated (the deck's own state; no effect at rest).
//   A gas must not border a void over a large area (review L11).  Per unit
// mass a pressure of a few Pa is 30 g for air, while its weight is 0.06 Pa a
// row, so the free surface of an air layer is not held: with this floor its
// acoustic noise is rectified (compressions push the rows out, nothing pulls
// them back), and with continuity densities there instead the surface goes
// tensile-unstable.  Measured: the air of an open-topped box rose 0.07 m in
// 0.08 s either way.  Close every gas region with walls.
// Runs after the cell sort and before pass 1, and refreshes p, c, 1/rho and h.
// ---------------------------------------------------------------------------
template <class Real>
__global__ void k_gas_density(SphPtrsT<Real> s)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.d.ntotal) return;
    if (!sph_is_gas(s, i)) return;
    const Real xp0 = s.x[i], xp1 = s.x[N + i], xp2 = s.x[2 * N + i];
    const Real invh = sph_inv_h<Real>();
    // W = wcoe (2-q)^4 (1+2q), q = r/h, h = 1.5 hsml: the Wendland C2 kernel
    // whose derivative pass 1 uses (sph_wq_coe)
    // A truncated support (p or a fluid neighbour at |SurFD| < 2.5, as in pass 1)
    // is not taken below rho0 (above).
    Real sig = Real(16.0);                                   // j = i: (2-0)^4
    bool nearv = false;
    sph_neigh2(s, i, xp0, xp1, xp2, [&](int q, Real, Real, Real, Real r2)
    {
        if (s.itype[q] == Real(0.0)) return;
        const Real qk = sqrt(r2) * invh;
        if (qk >= Real(2.0)) return;
        const Real tt = Real(2.0) - qk;
        sig += (tt * tt) * (tt * tt) * (Real(1.0) + Real(2.0) * qk);
        if (s.itype[q] > Real(0.0))
        {
            if (fabs(s.SurFD[q]) < Real(2.5)) nearv = true;      // 0: empty support
        }
    });
    const Real hk   = Real(1.5) * Real(SPH_HSML);
    const Real wcoe = Real(21.0) / (Real(256.0) * Real(SPH_PI_) * hk * hk * hk);
    const Real r0 = s.rho0[i];
    Real r = r0 * (sig * wcoe) * Real(sph_mp_isig);
    if ((nearv || fabs(s.SurFD[i]) < Real(2.5)) && r < r0) r = r0;
    s.rho[i] = r;
    sph_mp_state(s, i);
}

// ---------------------------------------------------------------------------
// Shepard filter of the liquid density (SPH_REINIT_EVERY):
//     rho_i <- sum_j m_j W_ij / sum_j (m_j / rho_j) W_ij,   j over the liquid, j = i included.
// Pass a writes the filtered value into drhodt, which nothing reads between the
// update and the next pass 1 (that pass rewrites it); pass b copies it back.  So
// no thread reads a density another thread has already replaced.  The gas is
// left alone (its density is a summation already), and so are walls and solids.
// A particle whose liquid support is not full (sum_j (m_j/rho_j) W_ij below
// 0.995: the two rows at a free surface, at the gas or at a wall) keeps its
// density: there the filter averages over the deeper side only and compresses
// the surface (measured: the resting water of the rest case sank 0.06 mm in
// 0.2 s at one filter every 20 steps).
// ---------------------------------------------------------------------------
template <class Real>
__global__ void k_density_reinit_a(SphPtrsT<Real> s)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.d.ntotal) return;
    if (!sph_is_liq(s, i)) return;
    const Real xp0 = s.x[i], xp1 = s.x[N + i], xp2 = s.x[2 * N + i];
    const Real invh = sph_inv_h<Real>();
    Real num = s.mass[i] * Real(16.0);
    Real den = s.mass[i] / s.rho[i] * Real(16.0);
    sph_neigh2(s, i, xp0, xp1, xp2, [&](int q, Real, Real, Real, Real r2)
    {
        if (!sph_is_liq(s, q)) return;
        const Real qk = sqrt(r2) * invh;
        if (qk >= Real(2.0)) return;
        const Real tt = Real(2.0) - qk;
        const Real w = (tt * tt) * (tt * tt) * (Real(1.0) + Real(2.0) * qk);
        num += s.mass[q] * w;
        den += s.mass[q] / s.rho[q] * w;
    });
    const Real hk   = Real(1.5) * Real(SPH_HSML);
    const Real wcoe = Real(21.0) / (Real(256.0) * Real(SPH_PI_) * hk * hk * hk);
    s.drhodt[i] = (den * wcoe < Real(0.995)) ? s.rho[i] : num / den;
}
template <class Real>
__global__ void k_density_reinit_b(SphPtrsT<Real> s)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.d.ntotal) return;
    if (!sph_is_liq(s, i)) return;
    s.rho[i] = s.drhodt[i];
    if (sizeof(Real) < sizeof(double)) s.rhoc[i] = Real(0.0);   // fp32 carry
}

// ---------------------------------------------------------------------------
// DBP: advance the rigid-wall density from the continuity equation accumulated
// by pass1_fluid.  p and irho are re-derived here too so the result writer and
// the next step's k_prepare see a consistent state.  The wall is clamped at
// rho0: a boundary particle should not carry tension (negative pressure).
// ---------------------------------------------------------------------------
template <class Real>
__global__ void k_update_wall(SphPtrsT<Real> s)
{
    const int i = s.d.nall + blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.d.num) return;
    if (s.itype[i] > Real(0.0) || s.itype[i] < Real(-10.0)) return;  // walls only
    const Real C0 = Real(SPH_C0);
    // Explicit DBP density update.  The 0.5 relaxation and the 2% cap are
    // numerical safeguards for the one-sided wall continuity: at 5 mm
    // resolution the thin impeller vanes/caps otherwise feed the wall
    // pressure back into the fluid faster than the explicit step can follow.
    // 2% compression is p = 46 kPa at c0=48 m/s, above the pump's 20-30 kPa.
    Real r = s.rho[i] + Real(0.5) * Real(SPH_DT) * s.drhodt[i];
    const Real r0 = s.rho0[i];
    const Real rmax = r0 * Real(1.02);
    if (r > rmax) r = rmax;
    if (r < r0) r = r0;
    s.rho[i] = r;
    Real pr = C0 * C0 * (r - r0);
    if (pr < Real(0.0)) pr = Real(0.0);
    s.p[i] = pr;
    s.irho[i] = Real(1.0) / r;
}

// ---------------------------------------------------------------------------
// Diagnostic: turn the pass1 fluid-wall pressure sum into the mean contact
// pressure p[q] for the result writer.  Adami/legacy only; DBP keeps its own
// wall pressure.  The next k_prepare resets p[q] to zero (wall rho == rho0).
// ---------------------------------------------------------------------------
template <class Real>
__global__ void k_finalize_wall_p(SphPtrsT<Real> s)
{
    const int i = s.d.nall + blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.d.num) return;
    if (s.itype[i] > Real(0.0) || s.itype[i] < Real(-10.0)) return;
    const Real w = s.wallW[i];
    if (w != Real(0.0))
    {
        Real pr = s.p[i] / w;
        if (pr < Real(0.0)) pr = Real(0.0);
        s.p[i] = pr;
    }
    else
    {
        s.p[i] = Real(0.0);
    }
}

// ---------------------------------------------------------------------------
// step 2.1 : fluid side of pass 1
//   fluid/fluid        -> drhodt, dvxdt, viscos, SurF
//   fluid/(solid|wall) -> drhodt, dvxdt, viscos, SurF, using vecn[j]
// (AveV is accumulated by 1.cpp but never read; it is not computed here.)
// ---------------------------------------------------------------------------
template <class Real, bool CAV = false, bool RAMP = false>
__global__ void __launch_bounds__(256, 4) k_pass1_fluid(SphPtrsT<Real> s)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= s.d.ntotal) return;

    const Real C0   = Real(SPH_C0);
    const Real GRAV = Real(9.8);
    const bool rotor = (sph_rotor_on != 0);
    const bool dbp = (sph_wall_dbp != 0);
    const bool adami = (sph_wall_adami != 0);

    // variable-h coefficients of the *fluid* particle i
    const Real hp    = s.h[p];
    const Real invh  = Real(1.0) / (Real(1.5) * hp);
    const Real wcoe  = Real(21.0) / (Real(256.0) * Real(SPH_PI_) * hp * hp * hp);
    const Real eps2  = Real(0.01) * hp * hp;

    const Real xp0 = s.x[p], xp1 = s.x[p + N], xp2 = s.x[p + 2 * N];
    const Real vi0 = s.vx[p], vi1 = s.vx[N + p], vi2 = s.vx[2 * N + p];
    const Real rhoi = s.rho[p], irhoi = s.irho[p], pi_ = s.p[p];

    // SPH_CAV mode 2, see sph_cav_complete
    Real ce0 = Real(0.0), ce1 = Real(0.0), ce2 = Real(0.0), cpmin = pi_, cfl = Real(0.0);
    bool cvap = false, cV = false;
    if constexpr (CAV)
    {
        cV   = sph_cav_vapour((double)xp0, (double)xp1, (double)xp2);
        cvap = sph_cav_vapour_iface(s, p, cV);
        cfl  = cV ? Real(sph_cav_p) : Real(0.0);
    }

    Real adrho = Real(0.0), ad0 = Real(0.0), ad1 = Real(0.0), ad2 = Real(0.0);
    Real av0 = Real(0.0), av1 = Real(0.0), av2 = Real(0.0), asurf = Real(0.0);

    sph_neigh2(s, p, xp0, xp1, xp2, [&](int q, Real d0, Real d1, Real d2, Real r2)
    {
        // 1.cpp branches on `itype[i]>0 && itype[j]>0` / `itype[i]>0 && itype[j]<0`,
        // so a rigid particle with itype == 0 gets *no* fluid term at all.  The
        // loader accepts that value (-10 <= itype <= 0 is a wall class), so mirror
        // the reference instead of silently treating 0 as a wall.
        if (s.itype[q] == Real(0.0)) return;

        const Real dr = sqrt(r2 + Real(0.0000000000001));   // 1e-13, as in 1.cpp
        const Real pinv = Real(1.0) / dr;
        const Real qk = dr * invh;
        const Real e0 = -d0 * pinv, e1 = -d1 * pinv, e2 = -d2 * pinv;

        const Real mq = s.mass[q], rhoq = s.rho[q], irhoq = s.irho[q], pq = s.p[q];
        // Ghost velocity seen by the viscous term.  Legacy/DBP: the wall itself;
        // Adami: 2 v_w - v_i (set in the branch below).
        Real vg0 = s.vx[q], vg1 = s.vx[N + q], vg2 = s.vx[2 * N + q];

        // 1.cpp:
        //     if(fabs(SurFD[i])<2.5){eta = 0.001;}else{eta = 0.00002;}
        //     if(fabs(SurFD[j])<2.5){eta = 0.001;}else{eta = 0.00002;}
        // The second assignment overwrites the first, so BOTH sides of a pair use
        // the SurFD of the *higher indexed* particle j (the original always works
        // with i<j).  Using the neighbour's value would only be right when the
        // current particle happens to be the i side; on the j side it would use
        // eta = 0.001 instead of 2e-5 (a factor of 50 in the viscous term).
        // D1: "index" is the deck index, which sph_pair_hi restores when the
        // local array also holds ghosts (local index is the deck index otherwise).
        const Real sfd_j = s.SurFD[sph_pair_hi(s, p, q)];
        const Real eta = (fabs(sfd_j) < Real(2.5)) ? Real(sph_eta_surf) : Real(sph_eta_int);

        const Real tt = Real(2.0) - qk;
        const Real wc = (qk <= Real(2.0))
                      ? wcoe * (Real(1.0) + Real(2.0) * qk) * tt * tt * tt * tt
                      : Real(0.0);
        const Real w0 = wc * (d0 * pinv);
        const Real w1 = wc * (d1 * pinv);
        const Real w2 = wc * (d2 * pinv);
        const Real S  = w0 * d0 + w1 * d1 + w2 * d2;
        const Real invfac = irhoq / (dr * dr + eps2);

        Real UL, UR, PL, PR, rhoL, rhoR;

        if (s.itype[q] > Real(0.0))
        {
            // ---------------- fluid / fluid ----------------
            PL = pi_;  PR = pq;
            rhoL = rhoi; rhoR = rhoq;
            UL = vi0 * e0 + vi1 * e1 + vi2 * e2;
            UR = s.vx[q] * e0 + s.vx[N + q] * e1 + s.vx[2 * N + q] * e2;
        }
        else if (adami && s.itype[q] >= Real(-10.0))
        {
            // ---------------- Adami 2012 generalized wall ghost ---------------
            // p_g = p_i + rho_i (g - a_w).(r_g-r_i); v_g = 2 v_w - v_i.
            // With g = (0, 0, -GRAV) and da = r_i - r_g this is
            //     p_g = p_i + rho_i (GRAV da_z + a_w.da):
            // the wall must accelerate the liquid next to it with a_w, so
            // grad p = rho (g - a_w).  (The term was -a_w.da before, review
            // C27: for a rotor, a_w = -omega^2 r_perp, so the ghost on the side
            // away from the axis sat above p_i instead of below it, and on the
            // axis side below instead of above -- the opposite of the gradient
            // that keeps the water co-rotating -- by 2 rho omega^2 r |da|, up
            // to ~15 kPa at the pump's tip for |da| = 3h.)
            // The ghost state enters the same Riemann problem; the viscous term
            // below then sees the full 2(v_i-v_w) tangential/normal difference,
            // which is what the legacy normal-only mirror was missing.
            const Real dax = xp0 - s.x[q];
            const Real day = xp1 - s.x[N + q];
            const Real daz = xp2 - s.x[2 * N + q];
            Real aw0, aw1, aw2;
            sph_wall_accel<Real, RAMP>(s, q, aw0, aw1, aw2);
            PL   = pi_;
            PR   = pi_ + rhoi * (GRAV * daz
                                 + (aw0 * dax + aw1 * day + aw2 * daz));
            rhoL = rhoi;
            rhoR = Real(1000.0) + PR * (Real(1.0) / (C0 * C0));
            sph_limit_wall_ghost(PR, rhoR);
            vg0  = Real(2.0) * s.vx[q]         - vi0;
            vg1  = Real(2.0) * s.vx[N + q]     - vi1;
            vg2  = Real(2.0) * s.vx[2 * N + q] - vi2;
            UL   = vi0 * e0 + vi1 * e1 + vi2 * e2;
            UR   = vg0 * e0 + vg1 * e1 + vg2 * e2;
        }
        else if (dbp && s.itype[q] >= Real(-10.0))
        {
            // ---------------- fluid / dynamic boundary particle -------------
            // Crespo et al. 2007: the rigid wall is a real SPH particle with
            // its own rho/p/v, not a mirror.  The wall state enters the same
            // Riemann problem as a fluid neighbour; its density is advanced by
            // the continuity equation accumulated below.
            PL   = pi_;
            PR   = pq;
            rhoL = rhoi;
            rhoR = rhoq;
            UL   = vi0 * e0 + vi1 * e1 + vi2 * e2;
            UR   = s.vx[q] * e0 + s.vx[N + q] * e1 + s.vx[2 * N + q] * e2;
            // d rho_q/dt += rho_q (m_p/rho_p) (v_p-v_q).grad_p W
            const Real dU = (vi0 - s.vx[q]) * w0
                          + (vi1 - s.vx[N + q]) * w1
                          + (vi2 - s.vx[2 * N + q]) * w2;
            atomicAdd(s.drhodt + q, rhoq * (s.mass[p] * rhoi) * dU);
        }
        else
        {
            // ---------------- fluid / (solid or legacy wall) -----------------
            PL   = pi_;
            PR   = pi_ - rhoi * GRAV * (-d2);       // x[2][j]-x[2][i]
            rhoL = rhoi;
            rhoR = Real(1000.0) + PR * (Real(1.0) / (C0 * C0));
            sph_limit_wall_ghost(PR, rhoR);
            // the mirror term is taken about the *wall's* velocity, so a
            // prescribed rotor (or a deck piston) actually drives the fluid;
            // a wall at rest is bit-identical to the original expression.
            UL   = -((vi0 - s.vx[q]) * s.vecn[q]
                   + (vi1 - s.vx[N + q]) * s.vecn[N + q]
                   + (vi2 - s.vx[2 * N + q]) * s.vecn[2 * N + q]);
            UR   = -UL;
        }

        const Real rhoSum = rhoL + rhoR;
        const Real UM = Real(0.5) * (UL + UR)
                      + Real(0.5) * (PL - PR) * (Real(1.0) / (Real(0.5) * rhoSum * C0));
        // SPH_CAV: a wall ghost enters the momentum no lower than cfl (see
        // sph_cav_complete); the continuity term above keeps the raw PR
        Real PRm = PR;
        if constexpr (CAV)
        {
            if (s.itype[q] > Real(0.0)) cpmin = sph_min(cpmin, pq);
            else { PRm = sph_max(PR, cfl); cpmin = sph_min(cpmin, PRm); }
        }
        const Real PM = Real(0.5) * (PL + PRm)
                      + Real(0.5) * (Real(0.5) * rhoSum) * C0 * (UL - UR)
                        * sph_min((Real(3.0) / C0) * sph_max(UL - UR, Real(0.0)), Real(1.0));

        // Diagnostic: weighted fluid-wall contact pressure (Adami/legacy only;
        // DBP already stores its own wall pressure in p[q]).
        if (!dbp && s.itype[q] <= Real(0.0) && s.itype[q] >= Real(-10.0))
        {
            atomicAdd(s.p + q, PM * wc);
            atomicAdd(s.wallW + q, wc);
        }

        adrho += -Real(2.0) * rhoi * (mq * irhoq) * (UL - UM) * wc;
        const Real c = -Real(2.0) * mq * (PM * irhoi * irhoq);
        ad0 += c * w0; ad1 += c * w1; ad2 += c * w2;
        if constexpr (CAV)
        {
            const Real vq = mq * irhoq;
            ce0 += vq * w0; ce1 += vq * w1; ce2 += vq * w2;
        }

        av0 += Real(2.0) * mq * eta * S * (vi0 - vg0) * invfac;
        av1 += Real(2.0) * mq * eta * S * (vi1 - vg1) * invfac;
        av2 += Real(2.0) * mq * eta * S * (vi2 - vg2) * invfac;

        // physical laminar viscosity: same Laplacian form with nu instead of eta
        const Real fnu = (sph_nu > 0.0)
                       ? Real(2.0) * mq * Real(sph_nu) * S * invfac : Real(0.0);
        av0 += fnu * (vi0 - vg0);
        av1 += fnu * (vi1 - vg1);
        av2 += fnu * (vi2 - vg2);

        if (rotor && s.itype[q] == Real(sph_rotor_tag))
        {
            // Equal-and-opposite force on the rotor wall particle q (pressure
            // + viscous part), then its moment about the rotor axis.
            const Real mp   = s.mass[p];
            const Real vfac = Real(2.0) * mq * eta * S * invfac + fnu;
            const Real fx = -(mp * c) * w0 - mp * vfac * (vi0 - vg0);
            const Real fy = -(mp * c) * w1 - mp * vfac * (vi1 - vg1);
            const Real fz = -(mp * c) * w2 - mp * vfac * (vi2 - vg2);
            const Real rx = s.x[q] - Real(sph_rotor_cx);
            const Real ry = s.x[N + q] - Real(sph_rotor_cy);
            const Real rz = s.x[2 * N + q] - Real(sph_rotor_cz);
            const Real ax = Real(sph_rotor_ax), ay = Real(sph_rotor_ay), az = Real(sph_rotor_az);
            const Real dot = fx * (ay * rz - az * ry)
                           + fy * (az * rx - ax * rz)
                           + fz * (ax * ry - ay * rx);
            atomicAdd((Real*)sph_torq_ptr + q, dot);
        }

        asurf += S * mq * irhoq;
    });

    if constexpr (CAV)
        sph_cav_complete(cV, cvap, pi_, irhoi, cpmin, ce0, ce1, ce2, ad0, ad1, ad2);

    s.drhodt[p]   = adrho;
    s.dvxdt[p]    = ad0;
    s.dvxdt[N + p]  = ad1;
    s.dvxdt[2 * N + p] = ad2;
    s.viscos[p]   = av0;
    s.viscos[N + p] = av1;
    s.viscos[2 * N + p] = av2;
    s.SurF[p]     = asurf;
}

// ---------------------------------------------------------------------------
// step 2.1 : fluid side of pass 1  (A5, factored inner loop)
//
// Same physics as k_pass1_fluid, four identities from the review (A5):
//   1. (2-q)^4 - 2(1+2q)(2-q)^3 = -5 q (2-q)^3      -> dW/dr in 4 mults
//   2. only UL - UR is ever used, and it is -(dv.d)/dr for fluid/fluid and
//      -2(vi.n) for a wall
//   3. gradW.d = (dW/dr) * r2 / dr                  -> no component products
//   4. 1/dr, 1/(dr^2+eps2) and 1/rhoSum from ONE division
// About 60 FP64 operations + 1 sqrt + 1 division per neighbour instead of
// about 90 + 1 sqrt + 3 divisions.  Measured deviation against the literal
// version: 6.8e-15 on drhodt, 1.0e-14 on dvxdt, 2.5e-16 on viscos, 8.9e-16 on
// SurF -- the same size as the neighbour-order noise (docs section 11).
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// P1: the neighbour list of one fluid particle, in exactly the order the fused
// kernel visits them (same sph_neigh2, so the same cell order and the same
// within-cell order).  fcnt[p] = -1 marks a particle whose list did not fit in
// fwidth slots; the body kernel then falls back to the traversal for it alone,
// so the result is independent of the width.
// ---------------------------------------------------------------------------
template <class Real>
__global__ void k_fluid_nbr_build(SphPtrsT<Real> s)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= s.d.ntotal) return;
    const Real xp0 = s.x[p], xp1 = s.x[N + p], xp2 = s.x[2 * N + p];
    const int W = s.fwidth;
    int n = 0;
    sph_neigh2(s, p, xp0, xp1, xp2, [&](int q, Real, Real, Real, Real)
    {
        if (n < W) s.fnbr[(size_t)n * s.d.ntotal + p] = q;
        ++n;
    });
    s.fcnt[p] = (n <= W) ? n : -1;
}

// USE_LIST = false: fused traversal (what the port shipped with, and what fp32
// keeps using -- there the body is cheap and the kernel is traversal bound).
// USE_LIST = true : the same body over the recorded list.  The four kernels
// that used to make the fp64 body run under a sparse lane mask are gone.
// ---------------------------------------------------------------------------
// XM picks the extensions, each compiled into its own instantiation so the
// default kernel carries none of their registers or branches (review P31):
//   bit 1  multi-phase pair physics (SPH_PHASE3)
//   bit 2  Zhang et al. (2022) wall extras (SPH_WALL_N, SPH_PENALTY)
// XM = 0 is the single-phase kernel, expression for expression.
template <class Real, bool USE_LIST, bool SORTED = false, bool CAV = false, bool RAMP = false,
          int XM = 0>
__global__ void __launch_bounds__(256, 4) k_pass1_fluid_body(SphPtrsT<Real> s)
{
    constexpr bool MP = (XM & 1) != 0;
    constexpr bool WX = (XM & 2) != 0;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    // S1: thread t -> the t-th particle in cell-sorted order.  About half of the
    // lanes are solid/wall and exit immediately, but the surviving lanes of a
    // warp are one or two cells apart instead of ~30, so the gather addresses
    // are coherent.  Per-particle summation order is unchanged, hence the bits
    // are unchanged.  sorted[] covers numP slots on a decomposed run too; a
    // ghost fluid is skipped by the ntotal test below (ghosts are read, never
    // computed), so this works for K = 1 and K > 1.
    const int p = SORTED ? ((t < s.d.numP) ? s.sorted[t] : s.d.numP) : t;
    if (p >= s.d.ntotal) return;

    const Real C0   = Real(SPH_C0);
    const Real HS   = Real(SPH_HSML);
    const Real GRAV = Real(9.8);
    const Real invh = sph_inv_h<Real>();
    const Real C5   = Real(-5.0) * sph_wq_coe<Real>();
    const Real eps2 = Real(0.01) * HS * HS;
    const Real invC0  = Real(1.0) / C0;
    const Real invC02 = Real(1.0) / (C0 * C0);
    const Real b3     = Real(3.0) * invC0;
    const Real qC0    = Real(0.25) * C0;
    const bool rotor  = (sph_rotor_on != 0);
    const bool dbp    = (sph_wall_dbp != 0);
    const bool adami  = (sph_wall_adami != 0);

    const Real xp0 = s.x[p], xp1 = s.x[p + N], xp2 = s.x[p + 2 * N];
    const Real vi0 = s.vx[p], vi1 = s.vx[N + p], vi2 = s.vx[2 * N + p];
    const Real rhoi = s.rho[p], irhoi = s.irho[p], pi_ = s.p[p];

    // MP: sound speed of p (its phase EOS), and the floor of a wall ghost's
    // pressure: the liquid's EOS floor p_vap (when cavitation is on), the gas
    // well above a full vacuum.  A wall ghost is an image of p itself.
    Real ci = Real(0.0), ic2i = Real(0.0), pgfl = Real(0.0);
    if constexpr (MP)
    {
        ci   = s.c[p];
        ic2i = Real(1.0) / (ci * ci);
        pgfl = sph_is_gas(s, p) ? Real(-0.9 * sph_mp_patm)
                                : ((sph_p_vap < 0.0) ? Real(sph_p_vap) : Real(-1.0e30));
    }
    // MP: sum_q V_q (A_q . gradW) of the light-phase extra stress A = rho v (x) dv
    Real ta0 = Real(0.0), ta1 = Real(0.0), ta2 = Real(0.0);
    // MP: a fluid neighbour had a truncated support last step (|SurFD| < 2.5),
    // so the support of p reaches a void as well (see the post-loop)
    bool nearv = false;

    // SPH_CAV mode 2: the loop also gathers E = sum V_q gradW (over walls too)
    // and the smallest pressure around p; sph_cav_complete uses them.  MP uses
    // E for the void completion and the transport velocity.
    Real ce0 = Real(0.0), ce1 = Real(0.0), ce2 = Real(0.0), cpmin = pi_, cfl = Real(0.0);
    bool cvap = false, cV = false;
    if constexpr (CAV)
    {
        cV   = sph_cav_vapour((double)xp0, (double)xp1, (double)xp2);
        cvap = sph_cav_vapour_iface(s, p, cV);
        cfl  = cV ? Real(sph_cav_p) : Real(0.0);
    }

    Real adrho = Real(0.0), ad0 = Real(0.0), ad1 = Real(0.0), ad2 = Real(0.0);
    Real av0 = Real(0.0), av1 = Real(0.0), av2 = Real(0.0), asurf = Real(0.0);

    auto pair = [&](int q, Real d0, Real d1, Real d2, Real r2)
    {
        if (s.itype[q] == Real(0.0)) return;                 // 1.cpp skips itype == 0
        const Real r2e = r2 + Real(0.0000000000001);        // 1e-13, as in 1.cpp
        const Real dr = sqrt(r2e);
        const Real qk = dr * invh;
        const Real tt = Real(2.0) - qk;
        const Real wc = (qk <= Real(2.0)) ? C5 * qk * (tt * tt * tt) : Real(0.0);

        const Real volq = s.mass[q] * s.irho[q];
        // D1: the deck index, see sph_pair_hi / the comment in k_pass1_fluid
        const Real sfd = s.SurFD[sph_pair_hi(s, p, q)];
        const Real eta = (fabs(sfd) < Real(2.5)) ? Real(sph_eta_surf) : Real(sph_eta_int);
        Real vg0 = s.vx[q], vg1 = s.vx[N + q], vg2 = s.vx[2 * N + q];
        Real PR, rhoR, dUraw;
        const bool fluid = s.itype[q] > Real(0.0);
        const bool dbp_wall = dbp && !fluid && s.itype[q] >= Real(-10.0);
        const bool adami_wall = adami && !fluid && s.itype[q] >= Real(-10.0);
        if constexpr (MP)
        {
            if (fluid && fabs(s.SurFD[q]) < Real(2.5)) nearv = true;   // 0: empty support (k_gas_density)
        }
        if (fluid)
        {
            PR    = s.p[q];
            rhoR  = s.rho[q];
        }
        else if (adami_wall)
        {
            // Adami 2012 ghost: p_g = p_i + rho_i (g - a_w).(r_g-r_i),
            // v_g = 2 v_w - v_i.  d0..d2 are r_i-r_g, so with g = (0,0,-GRAV)
            // p_g = p_i + rho_i (GRAV d2 + a_w.d) (sign of a_w fixed, see
            // k_pass1_fluid).
            Real aw0, aw1, aw2;
            sph_wall_accel<Real, RAMP>(s, q, aw0, aw1, aw2);
            if constexpr (WX)
            {
                // Z22 Eq. (17): the increment is floored at zero, so a wall never
                // pulls the fluid (only the floor is theirs; the sign is Adami's)
                Real dinc = GRAV * d2 + (aw0 * d0 + aw1 * d1 + aw2 * d2);
                if (sph_wall_n != 0 && dinc < Real(0.0)) dinc = Real(0.0);
                PR    = pi_ + rhoi * dinc;
            }
            else
            {
                PR    = pi_ + rhoi * (GRAV * d2
                                      + (aw0 * d0 + aw1 * d1 + aw2 * d2));
            }
            if constexpr (MP)
            {
                if (PR < pgfl) PR = pgfl;
                rhoR  = rhoi + (PR - pi_) * ic2i;
            }
            else
            {
                rhoR  = Real(1000.0) + PR * invC02;
                sph_limit_wall_ghost(PR, rhoR);
            }
            vg0   = Real(2.0) * s.vx[q]         - vi0;
            vg1   = Real(2.0) * s.vx[N + q]     - vi1;
            vg2   = Real(2.0) * s.vx[2 * N + q] - vi2;
        }
        else if (dbp_wall)
        {
            // Dynamic boundary particle: its own rho/p/v enter the same
            // Riemann problem.  dU = -(dUraw*pinv) below, exactly the fluid
            // branch's (vi-vq).e.
            PR    = s.p[q];
            rhoR  = s.rho[q];
        }
        else
        {
            if constexpr (WX)
            {
                Real dinc = GRAV * d2;
                if (sph_wall_n != 0 && dinc < Real(0.0)) dinc = Real(0.0);
                PR    = pi_ + rhoi * dinc;
            }
            else
            {
                PR    = pi_ + rhoi * GRAV * d2;             // pi - rho g (z_q - z_p)
            }
            if constexpr (MP)
            {
                if (PR < pgfl) PR = pgfl;
                rhoR  = rhoi + (PR - pi_) * ic2i;
            }
            else
            {
                rhoR  = Real(1000.0) + PR * invC02;
                sph_limit_wall_ghost(PR, rhoR);
            }
        }

        const Real dv0 = vi0 - vg0;
        const Real dv1 = vi1 - vg1;
        const Real dv2 = vi2 - vg2;

        if (fluid || dbp_wall || adami_wall)
        {
            dUraw = dv0 * d0 + dv1 * d1 + dv2 * d2;         // (vi-vg).d, /dr later
            if constexpr (WX)
            {
                // Z22 Eq. (16): the fluid-solid Riemann problem is posed along the
                // wall normal; the dr keeps dU = -(dUraw/dr) a velocity
                if (sph_wall_n != 0 && !fluid)
                    dUraw = dr * (dv0 * s.vecn[q] + dv1 * s.vecn[N + q]
                                  + dv2 * s.vecn[2 * N + q]);
            }
        }
        else
            // mirror about the *wall's* velocity: a prescribed rotor (or a deck
            // piston) drives the fluid through this term; a wall at rest is
            // bit-identical to the original expression.
            dUraw = Real(-2.0) * (dv0 * s.vecn[q] + dv1 * s.vecn[N + q]
                                  + dv2 * s.vecn[2 * N + q]);

        Real pinv, inv_v, ULmUM, PM, kap = Real(1.0);
        if constexpr (!MP)
        {
            // one division gives 1/rhoSum, 1/dr and 1/(dr^2+eps2)
            const Real rhoSum = rhoi + rhoR;
            const Real den_v  = r2e + eps2;
            const Real R      = Real(1.0) / ((dr * den_v) * rhoSum);
            const Real inv_rs = R * (dr * den_v);               // 1/rhoSum
            const Real t1     = R * rhoSum;                     // 1/(dr*den_v)
            pinv              = t1 * den_v;                     // 1/dr
            inv_v             = t1 * dr;                        // 1/(dr^2+eps2)

            const Real dU    = (fluid || dbp_wall || adami_wall)
                                 ? -(dUraw * pinv) : dUraw;     // UL - UR
            ULmUM            = Real(0.5) * dU - (pi_ - PR) * inv_rs * invC0;
            const Real beta  = sph_min(b3 * sph_max(dU, Real(0.0)), Real(1.0));
            // SPH_CAV: a wall ghost enters the momentum no lower than cfl (see
            // sph_cav_complete); the continuity term above keeps the raw PR
            Real PRm = PR;
            if constexpr (CAV)
            {
                if (fluid) cpmin = sph_min(cpmin, PR);
                else { PRm = sph_max(PR, cfl); cpmin = sph_min(cpmin, PRm); }
            }
            PM               = Real(0.5) * (pi_ + PRm) + qC0 * rhoSum * dU * beta;
        }
        else
        {
            // Acoustic Riemann solver with the impedances Z = rho c of both
            // states (Rezavand et al. 2020 Eq. 8, Zhang et al. 2017 limiter):
            //   U* = (Z_L U_L + Z_R U_R + P_L - P_R) / (Z_L + Z_R)
            //   P* = (Z_L P_R + Z_R P_L + Z_L Z_R beta (U_L - U_R)) / (Z_L + Z_R)
            //   beta = min(3 max(U_L - U_R, 0) / cbar, 1),  cbar = (c_L + c_R)/2
            // so U_L - U* = (Z_R dU - (P_L - P_R)) / (Z_L + Z_R).  Equal states
            // give back the single-phase expressions above.  One division gives
            // 1/(Z_L+Z_R), 1/(c_L+c_R), 1/(rho_L+rho_R), 1/dr and 1/(dr^2+eps2).
            const Real cq     = fluid ? s.c[q] : ci;          // a ghost is an image of p
            const Real Zi     = rhoi * ci;
            const Real Zq     = rhoR * cq;
            const Real Zs     = Zi + Zq;
            const Real cs     = ci + cq;
            const Real rhoSum = rhoi + rhoR;
            const Real den_v  = r2e + eps2;
            const Real a      = dr * den_v;
            const Real R      = Real(1.0) / (((a * Zs) * cs) * rhoSum);
            const Real Ra     = R * a;
            const Real inv_Zs = (Ra * cs) * rhoSum;
            const Real inv_cs = (Ra * Zs) * rhoSum;
            const Real inv_rs = (Ra * Zs) * cs;
            const Real t1     = ((R * Zs) * cs) * rhoSum;       // 1/(dr*den_v)
            pinv              = t1 * den_v;                     // 1/dr
            inv_v             = t1 * dr;                        // 1/(dr^2+eps2)

            const Real dU    = (fluid || dbp_wall || adami_wall)
                                 ? -(dUraw * pinv) : dUraw;     // UL - UR
            ULmUM            = (Zq * dU - (pi_ - PR)) * inv_Zs;
            const Real beta  = sph_min(Real(6.0) * sph_max(dU, Real(0.0)) * inv_cs, Real(1.0));
            PM               = (Zq * pi_ + Zi * PR) * inv_Zs + (Zi * Zq * inv_Zs) * beta * dU;
            // harmonic mean of the dynamic viscosities, mu_ij = 2 mu_i mu_q/(mu_i+mu_q)
            // with mu = rho nu: the kinematic coefficient of p becomes
            // nu 2 rho_q/(rho_i+rho_q), the pair force stays equal and opposite
            if (fluid) kap = Real(2.0) * rhoR * inv_rs;
        }

        // Diagnostic: weighted fluid-wall contact pressure (Adami/legacy only).
        if (!dbp && s.itype[q] <= Real(0.0) && s.itype[q] >= Real(-10.0))
        {
            atomicAdd(s.p + q, PM * wc);
            atomicAdd(s.wallW + q, wc);
        }

        const Real gk = wc * pinv;                          // gradW = gk * d
        const Real S  = gk * r2;                            // gradW . d

        if (dbp_wall)
        {
            // Continuity equation of the wall particle q:
            // d rho_q/dt += rho_q (m_p/rho_p) (v_p-v_q).grad_p W
            atomicAdd(s.drhodt + q, s.rho[q] * (s.mass[p] * rhoi) * gk * dUraw);
        }

        adrho += Real(-2.0) * rhoi * volq * ULmUM * wc;
        const Real cg = Real(-2.0) * volq * irhoi * PM * gk;
        ad0 += cg * d0; ad1 += cg * d1; ad2 += cg * d2;
        if constexpr (CAV || MP)
        {
            const Real vg = volq * gk;
            ce0 += vg * d0; ce1 += vg * d1; ce2 += vg * d2;
        }

        Real f = Real(2.0) * volq * eta * S * inv_v;
        if constexpr (MP) f *= kap;
        av0 += f * dv0; av1 += f * dv1; av2 += f * dv2;

        // physical laminar viscosity (Shao & Lo form), see k_pass1_fluid
        Real fnu = (sph_nu > 0.0) ? Real(2.0) * volq * Real(sph_nu) * S * inv_v
                                  : Real(0.0);
        if constexpr (MP) fnu *= kap;
        av0 += fnu * dv0; av1 += fnu * dv1; av2 += fnu * dv2;

        if constexpr (MP)
        {
            // light-phase extra stress of the neighbour, A_q . gradW with
            // A_q = rho_q v_q (x) dv_q (Rezavand 2020 Eq. 12); dv_q is q's
            // transport-velocity correction of the previous step (zero for the
            // liquid), so no thread reads what another one writes.
            if (sph_mp_tvf != 0 && fluid && sph_is_gas(s, q))
            {
                const Real dq = s.vt[q] * d0 + s.vt[N + q] * d1 + s.vt[2 * N + q] * d2;
                const Real sA = volq * rhoR * dq * gk;
                ta0 += sA * vg0; ta1 += sA * vg1; ta2 += sA * vg2;
            }
        }

        if constexpr (WX)
        {
            // Zhang et al. (2022) Eq. (20)-(22): penalty force repelling a fluid
            // particle from a solid boundary.  Their Sec. 3.4 reports that the
            // penetration is seen on the LIGHT phase in high-density-ratio
            // flows.  Gamma = |p_i (r_ia.n_a)| (1-beta)^2 0.01 hs/hf with
            // beta = 2 (r_ia.n_a)/hs; no reaction on the solid ("no opposite
            // force imposed on solid particles").
            if (sph_penalty_on != 0 && !fluid)
            {
                const Real vn0 = s.vecn[q], vn1 = s.vecn[N + q], vn2 = s.vecn[2 * N + q];
                const Real dn  = d0 * vn0 + d1 * vn1 + d2 * vn2;
                const Real bet = Real(2.0) * dn * Real(sph_penalty_invhs);
                if (bet <= Real(1.0))
                {
                    const Real tb = Real(1.0) - bet;
                    const Real G  = fabs(pi_ * dn) * tb * tb * Real(sph_penalty_c);
                    const Real cp = Real(-2.0) * volq * irhoi * G * wc;
                    ad0 += cp * vn0;
                    ad1 += cp * vn1;
                    ad2 += cp * vn2;
                }
            }
        }

        if (rotor && s.itype[q] == Real(sph_rotor_tag))
        {
            // Equal-and-opposite force on the rotor wall particle q (pressure
            // + viscous part), then its moment about the rotor axis.
            const Real mp  = s.mass[p];
            const Real fx = -(mp * cg) * d0 - mp * (f + fnu) * dv0;
            const Real fy = -(mp * cg) * d1 - mp * (f + fnu) * dv1;
            const Real fz = -(mp * cg) * d2 - mp * (f + fnu) * dv2;
            const Real rx = s.x[q] - Real(sph_rotor_cx);
            const Real ry = s.x[N + q] - Real(sph_rotor_cy);
            const Real rz = s.x[2 * N + q] - Real(sph_rotor_cz);
            const Real ax = Real(sph_rotor_ax), ay = Real(sph_rotor_ay), az = Real(sph_rotor_az);
            const Real dot = fx * (ay * rz - az * ry)
                           + fy * (az * rx - ax * rz)
                           + fz * (ax * ry - ay * rx);
            atomicAdd((Real*)sph_torq_ptr + q, dot);
        }

        asurf += S * volq;
    };

    if (USE_LIST)
    {
        const int n = s.fcnt[p];
        if (n >= 0)
        {
            for (int j = 0; j < n; ++j)
            {
                const int q = s.fnbr[(size_t)j * s.d.ntotal + p];
                const Real d0 = xp0 - s.x[q];
                const Real d1 = xp1 - s.x[N + q];
                const Real d2 = xp2 - s.x[2 * N + q];
                // the same expression sph_neigh2 uses, so the same bits
                const Real r2 = sph_add_rn(sph_add_rn(sph_mul_rn(d0, d0), sph_mul_rn(d1, d1)),
                                           sph_mul_rn(d2, d2));
                pair(q, d0, d1, d2, r2);
            }
        }
        else
        {
            sph_neigh2(s, p, xp0, xp1, xp2, pair);          // did not fit: fused
        }
    }
    else
    {
        sph_neigh2(s, p, xp0, xp1, xp2, pair);
    }

    if constexpr (CAV)
        sph_cav_complete(cV, cvap, pi_, irhoi, cpmin, ce0, ce1, ce2, ad0, ad1, ad2);

    if constexpr (MP)
    {
        const bool gas_i = sph_is_gas(s, p);
        // Void completion.  Where the support is truncated the missing
        // neighbours are a void at pressure pv, and completing the sum adds
        // (p_i + pv) E / rho_i, E = sum_q V_q gradW: the pair force of a void at
        // pv with P* = (p_i + pv)/2.  A gas particle borders the atmosphere
        // (pv = 0 gauge).  A liquid particle that is cavitating (it carries
        // vapour, or its pressure is within dp of p_vap, or the deck has no open
        // liquid surface: SPH_MP_OPEN=0) borders vapour (pv = p_vap); any other
        // liquid keeps the single-phase free surface (no completion).
        //
        // Truncated means: |sum V gradW.r| < 2.5 (-3 when full) for p, or for a
        // fluid neighbour last step.  The own test alone misses the second row
        // under a surface (-2.83 on a lattice, |E| = 14 /m, and above -2.95 at
        // 10 % disorder), which the absolute pressure below would then push
        // into the void at 2 p_atm |E| / rho (2e6 m/s^2 for air); the neighbour
        // test flags rows 0-2 up to 20 % disorder (surf_check2.py).
        //
        // Tension.  The pair forces above use gauge pressures, and a fluid below
        // the gauge zero (the upper air of a closed tank, air drawn into the pump
        // eye, a liquid in tension down to p_vap) is in tension: every pair
        // attracts, and a gas particle next to a slightly irregular liquid
        // surface is pulled into the liquid (measured: 8 mm in 2 ms at -500 Pa).
        // A background pressure p_b removes it; on particle i it adds
        // -2 p_b E / rho_i and nothing else, so it is applied as that term (the
        // pair loop, the wall diagnostic and the rotor torque keep gauge values).
        //   It cannot be one large constant: a fluid row sliding past a fixed
        // wall lattice sees E oscillate with its offset (|E| up to 0.039 /m in
        // the first row, 0.055 /m in the second), so a constant p_b is a
        // washboard that the rows by a wall need a pressure gradient of
        // 2 p_b |E| (8-11 kPa/m at p_atm) to slide over.  Measured at p_b = p_atm:
        // a 0.3 m barometer column hung in its tube, and the dam break's air
        // locked to the walls, built +-700 Pa and slowed the collapse by 26 %
        // (2 kPa: as single-phase; 10 kPa: -2.5 %; 25 kPa: -8 %).
        //   So each particle's own pressure is lifted only as far as needed:
        //     p_b,i = max(0, p_f - p_i),   effective pressure max(p_i, p_f)
        // (SPH_MP_PB=tic,p_f; the tensile instability control of delta+-SPH, Sun
        // et al. 2018, with a floor).  Where |p| << p_f it is a constant p_f;
        // a liquid in deep tension (p_vap = -99 kPa) gets p_f - p_i, and only
        // there, which in the pump is the fast flow at the eye and the blades.
        // Two neighbours' p_b differ by their pressure difference, so the
        // momentum error is that of the difference form of the gradient.  The
        // floor p_f = 5 kPa keeps the gas ordered (p_f = 0: the resting air of
        // the rest case stirred itself to 2 m/s) at a wall lock of 0.4-0.55 kPa/m.
        // SPH_MP_PB=<Pa> gives a constant background instead.  Rejected, with
        // numbers in the review: p_b on the gas only, or on the liquid only next
        // to the gas (1100-2500 gas particles in the water in 0.2 s), and the
        // wall-normal part of a wall's gradient only (|E| = 30 /m at a corner).
        //   Where the support is truncated the completion replaces it: written
        // for p + p_b, its + (p_i + pv + 2 p_b) E / rho_i cancels the background
        // and leaves (p_i + pv) E / rho_i, the gauge form.
        const bool trunc = nearv || fabs(asurf) < Real(2.5);
        if (trunc)
        {
            Real k = Real(0.0);
            if (gas_i)
                k = pi_ * irhoi;
            else if (sph_p_vap < 0.0
                     && (sph_mp_open == 0 || s.alpha[p] > Real(0.0)
                         || pi_ < Real(sph_p_vap + sph_mp_dp)))
                k = (pi_ + Real(sph_p_vap)) * irhoi;
            ad0 += k * ce0; ad1 += k * ce1; ad2 += k * ce2;
        }
        else
        {
            const Real pb = (sph_mp_pbt != 0) ? sph_max(Real(sph_mp_pfl) - pi_, Real(0.0))
                                              : Real(sph_mp_pbm);
            const Real k = Real(-2.0) * pb * irhoi;
            ad0 += k * ce0; ad1 += k * ce1; ad2 += k * ce2;
        }
        // Transport velocity of the light phase (Rezavand 2020 Eq. 11-12, the
        // Adami 2013 form): the particle is advected with v + dv,
        //     dv = -dt (2 p_b / rho) E,
        // and its momentum carries the extra stress
        //     + (1/rho_i) sum_q V_q (A_i + A_q) . gradW,   A = rho v (x) dv.
        // dv of this step goes to vtn (k_update_pos moves the particle with it);
        // A uses the previous step's dv (vt) for p and every neighbour alike.
        // rho is not taken below rho0 in dv, so an expanded gas does not shift
        // faster than the lattice relaxes (12 % of a displacement per step at
        // p_b = 4 rho0 c^2, see the review).  No shift where the support is
        // truncated: there E measures the void, not the disorder.
        if (sph_mp_tvf != 0)
        {
            ad0 += irhoi * ta0; ad1 += irhoi * ta1; ad2 += irhoi * ta2;
            if (gas_i)
            {
                const Real u0 = s.vt[p], u1 = s.vt[N + p], u2 = s.vt[2 * N + p];
                const Real de = u0 * ce0 + u1 * ce1 + u2 * ce2;
                ad0 += vi0 * de; ad1 += vi1 * de; ad2 += vi2 * de;
                Real n0 = Real(0.0), n1 = Real(0.0), n2 = Real(0.0);
                if (!trunc)
                {
                    const Real kb = Real(-2.0 * SPH_DT) * Real(sph_mp_pb)
                                  / sph_max(rhoi, s.rho0[p]);
                    n0 = kb * ce0; n1 = kb * ce1; n2 = kb * ce2;
                }
                s.vtn[p] = n0; s.vtn[N + p] = n1; s.vtn[2 * N + p] = n2;
            }
        }
    }

    s.drhodt[p]   = adrho;
    s.dvxdt[p]    = ad0;
    s.dvxdt[N + p]  = ad1;
    s.dvxdt[2 * N + p] = ad2;
    s.viscos[p]   = av0;
    s.viscos[N + p] = av1;
    s.viscos[2 * N + p] = av2;
    s.SurF[p]     = asurf;
}

// ---------------------------------------------------------------------------
// step 2.1 : solid side of pass 1  (deformation gradient + friction rate)
// ---------------------------------------------------------------------------
template <class Real>
__global__ void k_pass1_solid(SphPtrsT<Real> s)
{
    const Real invh = sph_inv_h<Real>();

    // P11: over slots (owned solids + layer-1 ghost solids)
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= s.d.nsolC) return;
    const int p = sph_sol_particle(s, k);

    const Real xp0 = s.x[p], xp1 = s.x[N + p], xp2 = s.x[2 * N + p];
    const Real vi0 = s.vx[p], vi1 = s.vx[N + p], vi2 = s.vx[2 * N + p];
    const Real Xp0 = s.X0[p], Xp1 = s.X0[N + p], Xp2 = s.X0[2 * N + p];

    // fp32 build: accumulate H = F - I from displacement differences u[j]-u[i].
    // sum_j w (X0[j]-X0[i]) (x) (A g0) = I by construction of A, so the result is
    // the same tensor, but the float mantissa is spent on the strain (1e-5..1e-3)
    // instead of on the absolute position (ulp(x) ~ 6e-8 m = 6e-6 in F).
    // Not valid for a particle whose A fell back to the identity in k_gra_invert.
    const bool lowp = (sizeof(Real) < sizeof(double));
    const Real up0 = lowp ? s.u[p] : Real(0.0);
    const Real up1 = lowp ? s.u[N + p] : Real(0.0);
    const Real up2 = lowp ? s.u[2 * N + p] : Real(0.0);

    const Real Ap0 = s.A[p],         Ap1 = s.A[N + p],     Ap2 = s.A[2 * N + p];
    const Real Ap3 = s.A[3 * N + p], Ap4 = s.A[4 * N + p], Ap5 = s.A[5 * N + p];
    const Real Ap6 = s.A[6 * N + p], Ap7 = s.A[7 * N + p], Ap8 = s.A[8 * N + p];

    Real F11 = Real(0.0), F12 = Real(0.0), F13 = Real(0.0);
    Real F21 = Real(0.0), F22 = Real(0.0), F23 = Real(0.0);
    Real F31 = Real(0.0), F32 = Real(0.0), F33 = Real(0.0);
    Real D11 = Real(0.0), D12 = Real(0.0), D13 = Real(0.0);
    Real D21 = Real(0.0), D22 = Real(0.0), D23 = Real(0.0);
    Real D31 = Real(0.0), D32 = Real(0.0), D33 = Real(0.0);

    sph_neigh2(s, p, xp0, xp1, xp2, [&](int q, Real d0, Real d1, Real d2, Real)
    {
        if (s.itype[q] >= Real(-10.0)) return;              // solid/solid only

        // P13: only solid particles have a pack slot
        const bool inpack = sph_has_sol_slot(s, q);
        const int kq = inpack ? sph_sol_slot(s, q) : 0;
        const Real* pk = s.solidPack + (size_t)kq * 14;
        const Real qX0 = inpack ? pk[0] : s.X0[q];
        const Real qX1 = inpack ? pk[1] : s.X0[N + q];
        const Real qX2 = inpack ? pk[2] : s.X0[2 * N + q];
        const Real gX0 = Xp0 - qX0;
        const Real gX1 = Xp1 - qX1;
        const Real gX2 = Xp2 - qX2;
        const Real Dr = sqrt(gX0 * gX0 + gX1 * gX1 + gX2 * gX2);
        const Real pinvDr = Real(1.0) / Dr;
        const Real qr = Dr * invh;
        const Real wc = sph_wq<Real>(qr);
        const Real g0x = wc * (gX0 * pinvDr);
        const Real g0y = wc * (gX1 * pinvDr);
        const Real g0z = wc * (gX2 * pinvDr);

        const Real vec0 = Ap0 * g0x + Ap1 * g0y + Ap2 * g0z;
        const Real vec1 = Ap3 * g0x + Ap4 * g0y + Ap5 * g0z;
        const Real vec2 = Ap6 * g0x + Ap7 * g0y + Ap8 * g0z;

        const Real w = inpack ? (pk[13] * (Real(1.0) / pk[12]))
                              : (s.mass[q] * (Real(1.0) / s.rho0[q]));
        const Real Dx0 = lowp ? (s.u[q] - up0)         : -d0;   // x[j]-x[i]  (fp32: u[j]-u[i])
        const Real Dx1 = lowp ? (s.u[N + q] - up1)     : -d1;
        const Real Dx2 = lowp ? (s.u[2 * N + q] - up2) : -d2;

        F11 += w * Dx0 * vec0;  F12 += w * Dx0 * vec1;  F13 += w * Dx0 * vec2;
        F21 += w * Dx1 * vec0;  F22 += w * Dx1 * vec1;  F23 += w * Dx1 * vec2;
        F31 += w * Dx2 * vec0;  F32 += w * Dx2 * vec1;  F33 += w * Dx2 * vec2;

        const Real dv0 = s.vx[q] - vi0;
        const Real dv1 = s.vx[N + q] - vi1;
        const Real dv2 = s.vx[2 * N + q] - vi2;

        D11 += w * dv0 * g0x;   D12 += w * dv0 * g0y;   D13 += w * dv0 * g0z;
        D21 += w * dv1 * g0x;   D22 += w * dv1 * g0y;   D23 += w * dv1 * g0z;
        D31 += w * dv2 * g0x;   D32 += w * dv2 * g0y;   D33 += w * dv2 * g0z;
    });

    s.F[p] = F11; s.F[N + p] = F12; s.F[2 * N + p] = F13;
    s.F[3 * N + p] = F21; s.F[4 * N + p] = F22; s.F[5 * N + p] = F23;
    s.F[6 * N + p] = F31; s.F[7 * N + p] = F32; s.F[8 * N + p] = F33;

    s.DFdt[p] = D11; s.DFdt[N + p] = D12; s.DFdt[2 * N + p] = D13;
    s.DFdt[3 * N + p] = D21; s.DFdt[4 * N + p] = D22; s.DFdt[5 * N + p] = D23;
    s.DFdt[6 * N + p] = D31; s.DFdt[7 * N + p] = D32; s.DFdt[8 * N + p] = D33;
}

// ---------------------------------------------------------------------------
// A3: same physics from the static pair list.  Per pair the cost drops to
//     F    += (x_q - x_p) (x) B
//     DFdt += (v_q - v_p) (x) G
// because G and B already carry the reference-configuration weight, the kernel
// gradient and the gradient-correction matrices.  No distance test, no sqrt.
// ---------------------------------------------------------------------------
template <class Real, bool LEAN>
__global__ void k_pass1_solid_static(SphPtrsT<Real> s)
{
    // P11: over slots -- owned solids plus the layer-1 ghost solids, which have to
    // produce their own F/DFdt (and hence their own Pia) so that E2 can go away.
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= s.d.nsolC) return;
    const int p = sph_sol_particle(s, k);

    const bool lowp = (sizeof(Real) < sizeof(double));
    const Real xp0 = s.x[p], xp1 = s.x[N + p], xp2 = s.x[2 * N + p];
    const Real vi0 = s.vx[p], vi1 = s.vx[N + p], vi2 = s.vx[2 * N + p];
    const Real up0 = lowp ? s.u[p] : Real(0.0);
    const Real up1 = lowp ? s.u[N + p] : Real(0.0);
    const Real up2 = lowp ? s.u[2 * N + p] : Real(0.0);

    // A6: the lean list needs the particle's own reference position and its own
    // gradient-correction matrix to rebuild B = A_p * G on the fly.
    Real Xp0 = Real(0.0), Xp1 = Real(0.0), Xp2 = Real(0.0);
    Real Ap0 = Real(0.0), Ap1 = Real(0.0), Ap2 = Real(0.0);
    Real Ap3 = Real(0.0), Ap4 = Real(0.0), Ap5 = Real(0.0);
    Real Ap6 = Real(0.0), Ap7 = Real(0.0), Ap8 = Real(0.0);
    if constexpr (LEAN)
    {
        Xp0 = s.X0[p]; Xp1 = s.X0[N + p]; Xp2 = s.X0[2 * N + p];
        Ap0 = s.A[p];         Ap1 = s.A[N + p];     Ap2 = s.A[2 * N + p];
        Ap3 = s.A[3 * N + p]; Ap4 = s.A[4 * N + p]; Ap5 = s.A[5 * N + p];
        Ap6 = s.A[6 * N + p]; Ap7 = s.A[7 * N + p]; Ap8 = s.A[8 * N + p];
    }

    Real F11 = Real(0.0), F12 = Real(0.0), F13 = Real(0.0);
    Real F21 = Real(0.0), F22 = Real(0.0), F23 = Real(0.0);
    Real F31 = Real(0.0), F32 = Real(0.0), F33 = Real(0.0);
    Real D11 = Real(0.0), D12 = Real(0.0), D13 = Real(0.0);
    Real D21 = Real(0.0), D22 = Real(0.0), D23 = Real(0.0);
    Real D31 = Real(0.0), D32 = Real(0.0), D33 = Real(0.0);

    const int n = s.sCnt[k];
    for (int j = 0; j < n; ++j)
    {
        const size_t e = (size_t)j * s.d.nsolC + k;
        const int q = s.sQ[e];

        Real bx, by, bz, gx, gy, gz;
        if constexpr (LEAN)
        {
            const int kq = sph_has_sol_slot(s, q) ? sph_sol_slot(s, q) : -1;
            if (kq < 0) continue;
            solid_pair_G_lean(s.solidPack + (size_t)kq * 14, Xp0, Xp1, Xp2, gx, gy, gz);
            bx = Ap0 * gx + Ap1 * gy + Ap2 * gz;
            by = Ap3 * gx + Ap4 * gy + Ap5 * gz;
            bz = Ap6 * gx + Ap7 * gy + Ap8 * gz;
        }
        else
        {
            const size_t L = (size_t)s.sw;
            bx = s.sB[e]; by = s.sB[L + e]; bz = s.sB[2 * L + e];
            gx = s.sG[e]; gy = s.sG[L + e]; gz = s.sG[2 * L + e];
        }

        const Real Dx0 = lowp ? (s.u[q] - up0)         : (s.x[q] - xp0);
        const Real Dx1 = lowp ? (s.u[N + q] - up1)     : (s.x[N + q] - xp1);
        const Real Dx2 = lowp ? (s.u[2 * N + q] - up2) : (s.x[2 * N + q] - xp2);
        const Real dv0 = s.vx[q] - vi0;
        const Real dv1 = s.vx[N + q] - vi1;
        const Real dv2 = s.vx[2 * N + q] - vi2;

        F11 += Dx0 * bx;  F12 += Dx0 * by;  F13 += Dx0 * bz;
        F21 += Dx1 * bx;  F22 += Dx1 * by;  F23 += Dx1 * bz;
        F31 += Dx2 * bx;  F32 += Dx2 * by;  F33 += Dx2 * bz;

        D11 += dv0 * gx;  D12 += dv0 * gy;  D13 += dv0 * gz;
        D21 += dv1 * gx;  D22 += dv1 * gy;  D23 += dv1 * gz;
        D31 += dv2 * gx;  D32 += dv2 * gy;  D33 += dv2 * gz;
    }

    s.F[p] = F11; s.F[N + p] = F12; s.F[2 * N + p] = F13;
    s.F[3 * N + p] = F21; s.F[4 * N + p] = F22; s.F[5 * N + p] = F23;
    s.F[6 * N + p] = F31; s.F[7 * N + p] = F32; s.F[8 * N + p] = F33;

    s.DFdt[p] = D11; s.DFdt[N + p] = D12; s.DFdt[2 * N + p] = D13;
    s.DFdt[3 * N + p] = D21; s.DFdt[4 * N + p] = D22; s.DFdt[5 * N + p] = D23;
    s.DFdt[6 * N + p] = D31; s.DFdt[7 * N + p] = D32; s.DFdt[8 * N + p] = D33;
}

// ---------------------------------------------------------------------------
// step 2.3 : solid constitution (needs the freshly reduced F / DFdt)
// ---------------------------------------------------------------------------
template <class Real>
__global__ void k_constitution(SphPtrsT<Real> s)
{
    // P11: over slots -- a layer-1 ghost solid runs the same law as its owner, with
    // the same A3 partner list, so its rho/Pia are bit-identical and E2 is gone.
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= s.d.nsolC) return;
    const int p = sph_sol_particle(s, k);

    // Evaluated in double for BOTH precisions (C = calculation type).  For Real =
    // double nothing changes.  For Real = float: the law is ill conditioned
    // (lambda*log10(J) and F - F^-T with J ~ 1), it is only ~300 operations for each
    // of the 60 k solid particles, and s.F holds F - I there (see k_pass1_solid), so
    // the identity is restored here, in double.
    typedef double C;
    const bool lowp = (sizeof(Real) < sizeof(double));

    const C MU = C(SPH_MUYOU);
    const C LA = C(SPH_LAMD);

    const C F11 = lowp ? C(1.0) + C(s.F[p]) : C(s.F[p]);
    const C F12 = s.F[N + p],       F13 = s.F[2 * N + p];
    const C F21 = s.F[3 * N + p];
    const C F22 = lowp ? C(1.0) + C(s.F[4 * N + p]) : C(s.F[4 * N + p]);
    const C F23 = s.F[5 * N + p];
    const C F31 = s.F[6 * N + p], F32 = s.F[7 * N + p];
    const C F33 = lowp ? C(1.0) + C(s.F[8 * N + p]) : C(s.F[8 * N + p]);

    const C A11 = s.A[p],       A12 = s.A[N + p],       A13 = s.A[2 * N + p];
    const C A21 = s.A[3 * N + p], A22 = s.A[4 * N + p], A23 = s.A[5 * N + p];
    const C A31 = s.A[6 * N + p], A32 = s.A[7 * N + p], A33 = s.A[8 * N + p];

    const C d11 = s.DFdt[p],       d12 = s.DFdt[N + p],       d13 = s.DFdt[2 * N + p];
    const C d21 = s.DFdt[3 * N + p], d22 = s.DFdt[4 * N + p], d23 = s.DFdt[5 * N + p];
    const C d31 = s.DFdt[6 * N + p], d32 = s.DFdt[7 * N + p], d33 = s.DFdt[8 * N + p];

    // DFdtB = DFdt * A
    const C b11 = d11 * A11 + d12 * A21 + d13 * A31;
    const C b12 = d11 * A12 + d12 * A22 + d13 * A32;
    const C b13 = d11 * A13 + d12 * A23 + d13 * A33;
    const C b21 = d21 * A11 + d22 * A21 + d23 * A31;
    const C b22 = d21 * A12 + d22 * A22 + d23 * A32;
    const C b23 = d21 * A13 + d22 * A23 + d23 * A33;
    const C b31 = d31 * A11 + d32 * A21 + d33 * A31;
    const C b32 = d31 * A12 + d32 * A22 + d33 * A32;
    const C b33 = d31 * A13 + d32 * A23 + d33 * A33;

    const C Jacb = F11 * F22 * F33 + F31 * F12 * F23 + F21 * F32 * F13
                    - F31 * F22 * F13 - F11 * F32 * F23 - F12 * F21 * F33 + C(0.0);

    const C rho0 = s.rho0[p];
    s.rho[p] = Real((fabs(Jacb) < C(0.000001)) ? C(1000.0) : rho0 / Jacb);
    s.irho[p] = Real(1.0) / s.rho[p];

    const C paii = C(0.25) * rho0 * C(1000.0) * C(SPH_HSML);

    const C SD11 = paii * (b11 * F11 + b21 * F21 + b31 * F31 + F11 * b11 + F21 * b21 + F31 * b31);
    const C SD12 = paii * (b11 * F12 + b21 * F22 + b31 * F32 + F11 * b12 + F21 * b22 + F31 * b32);
    const C SD13 = paii * (b11 * F13 + b21 * F23 + b31 * F33 + F11 * b13 + F21 * b23 + F31 * b33);
    const C SD21 = paii * (b12 * F11 + b22 * F21 + b32 * F31 + F12 * b11 + F22 * b21 + F32 * b31);
    const C SD22 = paii * (b12 * F12 + b22 * F22 + b32 * F32 + F12 * b12 + F22 * b22 + F32 * b32);
    const C SD23 = paii * (b12 * F13 + b22 * F23 + b32 * F33 + F12 * b13 + F22 * b23 + F32 * b33);
    const C SD31 = paii * (b13 * F11 + b23 * F21 + b33 * F31 + F13 * b11 + F23 * b21 + F33 * b31);
    const C SD32 = paii * (b13 * F12 + b23 * F22 + b33 * F32 + F13 * b12 + F23 * b22 + F33 * b32);
    const C SD33 = paii * (b13 * F13 + b23 * F23 + b33 * F33 + F13 * b13 + F23 * b23 + F33 * b33);

    // F^-1 (cofactors / det)
    C n11 =  (F22 * F33 - F32 * F23) / Jacb;
    C n12 = -(F12 * F33 - F32 * F13) / Jacb;
    C n13 =  (F12 * F23 - F22 * F13) / Jacb;
    C n21 = -(F21 * F33 - F31 * F23) / Jacb;
    C n22 =  (F11 * F33 - F13 * F31) / Jacb;
    C n23 = -(F11 * F23 - F21 * F13) / Jacb;
    C n31 =  (F21 * F32 - F31 * F22) / Jacb;
    C n32 = -(F11 * F32 - F31 * F12) / Jacb;
    C n33 =  (F11 * F22 - F21 * F12) / Jacb;

    // PD = F * SD
    const C PD11 = F11 * SD11 + F12 * SD21 + F13 * SD31;
    const C PD12 = F11 * SD12 + F12 * SD22 + F13 * SD32;
    const C PD13 = F11 * SD13 + F12 * SD23 + F13 * SD33;
    const C PD21 = F21 * SD11 + F22 * SD21 + F23 * SD31;
    const C PD22 = F21 * SD12 + F22 * SD22 + F23 * SD32;
    const C PD23 = F21 * SD13 + F22 * SD23 + F23 * SD33;
    const C PD31 = F31 * SD11 + F32 * SD21 + F33 * SD31;
    const C PD32 = F31 * SD12 + F32 * SD22 + F33 * SD32;
    const C PD33 = F31 * SD13 + F32 * SD23 + F33 * SD33;

    // F^-T
    const C t11 = n11, t12 = n21, t13 = n31;
    const C t21 = n12, t22 = n22, t23 = n32;
    const C t31 = n13, t32 = n23, t33 = n33;

    const C lg = log10(Jacb);
    Real* pb = s.Pia + (size_t)sph_sol_slot(s, p) * SPH_PIA_STRIDE;
    pb[0] = Real(MU * (F11 - t11) + LA * lg * t11 + PD11);
    pb[1] = Real(MU * (F12 - t12) + LA * lg * t12 + PD12);
    pb[2] = Real(MU * (F13 - t13) + LA * lg * t13 + PD13);
    pb[3] = Real(MU * (F21 - t21) + LA * lg * t21 + PD21);
    pb[4] = Real(MU * (F22 - t22) + LA * lg * t22 + PD22);
    pb[5] = Real(MU * (F23 - t23) + LA * lg * t23 + PD23);
    pb[6] = Real(MU * (F31 - t31) + LA * lg * t31 + PD31);
    pb[7] = Real(MU * (F32 - t32) + LA * lg * t32 + PD32);
    pb[8] = Real(MU * (F33 - t33) + LA * lg * t33 + PD33);
}

// ---------------------------------------------------------------------------
// step 2.4 : fluid side of pass 2 (fluid/solid coupling force)
// ---------------------------------------------------------------------------
template <class Real>
__global__ void k_pass2_fluid(SphPtrsT<Real> s)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= s.d.ntotal) return;

    const Real hp   = s.h[p];
    const Real invh = Real(1.0) / (Real(1.5) * hp);
    const Real wcoe = Real(21.0) / (Real(256.0) * Real(SPH_PI_) * hp * hp * hp);

    const Real xp0 = s.x[p], xp1 = s.x[N + p], xp2 = s.x[2 * N + p];

    // no solid anywhere in the 27-cell neighbourhood -> this pass has nothing to do
    {
        const int c = sph_cell(s, xp0, xp1, xp2);
        const int ix = c % s.d.nx, iy = (c / s.d.nx) % s.d.ny, iz = c / (s.d.nx * s.d.ny);
        int any = 0;
        for (int dz = -1; dz <= 1 && !any; ++dz)
        {
            const int jz = iz + dz; if (jz < 0 || jz >= s.d.nz) continue;
            for (int dy = -1; dy <= 1 && !any; ++dy)
            {
                const int jy = iy + dy; if (jy < 0 || jy >= s.d.ny) continue;
                for (int dx = -1; dx <= 1; ++dx)
                {
                    const int jx = ix + dx; if (jx < 0 || jx >= s.d.nx) continue;
                    if (s.cellSolid[(jz * s.d.ny + jy) * s.d.nx + jx]) { any = 1; break; }
                }
            }
        }
        if (!any) { s.SForce[p] = Real(0.0); s.SForce[N + p] = Real(0.0); s.SForce[2 * N + p] = Real(0.0); return; }
    }

    const Real pi_ = s.p[p], rhoi = s.rho[p];

    Real a0 = Real(0.0), a1 = Real(0.0), a2 = Real(0.0);

    sph_neigh2(s, p, xp0, xp1, xp2, [&](int q, Real d0, Real d1, Real d2, Real r2)
    {
        if (s.itype[q] >= Real(-10.0)) return;              // needs a solid partner

        const Real dr = sqrt(r2);
        const Real pinv = Real(1.0) / dr;
        const Real qk = dr * invh;
        const Real mq = s.mass[q], rhoq = s.rho[q];

        const Real dotN = d0 * s.vecn[q] + d1 * s.vecn[N + q] + d2 * s.vecn[2 * N + q];
        const Real dotP = (Real(0.0) - s.PIJW[p]) * s.vecn[q]
                        + (Real(0.0) - s.PIJW[N + p]) * s.vecn[N + q]
                        + (Real(0.0) - s.PIJW[2 * N + p]) * s.vecn[2 * N + q];
        const Real PR = pi_ + rhoi * sph_max(Real(0.0), dotP) * dotN * dotN;
        const Real coef = (pi_ * rhoq + PR * rhoi) / (rhoi + rhoq);
        const Real k = -Real(2.0) * (mq / (rhoi * rhoq)) * coef;

        const Real tt = Real(2.0) - qk;
        const Real wc = (qk <= Real(2.0))
                      ? wcoe * (Real(1.0) + Real(2.0) * qk) * tt * tt * tt * tt
                      : Real(0.0);
        a0 += k * (wc * (d0 * pinv));
        a1 += k * (wc * (d1 * pinv));
        a2 += k * (wc * (d2 * pinv));
    });

    s.SForce[p] = a0;
    s.SForce[N + p] = a1;
    s.SForce[2 * N + p] = a2;
}

// ---------------------------------------------------------------------------
// step 2.4 : solid side of pass 2 (PIJW from solid neighbours, SForce from fluids)
// ---------------------------------------------------------------------------
template <class Real>
__global__ void k_pass2_solid(SphPtrsT<Real> s, int base)
{
    const Real invh = sph_inv_h<Real>();

    const int p = base + blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= s.d.nall) return;

    const Real xp0 = s.x[p], xp1 = s.x[N + p], xp2 = s.x[2 * N + p];
    const Real rhoi = s.rho[p];
    const Real Xp0 = s.X0[p], Xp1 = s.X0[N + p], Xp2 = s.X0[2 * N + p];

    // Self-side data does not change inside the neighbour loop.  Without this the
    // compiler cannot hoist the loads (it cannot prove Pia/PIJW do not alias), and
    // the loop ended up issuing 64 scattered 64-bit loads per neighbour.
    typedef typename SphVec2T<Real>::type V2;
    const Real* pbp = s.Pia + (size_t)sph_sol_slot(s, p) * SPH_PIA_STRIDE;
    const V2* vp = reinterpret_cast<const V2*>(pbp);
    const Real P00 = vp[0].x, P01 = vp[0].y;
    const Real P02 = vp[1].x, P10 = vp[1].y;
    const Real P11 = vp[2].x, P12 = vp[2].y;
    const Real P20 = vp[3].x, P21 = vp[3].y;
    const Real P22 = vp[4].x;
    const Real Ap0 = s.A[p],         Ap1 = s.A[N + p],     Ap2 = s.A[2 * N + p];
    const Real Ap3 = s.A[3 * N + p], Ap4 = s.A[4 * N + p], Ap5 = s.A[5 * N + p];
    const Real Ap6 = s.A[6 * N + p], Ap7 = s.A[7 * N + p], Ap8 = s.A[8 * N + p];
    const Real vn0 = s.vecn[p], vn1 = s.vecn[N + p], vn2 = s.vecn[2 * N + p];

    Real P0 = Real(0.0), P1 = Real(0.0), P2 = Real(0.0);
    Real a0 = Real(0.0), a1 = Real(0.0), a2 = Real(0.0);

    sph_neigh2(s, p, xp0, xp1, xp2, [&](int q, Real d0, Real d1, Real d2, Real r2)
    {
        const Real mq = s.mass[q], rhoq = s.rho[q];

        // P13: only solid particles have a pack slot
        const bool inpack = sph_has_sol_slot(s, q);
        const int kq = inpack ? sph_sol_slot(s, q) : 0;
        const Real* pk = s.solidPack + (size_t)kq * 14;
        const Real qX0 = inpack ? pk[0] : s.X0[q];
        const Real qX1 = inpack ? pk[1] : s.X0[N + q];
        const Real qX2 = inpack ? pk[2] : s.X0[2 * N + q];
        const Real gX0 = Xp0 - qX0;
        const Real gX1 = Xp1 - qX1;
        const Real gX2 = Xp2 - qX2;
        const Real Dr = sqrt(gX0 * gX0 + gX1 * gX1 + gX2 * gX2);
        const Real pinvDr = Real(1.0) / Dr;
        const Real qr = Dr * invh;
        const Real wc = sph_wq<Real>(qr);
        const Real g0x = wc * (gX0 * pinvDr);
        const Real g0y = wc * (gX1 * pinvDr);
        const Real g0z = wc * (gX2 * pinvDr);

        if (s.itype[q] < Real(-10.0))
        {
            // ---------------- solid / solid : PIJW ----------------
            Real vj0, vj1, vj2;
            const Real vi0 = Ap0 * g0x + Ap1 * g0y + Ap2 * g0z;
            const Real vi1 = Ap3 * g0x + Ap4 * g0y + Ap5 * g0z;
            const Real vi2 = Ap6 * g0x + Ap7 * g0y + Ap8 * g0z;
            // A of the neighbour lives in its static pack (9 doubles at +3);
            // outside [NTOTAL, NALL) it is 0 in 1.cpp, so the SoA array is right
            if (inpack)
            {
                const Real* aq = pk + 3;
                vj0 = aq[0] * (-g0x) + aq[1] * (-g0y) + aq[2] * (-g0z);
                vj1 = aq[3] * (-g0x) + aq[4] * (-g0y) + aq[5] * (-g0z);
                vj2 = aq[6] * (-g0x) + aq[7] * (-g0y) + aq[8] * (-g0z);
            }
            else
            {
                sph_matvec(s, s.A, q, -g0x, -g0y, -g0z, vj0, vj1, vj2);
            }

            const Real Pi0 = P00 * vi0 + P01 * vi1 + P02 * vi2;
            const Real Pi1 = P10 * vi0 + P11 * vi1 + P12 * vi2;
            const Real Pi2 = P20 * vi0 + P21 * vi1 + P22 * vi2;

            Real Pj0 = Real(0.0), Pj1 = Real(0.0), Pj2 = Real(0.0);
            if (inpack)
            {
                const V2* vq = reinterpret_cast<const V2*>(s.Pia + (size_t)kq * SPH_PIA_STRIDE);
                const Real q00 = vq[0].x, q01 = vq[0].y;
                const Real q02 = vq[1].x, q10 = vq[1].y;
                const Real q11 = vq[2].x, q12 = vq[2].y;
                const Real q20 = vq[3].x, q21 = vq[3].y;
                const Real q22 = vq[4].x;
                Pj0 = q00 * vj0 + q01 * vj1 + q02 * vj2;
                Pj1 = q10 * vj0 + q11 * vj1 + q12 * vj2;
                Pj2 = q20 * vj0 + q21 * vj1 + q22 * vj2;
            }

            const Real w = mq / (rhoi * rhoq);
            P0 += w * (Pi0 - Pj0);
            P1 += w * (Pi1 - Pj1);
            P2 += w * (Pi2 - Pj2);
        }
        else if (s.itype[q] > Real(0.0))
        {
            // ---------------- fluid / solid : SForce on the solid side -------
            const Real dr = sqrt(r2);
            const Real pinv = Real(1.0) / dr;
            const Real qk = dr * invh;
            const Real pq = s.p[q];

            const Real dotN = -d0 * vn0 - d1 * vn1 - d2 * vn2;
            const Real dotP = (Real(0.0) - s.PIJW[q]) * vn0
                            + (Real(0.0) - s.PIJW[N + q]) * vn1
                            + (Real(0.0) - s.PIJW[2 * N + q]) * vn2;
            const Real PR = pq + rhoq * sph_max(Real(0.0), dotP) * dotN * dotN;
            const Real coef = (pq * rhoi + PR * rhoq) / (rhoq + rhoi);
            const Real k = -Real(2.0) * (mq / (rhoq * rhoi)) * coef;

            const Real wf = sph_wq<Real>(qk);
            a0 += k * (wf * (d0 * pinv));
            a1 += k * (wf * (d1 * pinv));
            a2 += k * (wf * (d2 * pinv));
        }
    });

    s.PIJW[p] = P0;
    s.PIJW[N + p] = P1;
    s.PIJW[2 * N + p] = P2;
    s.SForce[p] = a0;
    s.SForce[N + p] = a1;
    s.SForce[2 * N + p] = a2;
}

// ---------------------------------------------------------------------------
// A3: pass 2 from the static list.
//
// The solid/solid part factors the q-independent terms out of the sum:
//   PIJW_p = (Pia_p A_p (sum_q vol_q g0) - sum_q vol_q Pia_q A_q(-g0)) / rho_p
// with vol_q = m_q/rho_q, and vol_q g0 = (rho0_q/rho_q) G, vol_q A_q(-g0)
// = (rho0_q/rho_q) D.  So the per-pair work is 3 FMA for the first sum and a
// 3x3 matvec for the second.
//
// The fluid/solid part still needs the live cell list (fluid moves), but only
// for solid particles that have fluid in their 27 cells -- cellFluid, the same
// trick pass2_fluid uses with cellSolid.
// ---------------------------------------------------------------------------
template <class Real, bool LEAN>
__global__ void k_pass2_solid_static(SphPtrsT<Real> s)
{
    const Real invh = sph_inv_h<Real>();

    const int p = s.d.ntotal + blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= s.d.nall) return;

    const Real xp0 = s.x[p], xp1 = s.x[N + p], xp2 = s.x[2 * N + p];
    const Real rhoi = s.rho[p];
    const Real vn0 = s.vecn[p], vn1 = s.vecn[N + p], vn2 = s.vecn[2 * N + p];

    typedef typename SphVec2T<Real>::type V2;
    const Real* pbp = s.Pia + (size_t)sph_sol_slot(s, p) * SPH_PIA_STRIDE;
    const V2* vp = reinterpret_cast<const V2*>(pbp);
    const Real P00 = vp[0].x, P01 = vp[0].y;
    const Real P02 = vp[1].x, P10 = vp[1].y;
    const Real P11 = vp[2].x, P12 = vp[2].y;
    const Real P20 = vp[3].x, P21 = vp[3].y;
    const Real P22 = vp[4].x;
    const Real Ap0 = s.A[p],         Ap1 = s.A[N + p],     Ap2 = s.A[2 * N + p];
    const Real Ap3 = s.A[3 * N + p], Ap4 = s.A[4 * N + p], Ap5 = s.A[5 * N + p];
    const Real Ap6 = s.A[6 * N + p], Ap7 = s.A[7 * N + p], Ap8 = s.A[8 * N + p];

    // ---------------- solid / solid : PIJW from the static list ----------------
    Real u10 = Real(0.0), u11 = Real(0.0), u12 = Real(0.0);   // sum vol_q g0
    Real t0 = Real(0.0), t1 = Real(0.0), t2 = Real(0.0);      // sum vol_q Pia_q A_q(-g0)

    const int k = p - s.d.ntotal;
    const int n = s.sCnt[k];
    // A6: reference position of the owned particle, needed to rebuild G on the fly.
    Real Xp0 = Real(0.0), Xp1 = Real(0.0), Xp2 = Real(0.0);
    if constexpr (LEAN)
    {
        Xp0 = s.X0[p]; Xp1 = s.X0[N + p]; Xp2 = s.X0[2 * N + p];
    }
    for (int j = 0; j < n; ++j)
    {
        const size_t e = (size_t)j * s.d.nsolC + k;
        const int q = s.sQ[e];
        const Real kq3 = s.rho0[q] * s.irho[q];               // rho0_q / rho_q

        Real gx, gy, gz;
        if constexpr (LEAN)
        {
            if (!sph_has_sol_slot(s, q)) continue;
            solid_pair_G_lean(s.solidPack + (size_t)sph_sol_slot(s, q) * 14, Xp0, Xp1, Xp2, gx, gy, gz);
        }
        else
        {
            const size_t L = (size_t)s.sw;
            gx = s.sG[e]; gy = s.sG[L + e]; gz = s.sG[2 * L + e];
        }
        u10 += kq3 * gx;
        u11 += kq3 * gy;
        u12 += kq3 * gz;

        if (!sph_has_sol_slot(s, q)) continue;      // P13: no slot, no Pia
        const int kq = sph_sol_slot(s, q);
        Real f0, f1, f2;
        if constexpr (LEAN)
        {
            const Real* pk = s.solidPack + (size_t)kq * 14;
            f0 = kq3 * -(pk[3] * gx + pk[4] * gy + pk[5] * gz);
            f1 = kq3 * -(pk[6] * gx + pk[7] * gy + pk[8] * gz);
            f2 = kq3 * -(pk[9] * gx + pk[10] * gy + pk[11] * gz);
        }
        else
        {
            const size_t L = (size_t)s.sw;
            f0 = kq3 * s.sD[e]; f1 = kq3 * s.sD[L + e]; f2 = kq3 * s.sD[2 * L + e];
        }
        const V2* vq = reinterpret_cast<const V2*>(s.Pia + (size_t)kq * SPH_PIA_STRIDE);
        const Real q00 = vq[0].x, q01 = vq[0].y;
        const Real q02 = vq[1].x, q10 = vq[1].y;
        const Real q11 = vq[2].x, q12 = vq[2].y;
        const Real q20 = vq[3].x, q21 = vq[3].y;
        const Real q22 = vq[4].x;
        t0 += q00 * f0 + q01 * f1 + q02 * f2;
        t1 += q10 * f0 + q11 * f1 + q12 * f2;
        t2 += q20 * f0 + q21 * f1 + q22 * f2;
    }

    const Real sv0 = Ap0 * u10 + Ap1 * u11 + Ap2 * u12;       // A_p * (sum vol_q g0)
    const Real sv1 = Ap3 * u10 + Ap4 * u11 + Ap5 * u12;
    const Real sv2 = Ap6 * u10 + Ap7 * u11 + Ap8 * u12;
    s.PIJW[p]         = (P00 * sv0 + P01 * sv1 + P02 * sv2 - t0) / rhoi;
    s.PIJW[N + p]     = (P10 * sv0 + P11 * sv1 + P12 * sv2 - t1) / rhoi;
    s.PIJW[2 * N + p] = (P20 * sv0 + P21 * sv1 + P22 * sv2 - t2) / rhoi;

    // ---------------- fluid / solid : SForce, live cell list -------------------
    Real a0x = Real(0.0), a1x = Real(0.0), a2x = Real(0.0);
    {
        const int c = sph_cell(s, xp0, xp1, xp2);
        const int ix = c % s.d.nx, iy = (c / s.d.nx) % s.d.ny, iz = c / (s.d.nx * s.d.ny);
        int any = 0;
        for (int dz = -1; dz <= 1 && !any; ++dz)
        {
            const int jz = iz + dz; if (jz < 0 || jz >= s.d.nz) continue;
            for (int dy = -1; dy <= 1 && !any; ++dy)
            {
                const int jy = iy + dy; if (jy < 0 || jy >= s.d.ny) continue;
                for (int dx = -1; dx <= 1; ++dx)
                {
                    const int jx = ix + dx; if (jx < 0 || jx >= s.d.nx) continue;
                    if (s.cellFluid[(jz * s.d.ny + jy) * s.d.nx + jx]) { any = 1; break; }
                }
            }
        }
        if (!any) { s.SForce[p] = Real(0.0); s.SForce[N + p] = Real(0.0); s.SForce[2 * N + p] = Real(0.0); return; }
    }

    sph_neigh2(s, p, xp0, xp1, xp2, [&](int q, Real d0, Real d1, Real d2, Real r2)
    {
        if (s.itype[q] <= Real(0.0)) return;                  // needs a fluid partner

        const Real dr = sqrt(r2);
        const Real pinv = Real(1.0) / dr;
        const Real qk = dr * invh;
        const Real mq = s.mass[q], rhoq = s.rho[q];
        const Real pq = s.p[q];

        const Real dotN = -d0 * vn0 - d1 * vn1 - d2 * vn2;
        const Real dotP = (Real(0.0) - s.PIJW[q]) * vn0
                        + (Real(0.0) - s.PIJW[N + q]) * vn1
                        + (Real(0.0) - s.PIJW[2 * N + q]) * vn2;
        const Real PR = pq + rhoq * sph_max(Real(0.0), dotP) * dotN * dotN;
        const Real coef = (pq * rhoi + PR * rhoq) / (rhoq + rhoi);
        const Real kk = -Real(2.0) * (mq / (rhoq * rhoi)) * coef;

        const Real wf = sph_wq<Real>(qk);
        a0x += kk * (wf * (d0 * pinv));
        a1x += kk * (wf * (d1 * pinv));
        a2x += kk * (wf * (d2 * pinv));
    });

    s.SForce[p] = a0x;
    s.SForce[N + p] = a1x;
    s.SForce[2 * N + p] = a2x;
}

// ---------------------------------------------------------------------------
// A4: refresh the float position copy the neighbour test pre-filters with.
// Called once after load_input; k_update_pos keeps it current from then on.
// ---------------------------------------------------------------------------
template <class Real>
__global__ void k_copy_xf(SphPtrsT<Real> s)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.d.numP) return;
    s.xf[i]         = (float)s.x[i];
    s.xf[N + i]     = (float)s.x[N + i];
    s.xf[2 * N + i] = (float)s.x[2 * N + i];
}

// ---------------------------------------------------------------------------
// step 3 : time integration
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Multi-phase density step of fluid particle i (k_update_fluid<MP>).
// Gas: nothing; its density is the summation of k_gas_density.
// Liquid: the continuity equation (fp32 with the carried rounding, as in the
// single-phase path), floored at the density where the vapour fraction would
// pass alpha_max.  Then, with cavitation on (SPH_P_VAP < 0), the vapour
// fraction:
//   1. the vapour volume rides with the flow (all of the compression or
//      expansion goes into the liquid), alpha V = const:  alpha *= rho_new/rho_old
//   2. phase change toward the equilibrium fraction alpha_eq(rho_new), never past
//      it: exponential relaxation over tau (default), or the Schnerr-Sauer rate
//        Dalpha/Dt = C (rho_l/rho) alpha (1-alpha) (3/R_B) sqrt(2/3 |p_vap - p|/rho_l)
//      with R_B^3 = 3 alpha/(4 pi n0 (1-alpha)) and alpha >= alpha_nuc when
//      vaporising (the nuclei).  The bound keeps the explicit step stable at any
//      rate; at the realistic n0 = 1e13 the rate reaches alpha_eq in one step.
// k_prepare turns (rho, alpha) into p for the next step.
// ---------------------------------------------------------------------------
template <class Real>
__device__ __forceinline__ void sph_mp_update_density(SphPtrsT<Real>& s, int i)
{
    if (sph_is_gas(s, i)) return;
    const Real dt = Real(SPH_DT);
    const Real r0 = s.rho0[i];
    // An open surface (truncated support, this step's SurF, and no vapour yet)
    // borders the implicit atmosphere: it follows the single-phase free surface
    // (density floor sph_rho_min, no vapour), as its pressure does in
    // sph_mp_state.  Cavities grow inside the liquid, where the support is full.
    // SPH_MP_OPEN=0: no open surface, any liquid may cavitate.
    const Real sf = s.SurF[i];
    const bool open = (sph_mp_open != 0) && (s.alpha[i] == Real(0.0))
                      && fabs(sf) < Real(2.5);                 // 0: no neighbour at all
    const bool cav = (sph_p_vap < 0.0) && !open;
    const Real rsat = sph_mp_rho_sat<Real>(r0);
    const Real rv = Real(sph_mp_rhov);
    const Real rfl = cav ? rsat - Real(sph_mp_amax) * (rsat - rv) : Real(sph_rho_min);
    const Real rold = s.rho[i];
    Real r;
    if (sizeof(Real) < sizeof(double))
    {
        const Real y = dt * s.drhodt[i] - s.rhoc[i];
        r = rold + y;
        s.rhoc[i] = (r - rold) - y;
        if (r < rfl) { r = rfl; s.rhoc[i] = Real(0.0); }
    }
    else
    {
        r = rold + dt * s.drhodt[i];
        if (r < rfl) r = rfl;
    }
    s.rho[i] = r;
    if (!cav) return;

    Real a = s.alpha[i];
    if (a > Real(0.0)) a = a * (r / rold);
    const Real aeq = sph_mp_alpha_eq(r, rsat);
    if (sph_mp_rp == 0)
    {
        a = aeq + (a - aeq) * Real(sph_mp_relax);
    }
    else
    {
        const Real rl  = (r - a * rv) / (Real(1.0) - a);
        const Real cl  = Real(sph_mp_cl);
        const Real dpv = Real(sph_p_vap) - cl * cl * (rl - r0);     // p_vap - p (raw)
        if (dpv > Real(0.0) && a < aeq)
        {
            const Real an = sph_max(a, Real(sph_mp_anuc));
            const Real rb = cbrt(Real(sph_mp_rbk) * an / (Real(1.0) - an));
            const Real rate = Real(sph_mp_cv) * Real(3.0) * an * (Real(1.0) - an) / rb
                            * (rl / r) * sqrt(Real(2.0 / 3.0) * dpv / rl);
            a = sph_min(a + rate * dt, aeq);
        }
        else if (dpv < Real(0.0) && a > aeq)
        {
            const Real rb = cbrt(Real(sph_mp_rbk) * a / (Real(1.0) - a));
            const Real rate = Real(sph_mp_cc) * Real(3.0) * a * (Real(1.0) - a) / rb
                            * (rl / r) * sqrt(Real(-2.0 / 3.0) * dpv / rl);
            a = sph_max(a - rate * dt, aeq);
        }
    }
    if (a < Real(0.0)) a = Real(0.0);
    const Real amax = Real(sph_mp_amax);
    if (a > amax) a = amax;
    s.alpha[i] = a;
}

template <class Real, bool MP = false>
__global__ void k_update_fluid(SphPtrsT<Real> s, int reflect_guard)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.d.ntotal) return;

    const Real dt = Real(SPH_DT);
    const Real GRAV = Real(9.8);
    if constexpr (MP)
    {
        sph_mp_update_density(s, i);
    }
    else
    {
        // Density floor: sph_rho_min (960 unless SPH_RHO_MIN / SPH_P_VAP), and for a
        // class-V particle under SPH_CAV the floor SPH_CAV_RHOMIN (default
        // min(960, 1000 + p_cav/c0^2)).
        const Real rfl = (sph_cav_on != 0 && sph_cav_vapour((double)s.x[i], (double)s.x[N + i],
                                                            (double)s.x[2 * N + i]))
                             ? Real(sph_cav_rhomin) : Real(sph_rho_min);

        Real r;
        if (sizeof(Real) < sizeof(double))
        {
            // fp32: dt*drhodt is routinely below half an ulp of rho (3e-5 at rho ~ 1000),
            // a plain sum drops it; carry the rounding error to the next step instead
            const Real y = dt * s.drhodt[i] - s.rhoc[i];
            r = s.rho[i] + y;
            s.rhoc[i] = (r - s.rho[i]) - y;
            if (r < rfl) { r = rfl; s.rhoc[i] = Real(0.0); }
        }
        else
        {
            r = s.rho[i] + dt * s.drhodt[i];
            if (r < rfl) r = rfl;
        }

        // Dynamic alpha transport (homogeneous-mixture first moment):
        //   D alpha / Dt = (1-alpha) div v + (alpha_eq - alpha)/tau
        // alpha_eq = 1 when the local (unclamped) EOS pressure is below p_vap,
        // 0 otherwise.  The mixture density is rho = (1-alpha) rho_l + alpha rho_cav,
        // so a growing cavity really grows in volume instead of only lowering p.
        if (sph_cav_alpha != 0 && sph_p_vap < 0.0)
        {
            const Real C0 = Real(SPH_C0);
            const Real rho_l = (r > Real(1.0)) ? r : Real(1.0);
            const Real p_l = C0 * C0 * (rho_l - Real(1000.0));
            const Real aeq = (p_l < Real(sph_p_vap)) ? Real(1.0) : Real(0.0);
            Real a = s.alpha[i];
            const Real divv = -s.drhodt[i] / rho_l;
            a += dt * ((Real(1.0) - a) * divv
                       + (aeq - a) * Real(Real(1.0) / Real(sph_cav_tau)));
            if (a < Real(0.0)) a = Real(0.0);
            if (a > Real(1.0)) a = Real(1.0);
            s.alpha[i] = a;
            if (a > Real(0.0))
            {
                r = (Real(1.0) - a) * rho_l + a * Real(sph_rho_cav);
                if (r < Real(sph_rho_min)) r = Real(sph_rho_min);
            }
        }
        s.rho[i] = r;
    }

    Real v0 = s.vx[i]         + dt * (s.dvxdt[i]         + s.viscos[i])         + dt * s.SForce[i];
    Real v1 = s.vx[N + i]     + dt * (s.dvxdt[N + i]     + s.viscos[N + i])     + dt * s.SForce[N + i];
    Real v2 = s.vx[2 * N + i] + dt * (s.dvxdt[2 * N + i] + s.viscos[2 * N + i] - GRAV)
                                                                               + dt * s.SForce[2 * N + i];

    const Real absv = sqrt(v0 * v0 + v1 * v1 + v2 * v2 + Real(0.00001));
    if (absv > Real(SPH_MAXV))
    {
        v0 = Real(SPH_MAXV) * v0 / absv;
        v1 = Real(SPH_MAXV) * v1 / absv;
        v2 = Real(SPH_MAXV) * v2 / absv;
    }
    // 1.cpp:186 -- reflect the vertical velocity at the free surface.
    // Same place in the sequence: after the MaxV clamp, before the store.
    //
    // M8: 1.cpp flips v_z unconditionally above the plane, which also flips a
    // particle that is already moving *down* and can leave it oscillating just
    // above z = 1.  The standard reflection only mirrors outward motion, and that
    // is the default here (SPH_REFLECT=flip restores the literal form).  No
    // particle of this deck reaches z = 1, so the two agree on it.
    if (s.x[2 * N + i] > Real(1.0) && (!reflect_guard || v2 > Real(0.0))) v2 = -v2;
    s.vx[i] = v0; s.vx[N + i] = v1; s.vx[2 * N + i] = v2;
}

template <class Real>
__global__ void k_update_solid(SphPtrsT<Real> s, int base)
{
    const int i = base + blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.d.nall) return;

    const Real dt = Real(SPH_DT);
    const Real GRAV = Real(9.8);

    Real v0 = s.vx[i]         + dt * s.PIJW[i]         + dt * s.SForce[i];
    Real v1 = s.vx[N + i]     + dt * s.PIJW[N + i]     + dt * s.SForce[N + i];
    Real v2 = s.vx[2 * N + i] + dt * s.PIJW[2 * N + i] + dt * s.SForce[2 * N + i] - dt * GRAV;

    // Elastic rotor: the body frame rotates, so the momentum equation needs the
    // fictitious terms -- centrifugal -w x (w x r) and Coriolis -2 w x u_dot
    // (u_dot = the velocity relative to the frame).  Without them the impeller
    // would miss the centrifugal load entirely at these speeds.
    if (s.itype[i] == Real(sph_rotor_tag))
    {
        const Real om = Real(sph_rotor_om);
        const Real ax = Real(sph_rotor_ax), ay = Real(sph_rotor_ay), az = Real(sph_rotor_az);
        const Real rx = s.x[i] - Real(sph_rotor_cx);
        const Real ry = s.x[N + i] - Real(sph_rotor_cy);
        const Real rz = s.x[2 * N + i] - Real(sph_rotor_cz);
        // velocity relative to the rigid rotation
        const Real u0 = v0 - om * (ay * rz - az * ry);
        const Real u1 = v1 - om * (az * rx - ax * rz);
        const Real u2 = v2 - om * (ax * ry - ay * rx);
        // a_cent = -w x (w x r) = w^2 * (r - (w.r) w),   |w| axis is unit
        const Real wr = ax * rx + ay * ry + az * rz;
        const Real w2 = om * om;
        const Real acx = w2 * (rx - wr * ax);
        const Real acy = w2 * (ry - wr * ay);
        const Real acz = w2 * (rz - wr * az);
        // a_cor = -2 w x u_dot
        const Real ccx = -Real(2.0) * om * (ay * u2 - az * u1);
        const Real ccy = -Real(2.0) * om * (az * u0 - ax * u2);
        const Real ccz = -Real(2.0) * om * (ax * u1 - ay * u0);
        v0 += dt * (acx + ccx);
        v1 += dt * (acy + ccy);
        v2 += dt * (acz + ccz);
    }

    // 1.cpp:196 -- hold the solid against the tank walls.  This is the clamp the
    // new-case 1.cpp has commented out; without it the structure has no support
    // at all (there is no solid-wall interaction term, only solid-solid and
    // fluid-(solid|wall)) and free-falls under gravity.
    //
    // Only owned solids reach this kernel; a decomposed rank never writes a
    // ghost.  The bounds are global constants, so K > 1 applies the same clamp
    // as K = 1 and stays byte-identical.
    if (sph_soldbox_on)
    {
        const Real zc = s.x[2 * N + i];
        const Real yc = s.x[N + i];
        if (zc <= Real(sph_soldbox_z) || yc <= Real(sph_soldbox_y0) ||
            yc >= Real(sph_soldbox_y1))
        {
            v0 = Real(0.0); v1 = Real(0.0); v2 = Real(0.0);
        }
    }

    s.vx[i] = v0; s.vx[N + i] = v1; s.vx[2 * N + i] = v2;
}

template <class Real, bool MP = false>
__global__ void k_update_pos(SphPtrsT<Real> s)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.d.num) return;
    const Real dt = Real(SPH_DT);
    // MP: a gas particle is advected with its transport velocity v + dv (dv from
    // this step's pass 1, see k_pass1_fluid_body); its momentum velocity stays v
    Real tv0 = Real(0.0), tv1 = Real(0.0), tv2 = Real(0.0);
    if constexpr (MP)
    {
        if (sph_mp_tvf != 0 && i < s.d.ntotal && sph_is_gas(s, i))
        {
            tv0 = s.vtn[i]; tv1 = s.vtn[N + i]; tv2 = s.vtn[2 * N + i];
        }
    }
    if (sizeof(Real) < sizeof(double))
    {
        // fp32: dt*v (1e-9..1e-6 m) is at or below half an ulp of x (1.5e-8..3e-8 m);
        // a plain sum freezes slow particles.  Compensated (Kahan) sum; solid-type
        // particles integrate the displacement u and rebuild x = X0 + u, which is
        // only needed for the neighbour search and the coupling geometry.
        const bool solid = s.itype[i] < Real(-10.0);
        Real* b = solid ? s.u : s.x;
        // A rotor solid moves with the body frame: the position integration
        // carries only the velocity RELATIVE to the rigid rotation (the rigid
        // part is applied by k_rotor_v), so a pure rotation adds no strain.
        Real vx = s.vx[i], vy = s.vx[N + i], vz = s.vx[2 * N + i];
        if constexpr (MP) { vx += tv0; vy += tv1; vz += tv2; }
        if (s.itype[i] == Real(sph_rotor_tag))
        {
            const Real rx = s.x[i] - Real(sph_rotor_cx);
            const Real ry = s.x[N + i] - Real(sph_rotor_cy);
            const Real rz = s.x[2 * N + i] - Real(sph_rotor_cz);
            const Real om = Real(sph_rotor_om);
            const Real ax = Real(sph_rotor_ax), ay = Real(sph_rotor_ay), az = Real(sph_rotor_az);
            vx -= om * (ay * rz - az * ry);
            vy -= om * (az * rx - ax * rz);
            vz -= om * (ax * ry - ay * rx);
        }
        for (int c = 0; c < 3; ++c)
        {
            const int j = c * N + i;
            const Real vc = (c == 0) ? vx : ((c == 1) ? vy : vz);
            const Real y = dt * vc - s.xc[j];
            const Real tsum = b[j] + y;
            s.xc[j] = (tsum - b[j]) - y;
            b[j] = tsum;
            if (solid) s.x[j] = s.X0[j] + tsum;
            s.xf[j] = (float)s.x[j];
        }
        return;
    }
    Real vx = s.vx[i], vy = s.vx[N + i], vz = s.vx[2 * N + i];
    if constexpr (MP) { vx += tv0; vy += tv1; vz += tv2; }
    if (s.itype[i] == Real(sph_rotor_tag))
    {
        const Real rx = s.x[i] - Real(sph_rotor_cx);
        const Real ry = s.x[N + i] - Real(sph_rotor_cy);
        const Real rz = s.x[2 * N + i] - Real(sph_rotor_cz);
        const Real om = Real(sph_rotor_om);
        const Real ax = Real(sph_rotor_ax), ay = Real(sph_rotor_ay), az = Real(sph_rotor_az);
        vx -= om * (ay * rz - az * ry);
        vy -= om * (az * rx - ax * rz);
        vz -= om * (ax * ry - ay * rx);
    }
    s.x[i]         = s.x[i]         + dt * vx;
    s.x[N + i]     = s.x[N + i]     + dt * vy;
    s.x[2 * N + i] = s.x[2 * N + i] + dt * vz;
    s.xf[i]         = (float)s.x[i];
    s.xf[N + i]     = (float)s.x[N + i];
    s.xf[2 * N + i] = (float)s.x[2 * N + i];
}

// ---------------------------------------------------------------------------
// Prescribed rotor: v = omega * (axis x (x - center)) for every particle whose
// itype equals the rotor tag, and the same rotation applied to its surface
// normal (vecn is otherwise frozen at its initial orientation, which would
// kill the tangential drive of a rotating wall).  omega and theta are passed
// from the host: a prescribed rotor keeps omega constant, a free rotor
// integrates the fluid torque (see SPH_ROTOR_FREE).  Launched on the
// single-GPU path right before k_update_pos; the decomposed path is refused
// by the host when a rotor is set, because wall ghosts would keep stale
// velocities there.
// ---------------------------------------------------------------------------
template <class Real>
__global__ void k_rotor_v(SphPtrsT<Real> s, Real theta, Real omega, Real dtheta)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.d.num) return;
    if (s.itype[i] != Real(sph_rotor_tag)) return;
    const Real ax = Real(sph_rotor_ax), ay = Real(sph_rotor_ay), az = Real(sph_rotor_az);

    if (s.itype[i] < Real(-10.0))
    {
        // ---------------- elastic rotor ----------------
        // Rotate the BODY by dtheta: only the CURRENT position and the velocity
        // vector.  X0, A and solidPack are the reference configuration built at
        // init from the body frame and MUST NOT be rotated -- the fp32 path
        // builds the deformation gradient from the displacement differences
        // u_q-u_p against that fixed reference, so rotating X0 corrupts the
        // gradient operator and turns a pure rotation into a huge spurious
        // strain (measured: several kPa of stress after two steps).
        // u is re-derived as x - X0 so the fp32 position integration keeps the
        // rotation.
        const Real c = cos(dtheta), sn = sin(dtheta), k1 = Real(1.0) - c;
        const Real cx = Real(sph_rotor_cx), cy = Real(sph_rotor_cy), cz = Real(sph_rotor_cz);
        const Real q0 = s.x[i] - cx, q1 = s.x[N + i] - cy, q2 = s.x[2 * N + i] - cz;
        const Real dd = ax * q0 + ay * q1 + az * q2;
        s.x[i]         = q0 * c + (ay * q2 - az * q1) * sn + ax * dd * k1 + cx;
        s.x[N + i]     = q1 * c + (az * q0 - ax * q2) * sn + ay * dd * k1 + cy;
        s.x[2 * N + i] = q2 * c + (ax * q1 - ay * q0) * sn + az * dd * k1 + cz;
        s.xf[i]         = (float)s.x[i];
        s.xf[N + i]     = (float)s.x[N + i];
        s.xf[2 * N + i] = (float)s.x[2 * N + i];
        s.u[i]         = s.x[i]         - s.X0[i];
        s.u[N + i]     = s.x[N + i]     - s.X0[N + i];
        s.u[2 * N + i] = s.x[2 * N + i] - s.X0[2 * N + i];

        const Real v0 = s.vx[i], v1 = s.vx[N + i], v2 = s.vx[2 * N + i];
        // v = omega x r + (elastic deviation), deviation rotated with the body
        const Real om = omega;
        const Real e0 = v0 - om * (ay * q2 - az * q1);
        const Real e1 = v1 - om * (az * q0 - ax * q2);
        const Real e2 = v2 - om * (ax * q1 - ay * q0);
        const Real ed = ax * e0 + ay * e1 + az * e2;
        const Real re0 = e0 * c + (ay * e2 - az * e1) * sn + ax * ed * k1;
        const Real re1 = e1 * c + (az * e0 - ax * e2) * sn + ay * ed * k1;
        const Real re2 = e2 * c + (ax * e1 - ay * e0) * sn + az * ed * k1;
        const Real nrx = s.x[i] - cx, nry = s.x[N + i] - cy, nrz = s.x[2 * N + i] - cz;
        s.vx[i]         = om * (ay * nrz - az * nry) + re0;
        s.vx[N + i]     = om * (az * nrx - ax * nrz) + re1;
        s.vx[2 * N + i] = om * (ax * nry - ay * nrx) + re2;
        return;
    }

    // ---------------- rigid wall rotor ----------------
    // Rotate the body here, exactly, and leave only the rigid velocity in vx:
    // k_update_pos subtracts omega x r for every rotor particle, so the rigid
    // part must be applied exactly once, in this kernel.  (Rotating in the
    // position update instead -- x += dt * omega x r -- is the older path, and
    // it lets the radius creep by |omega x r|^2 dt^2 / 2 per step; with the
    // subtraction in place it would not move at all.)
    const Real cx = Real(sph_rotor_cx), cy = Real(sph_rotor_cy), cz = Real(sph_rotor_cz);
    const Real c = cos(dtheta), sn = sin(dtheta), k1 = Real(1.0) - c;
    const Real p0 = s.x[i] - cx, p1 = s.x[N + i] - cy, p2 = s.x[2 * N + i] - cz;
    const Real pd = ax * p0 + ay * p1 + az * p2;
    const Real rx = p0 * c + (ay * p2 - az * p1) * sn + ax * pd * k1;
    const Real ry = p1 * c + (az * p0 - ax * p2) * sn + ay * pd * k1;
    const Real rz = p2 * c + (ax * p1 - ay * p0) * sn + az * pd * k1;
    s.x[i]         = rx + cx;
    s.x[N + i]     = ry + cy;
    s.x[2 * N + i] = rz + cz;
    s.xf[i]         = (float)s.x[i];
    s.xf[N + i]     = (float)s.x[N + i];
    s.xf[2 * N + i] = (float)s.x[2 * N + i];

    const Real om = omega;
    s.vx[i]         = om * (ay * rz - az * ry);
    s.vx[N + i]     = om * (az * rx - ax * rz);
    s.vx[2 * N + i] = om * (ax * ry - ay * rx);

    if (sph_rotor_vecn0 != nullptr)
    {
        const Real* n0 = (const Real*)sph_rotor_vecn0;
        const Real n0x = n0[i], n0y = n0[N + i], n0z = n0[2 * N + i];
        const Real ct = cos(theta), st = sin(theta);
        const Real d = ax * n0x + ay * n0y + az * n0z;
        const Real k = Real(1.0) - ct;
        s.vecn[i]         = n0x * ct + (ay * n0z - az * n0y) * st + ax * d * k;
        s.vecn[N + i]     = n0y * ct + (az * n0x - ax * n0z) * st + ay * d * k;
        s.vecn[2 * N + i] = n0z * ct + (ax * n0y - ay * n0x) * st + az * d * k;
    }
}

// Reduce the per-particle torque scratch to one double (total moment about the
// rotor axis).  The scratch is zeroed by the host before pass1 each step and
// accumulates every fluid -> rotor pair through atomicAdd.
template <class Real>
__global__ void k_torq_reduce(const Real* __restrict__ torq, int num, double* __restrict__ out)
{
    __shared__ double sh[256];
    const int t = threadIdx.x;
    const int p = blockIdx.x * 256 + t;
    sh[t] = (p < num) ? (double)torq[p] : 0.0;
    __syncthreads();
    for (int s2 = 128; s2 > 0; s2 >>= 1)
    {
        if (t < s2) sh[t] += sh[t + s2];
        __syncthreads();
    }
    if (t == 0) atomicAdd(out, sh[0]);
}

// Resume support: a checkpoint stores vecn at the current rotation angle, but
// k_rotor_v needs the t = 0 reference normals.  Rotate the restored normals
// back by theta into the vecn0 buffer (the first step's pass1 still uses the
// checkpoint's own vecn, which matches the restored positions).
template <class Real>
__global__ void k_rotor_unrotate(SphPtrsT<Real> s, Real theta)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.d.num) return;
    if (s.itype[i] != Real(sph_rotor_tag)) return;
    if (sph_rotor_vecn0 == nullptr) return;
    Real* n0 = (Real*)sph_rotor_vecn0;
    const Real v0 = s.vecn[i], v1 = s.vecn[N + i], v2 = s.vecn[2 * N + i];
    const Real c = cos(theta), sn = -sin(theta);          // rotate by -theta
    const Real ax = Real(sph_rotor_ax), ay = Real(sph_rotor_ay), az = Real(sph_rotor_az);
    const Real d = ax * v0 + ay * v1 + az * v2;
    const Real k = Real(1.0) - c;
    n0[i]         = v0 * c + (ay * v2 - az * v1) * sn + ax * d * k;
    n0[N + i]     = v1 * c + (az * v0 - ax * v2) * sn + ay * d * k;
    n0[2 * N + i] = v2 * c + (ax * v1 - ay * v0) * sn + az * d * k;
}

// ---------------------------------------------------------------------------
// initialisation: NorVector (surface normals) and GraCorrec (correction matrix)
// ---------------------------------------------------------------------------
template <class Real>
__global__ void k_nor_sumvecn(SphPtrsT<Real> s, Real* __restrict__ sumvecn)
{
    const Real invh = sph_inv_h<Real>();

    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= s.d.num) return;
    if (s.itype[p] >= Real(0.0)) return;

    const Real xp0 = s.x[p], xp1 = s.x[N + p], xp2 = s.x[2 * N + p];
    Real a0 = Real(0.0), a1 = Real(0.0), a2 = Real(0.0);

    sph_neigh2(s, p, xp0, xp1, xp2, [&](int q, Real d0, Real d1, Real d2, Real r2)
    {
        if (s.itype[q] >= Real(0.0)) return;
        const Real dr = sqrt(r2 + Real(0.000000000001));    // 1e-12, as in NorVector
        const Real pinv = Real(1.0) / dr;
        const Real qk = dr * invh;
        const Real w = s.mass[q] / s.rho[q];
        const Real wc = sph_wq<Real>(qk);
        a0 -= w * (wc * (d0 * pinv));
        a1 -= w * (wc * (d1 * pinv));
        a2 -= w * (wc * (d2 * pinv));
    });

    sumvecn[p] = a0; sumvecn[N + p] = a1; sumvecn[2 * N + p] = a2;
}

template <class Real>
__global__ void k_nor_normalize(SphPtrsT<Real> s, const Real* __restrict__ sumvecn)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.d.num) return;
    if (i < s.d.ntotal)
    {
        s.vecn[i] = Real(0.0); s.vecn[N + i] = Real(0.0); s.vecn[2 * N + i] = Real(0.0);
    }
    else
    {
        const Real a0 = sumvecn[i], a1 = sumvecn[N + i], a2 = sumvecn[2 * N + i];
        const Real d = sqrt(a0 * a0 + a1 * a1 + a2 * a2 + Real(0.0000001));
        s.vecn[i] = a0 / d; s.vecn[N + i] = a1 / d; s.vecn[2 * N + i] = a2 / d;
    }
}

template <class Real>
__global__ void k_gra_correc(SphPtrsT<Real> s, Real* __restrict__ a, int base)
{
    const Real invh = sph_inv_h<Real>();

    const int p = base + blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= s.d.nall) return;

    const Real Xp0 = s.X0[p], Xp1 = s.X0[N + p], Xp2 = s.X0[2 * N + p];
    Real a11 = Real(0.0), a12 = Real(0.0), a13 = Real(0.0);
    Real a21 = Real(0.0), a22 = Real(0.0), a23 = Real(0.0);
    Real a31 = Real(0.0), a32 = Real(0.0), a33 = Real(0.0);

    sph_neigh(s, p, s.x[p], s.x[N + p], s.x[2 * N + p],
              [&](int q, Real, Real, Real, Real)
    {
        if (s.itype[q] >= Real(-10.0)) return;
        const Real gX0 = Xp0 - s.X0[q];
        const Real gX1 = Xp1 - s.X0[N + q];
        const Real gX2 = Xp2 - s.X0[2 * N + q];
        const Real Dr = sqrt(gX0 * gX0 + gX1 * gX1 + gX2 * gX2);
        const Real pinvDr = Real(1.0) / Dr;
        const Real qr = Dr * invh;
        const Real w = s.mass[q] / s.rho0[q];
        // (X0_r[j]-X0_r[i]) = -gX_r  and dwdx(X0_c[i]-X0_c[j], Dr) = dwdx(gX_c, Dr)
        const Real q0 = -gX0, q1 = -gX1, q2 = -gX2;
        const Real wc = sph_wq<Real>(qr);
        const Real d0 = wc * (gX0 * pinvDr);
        const Real d1 = wc * (gX1 * pinvDr);
        const Real d2 = wc * (gX2 * pinvDr);
        a11 += w * q0 * d0; a12 += w * q0 * d1; a13 += w * q0 * d2;
        a21 += w * q1 * d0; a22 += w * q1 * d1; a23 += w * q1 * d2;
        a31 += w * q2 * d0; a32 += w * q2 * d1; a33 += w * q2 * d2;
    });

    a[p] = a11; a[N + p] = a12; a[2 * N + p] = a13;
    a[3 * N + p] = a21; a[4 * N + p] = a22; a[5 * N + p] = a23;
    a[6 * N + p] = a31; a[7 * N + p] = a32; a[8 * N + p] = a33;
}

template <class Real>
__global__ void k_gra_invert(SphPtrsT<Real> s, const Real* __restrict__ a, int base)
{
    const int i = base + blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.d.nall) return;

    const Real a11 = a[i], a12 = a[N + i], a13 = a[2 * N + i];
    const Real a21 = a[3 * N + i], a22 = a[4 * N + i], a23 = a[5 * N + i];
    const Real a31 = a[6 * N + i], a32 = a[7 * N + i], a33 = a[8 * N + i];

    const Real Da = a11 * a22 * a33 + a31 * a12 * a23 + a21 * a32 * a13
                  - a31 * a22 * a13 - a11 * a32 * a23 - a12 * a21 * a33 + Real(0.0);

    Real A11 =  (a22 * a33 - a32 * a23) / Da;
    Real A12 = -(a12 * a33 - a32 * a13) / Da;
    Real A13 =  (a12 * a23 - a22 * a13) / Da;
    Real A21 = -(a21 * a33 - a31 * a23) / Da;
    Real A22 =  (a11 * a33 - a13 * a31) / Da;
    Real A23 = -(a11 * a23 - a21 * a13) / Da;
    Real A31 =  (a21 * a32 - a31 * a22) / Da;
    Real A32 = -(a11 * a32 - a31 * a12) / Da;
    Real A33 =  (a11 * a22 - a21 * a12) / Da;

    if (fabs(Da) < Real(0.000001))
    {
        A11 = Real(1.0); A12 = Real(0.0); A13 = Real(0.0);
        A21 = Real(0.0); A22 = Real(1.0); A23 = Real(0.0);
        A31 = Real(0.0); A32 = Real(0.0); A33 = Real(1.0);
        // C8: the fp32 displacement form (F - I) assumes a * = I, i.e. no
        // fallback anywhere; counted so the host can refuse/warn.
        atomicAdd(&sph_gra_fallbacks, 1);
    }

    s.A[i] = A11; s.A[N + i] = A12; s.A[2 * N + i] = A13;
    s.A[3 * N + i] = A21; s.A[4 * N + i] = A22; s.A[5 * N + i] = A23;
    s.A[6 * N + i] = A31; s.A[7 * N + i] = A32; s.A[8 * N + i] = A33;
}

// ---------------------------------------------------------------------------
// D1: domain-decomposition exchange (both precisions; the record arena is
// double even for Real = float -- a float is exact in a double, so V2's
// byte-identity holds for both)
//
// A rank owns a block and keeps copies of its neighbours' boundary particles
// ("ghosts").  Each step it pushes the fields that change to the ranks that
// hold copies of the particles it owns, and pulls the fields of the copies it
// holds.  Records are plain double arrays in pinned host memory:
//
//   E1 (after k_prepare)  fluid 8 doubles    x0..2, vx0..2, rho, SurFD
//   E1 (after k_prepare)  solid 7 doubles    x0..2, vx0..2, rho
//   E2 (after k_constitution) solid 13       rho, Pia[0..11]
//   one-off init          solid/wall 12      A[0..8], vecn0..2
//
// What is *not* sent, on purpose (P9):
//   p, irho   pure functions of rho -- the receiving side evaluates exactly the
//             expressions k_prepare uses (k_xch_fixup), so the bits match;
//   Pia (E1)  only pass2_solid reads a ghost solid's Pia, and E2 has already
//             overwritten it by then;
//   PIJW      never written for a fluid, never read for a ghost solid: E3 would
//             ship three zeros per ghost fluid every step (P8).
// SurFD is the accumulated surface field produced by pass1_fluid -- history,
// not a function of the deck -- so it is sent for fluids.  A ghost *solid*'s
// SurFD is always 0 (no kernel writes it), so the solid record leaves it out
// and the slot keeps the 0 the allocation was cleared to.
// ---------------------------------------------------------------------------
template <class Real>
__device__ __forceinline__ void sph_xch_read_f(const SphPtrsT<Real>& s, int q, double* o)
{
    o[0] = (double)s.x[q];   o[1] = (double)s.x[N + q];   o[2] = (double)s.x[2 * N + q];
    o[3] = (double)s.vx[q];  o[4] = (double)s.vx[N + q];  o[5] = (double)s.vx[2 * N + q];
    o[6] = (double)s.rho[q]; o[7] = (double)s.SurFD[q];
}

template <class Real>
__device__ __forceinline__ void sph_xch_write_f(SphPtrsT<Real>& s, int g, const double* o)
{
    s.x[g]   = (Real)o[0]; s.x[N + g]   = (Real)o[1]; s.x[2 * N + g]   = (Real)o[2];
    s.vx[g]  = (Real)o[3]; s.vx[N + g]  = (Real)o[4]; s.vx[2 * N + g]  = (Real)o[5];
    s.rho[g] = (Real)o[6]; s.SurFD[g]   = (Real)o[7];
}

template <class Real>
__device__ __forceinline__ void sph_xch_read_s(const SphPtrsT<Real>& s, int q, double* o)
{
    o[0] = (double)s.x[q];  o[1] = (double)s.x[N + q];  o[2] = (double)s.x[2 * N + q];
    o[3] = (double)s.vx[q]; o[4] = (double)s.vx[N + q]; o[5] = (double)s.vx[2 * N + q];
    o[6] = (double)s.rho[q];
    o[7] = (double)s.u[q];  o[8] = (double)s.u[N + q];  o[9] = (double)s.u[2 * N + q];
}

template <class Real>
__device__ __forceinline__ void sph_xch_write_s(SphPtrsT<Real>& s, int g, const double* o)
{
    s.x[g]  = (Real)o[0]; s.x[N + g]  = (Real)o[1]; s.x[2 * N + g]  = (Real)o[2];
    s.vx[g] = (Real)o[3]; s.vx[N + g] = (Real)o[4]; s.vx[2 * N + g] = (Real)o[5];
    s.rho[g] = (Real)o[6];
    s.u[g]  = (Real)o[7]; s.u[N + g]  = (Real)o[8]; s.u[2 * N + g]  = (Real)o[9];
}

// irho of the ghost block, and p of the ghost *fluid* block: exactly the
// expressions k_prepare applies on the owner, applied to the rho that just
// arrived exactly through E1 (a float is exact in a double, and the cast back is
// exact).  Ghosts run no physics kernel of their own, so this is the whole of
// their "prepare".
template <class Real>
__global__ void k_xch_fixup(SphPtrsT<Real> s, int base, int nfluid_ghost)
{
    const int i = base + blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.d.numP) return;
    const Real rho = s.rho[i];
    s.irho[i] = Real(1.0) / rho;
    if (i - base < nfluid_ghost)
    {
        const Real C0 = Real(SPH_C0);
        s.p[i] = sph_pressure_eos<Real>(rho, C0);
        if (sph_cav_on != 0 && rho < Real(1000.0))
            s.p[i] = sph_p_expanded(s, i, C0 * C0 * (rho - Real(1000.0)));
    }
}

template <class Real, int MODE>
__global__ void k_xch_gather(const SphPtrsT<Real> s, const int* __restrict__ idx,
                             const int* __restrict__ off, int n, double* __restrict__ arena)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int q = idx[i];
    double* o = arena + off[i];
    if (MODE == 0)                                  // E1 fluid, 8
    {
        sph_xch_read_f<Real>(s, q, o);
    }
    else if (MODE == 1)                             // E1 solid, 7
    {
        sph_xch_read_s<Real>(s, q, o);
    }
    else                                            // one-off init, 12
    {
        for (int c = 0; c < 9; ++c) o[c] = (double)s.A[(size_t)c * N + q];
        o[9] = (double)s.vecn[q]; o[10] = (double)s.vecn[N + q]; o[11] = (double)s.vecn[2 * N + q];
    }
}

template <class Real, int MODE>
__global__ void k_xch_scatter(SphPtrsT<Real> s, const int* __restrict__ idx,
                              const int* __restrict__ off, int n, const double* __restrict__ base)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int g = idx[i];
    const double* o = base + off[i];
    if (MODE == 0)                                  // E1 fluid, 8
    {
        sph_xch_write_f<Real>(s, g, o);
    }
    else if (MODE == 1)                             // E1 solid, 7
    {
        sph_xch_write_s<Real>(s, g, o);
    }
    else                                            // one-off init, 12
    {
        for (int c = 0; c < 9; ++c) s.A[(size_t)c * N + g] = (Real)o[c];
        s.vecn[g] = (Real)o[9]; s.vecn[N + g] = (Real)o[10]; s.vecn[2 * N + g] = (Real)o[11];
        // Static fields a ghost has to carry on its own: k_prepare only ever
        // runs over the owned block.  A wall's rho and SurFD never change and
        // a solid's are refreshed by E1 every step, so this is the same value
        // the owner would have produced at step 0.
        const Real C0 = Real(SPH_C0);
        Real pv = C0 * C0 * (s.rho[g] - Real(1000.0));
        if (s.rho[g] < Real(1000.0)) pv = Real(0.0);
        s.p[g] = pv;
        s.irho[g] = Real(1.0) / s.rho[g];
        s.SurFD[g] = Real(0.0);
    }
}

// ---------------------------------------------------------------------------
// C9: how far the owned particles have moved since the ghost set was chosen.
// The ghost test is a per-axis box test, so the Chebyshev distance is the right
// metric: a particle that moved at most s/2 on every axis can only bring a
// pair s closer.  Reduced within the block, then one atomicMax per block; the
// value is a non-negative double, so its IEEE bit pattern orders like the value
// and an unsigned 64-bit atomicMax works.
// ---------------------------------------------------------------------------
template <class Real>
__global__ void k_disp_max(const SphPtrsT<Real> s, const double* __restrict__ xb,
                           unsigned long long* __restrict__ out)
{
    __shared__ double smax[256];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    double d = 0.0;
    if (i < s.d.num)
    {
        const int n = s.d.num;
        d = fabs((double)s.x[i] - xb[i]);
        const double dy = fabs((double)s.x[N + i] - xb[n + i]);
        const double dz = fabs((double)s.x[2 * N + i] - xb[2 * n + i]);
        if (dy > d) d = dy;
        if (dz > d) d = dz;
    }
    smax[threadIdx.x] = d;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1)
    {
        if (threadIdx.x < st)
        {
            const double o = smax[threadIdx.x + st];
            if (o > smax[threadIdx.x]) smax[threadIdx.x] = o;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0 && smax[0] > 0.0)
        atomicMax(out, (unsigned long long)__double_as_longlong(smax[0]));
}

// P17: copy the reduced maximum down to a double slot at the tail of the E1 send
// block, so the value rides along with the records instead of costing its own
// readback.  The bit pattern is the value (both are positive doubles).
__global__ void k_disp_store(const unsigned long long* __restrict__ in,
                             double* __restrict__ out)
{
    *out = __longlong_as_double((long long)*in);
}

// ---------------------------------------------------------------------------
// launch wrappers
// ---------------------------------------------------------------------------
static const int BLK = 256;

// at least one block: a <<<0, BLK>>> launch is an "invalid configuration"
// error, and a rank of the domain decomposition can own no solid at all (the
// solid-only kernels then have nothing to do; every one of them starts with an
// index bound check, so the dummy block is harmless).
static inline int nblocks(int n) { return n > 0 ? (n + BLK - 1) / BLK : 1; }

// A3 switch, see sph.h: 0 = pre-A3 path (cell list walk every step)
int sph_use_static_solid = 1;
// A5 switch: 1 = factored pass1_fluid loop, 0 = literal transcription
int sph_fast_fluid_loop = 1;
// P1 switch: 0 = fused fp64 pass1_fluid (A/B comparison)
int sph_use_fluid_list = 1;
// A6 switch: 1 = store only sQ (4 B/pair) and recompute the weights per step
int sph_a3_lean = 1;
// M8: 1 = reflect only outward motion at z > 1.0 (default), 0 = flip v_z
// unconditionally, which is what 1.cpp does (SPH_REFLECT=flip)
int sph_reflect_guard = 1;
// C12: installed by the decomposed driver so that every rank picks the same A6
// layout (see sph.h)
double (*sph_a3_fat_hook)(double fat_mb) = nullptr;
// S1: -1 = auto (on in fp32, off in fp64), 0 / 1 forces it (SPH_SORTEDTHREADS).
int sph_sorted_threads = -1;
// Solid wall clamp, see sph_set_soldbox() and k_update_solid.
int sph_use_soldbox = 1;

// Copy the host-side clamp into the device symbols of the *current* device.
// D1 calls sph_apply_soldbox() again in every rank thread after cudaSetDevice(),
// because each device has its own copy of the __device__ variables.
static int    sph_soldbox_on_host = 1;
static double sph_soldbox_z_host = 0.01;
static double sph_soldbox_y0_host = 0.00;
static double sph_soldbox_y1_host = 3.31;

void sph_apply_soldbox()
{
    cudaMemcpyToSymbol(sph_soldbox_z,  &sph_soldbox_z_host,  sizeof(double));
    cudaMemcpyToSymbol(sph_soldbox_y0, &sph_soldbox_y0_host, sizeof(double));
    cudaMemcpyToSymbol(sph_soldbox_y1, &sph_soldbox_y1_host, sizeof(double));
    cudaMemcpyToSymbol(sph_soldbox_on, &sph_soldbox_on_host, sizeof(int));
}

// SPH_CAV, see sph.h.  Host copy, re-applied per device like the solid clamp.
int sph_cav_mode = 0;
static double sph_cav_p_host = -99000.0;
static double sph_cav_rhomin_host = 957.03125;
static double sph_cav_dp_host = 1000.0;

void sph_apply_cav()
{
    cudaMemcpyToSymbol(sph_cav_on,     &sph_cav_mode,        sizeof(int));
    cudaMemcpyToSymbol(sph_cav_p,      &sph_cav_p_host,      sizeof(double));
    cudaMemcpyToSymbol(sph_cav_rhomin, &sph_cav_rhomin_host, sizeof(double));
    cudaMemcpyToSymbol(sph_cav_dp,     &sph_cav_dp_host,     sizeof(double));
}

void sph_set_cav(int mode, double p_cav, double rho_min, double dp)
{
    sph_cav_mode = (mode == 1 || mode == 2) ? mode : 0;
    sph_cav_p_host = p_cav;
    sph_cav_rhomin_host = rho_min;
    sph_cav_dp_host = dp;
    sph_apply_cav();
}

void sph_cav_bind(const SphVox& v, unsigned char* d_near)
{
    cudaMemcpyToSymbol(sph_vox, &v, sizeof(SphVox));
    cudaMemcpyToSymbol(sph_cav_near, &d_near, sizeof(unsigned char*));
}

// ---------------------------------------------------------------------------
// SPH_CAV voxel classification.  occ: a wall particle in the voxel or in one
// of its 26 neighbours, or SPH_CAV_OCC fluid particles in the 3x3x3 block.
// lab: empty voxels connected to the box boundary (the outside of the walls,
// the space above an open pool, an open riser), to an SPH_CAV_AIR point or to
// an SPH_CAV_AIRBOX = air.  near: see k_cav_near.
// near: an air voxel within the kernel reach (a ball of R voxels, k_cav_near).
// ---------------------------------------------------------------------------
__device__ __forceinline__ size_t sph_vox_id(const SphVox& v, int ix, int iy, int iz)
{
    return ((size_t)iz * v.ny + iy) * v.nx + ix;
}

template <class Real>
__global__ void k_cav_occupy(SphPtrsT<Real> s, SphVox v, unsigned char* __restrict__ occ,
                             unsigned int* __restrict__ cnt)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.d.num) return;
    // the voxel origin is offset by half an edge, so a particle on the deck
    // lattice sits at a voxel centre and floor() cannot round it into the
    // neighbour
    const int ix = (int)floor(((double)s.x[i] - v.ox) * v.inv);
    const int iy = (int)floor(((double)s.x[N + i] - v.oy) * v.inv);
    const int iz = (int)floor(((double)s.x[2 * N + i] - v.oz) * v.inv);
    if (i < s.d.ntotal)
    {
        // fluid: counted, k_cav_fluid_occ decides (a lone spray particle must
        // not close off the air around it)
        if (ix >= 0 && iy >= 0 && iz >= 0 && ix < v.nx && iy < v.ny && iz < v.nz)
            atomicAdd(cnt + sph_vox_id(v, ix, iy, iz), 1u);
        return;
    }
    // walls: the 3x3x3 block, which closes the gaps between lattice points
    for (int dz = -1; dz <= 1; ++dz)
    {
        const int jz = iz + dz; if (jz < 0 || jz >= v.nz) continue;
        for (int dy = -1; dy <= 1; ++dy)
        {
            const int jy = iy + dy; if (jy < 0 || jy >= v.ny) continue;
            for (int dx = -1; dx <= 1; ++dx)
            {
                const int jx = ix + dx; if (jx < 0 || jx >= v.nx) continue;
                occ[sph_vox_id(v, jx, jy, jz)] = 1;
            }
        }
    }
}

// liquid: thr fluid particles or more in the 3x3x3 block (27 in the bulk at
// the deck spacing, 18 in a surface layer, 9 just outside it)
__global__ void k_cav_fluid_occ(SphVox v, const unsigned int* __restrict__ cnt,
                                unsigned char* __restrict__ occ, int thr)
{
    const size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (size_t)v.nx * v.ny * v.nz) return;
    if (occ[id]) return;
    const int ix = (int)(id % v.nx), iy = (int)((id / v.nx) % v.ny), iz = (int)(id / ((size_t)v.nx * v.ny));
    unsigned int n = 0;
    for (int dz = -1; dz <= 1; ++dz)
    {
        const int jz = iz + dz; if (jz < 0 || jz >= v.nz) continue;
        for (int dy = -1; dy <= 1; ++dy)
        {
            const int jy = iy + dy; if (jy < 0 || jy >= v.ny) continue;
            for (int dx = -1; dx <= 1; ++dx)
            {
                const int jx = ix + dx; if (jx < 0 || jx >= v.nx) continue;
                n += cnt[sph_vox_id(v, jx, jy, jz)];
            }
        }
    }
    if (n >= (unsigned int)thr) occ[id] = 1;
}

// is the centre of voxel (ix, iy, iz) inside an SPH_CAV_AIRBOX?
__device__ __forceinline__ bool sph_in_airbox(const SphVox& v, const SphAirBoxes& bx,
                                              int ix, int iy, int iz)
{
    const double cx = v.ox + (ix + 0.5) / v.inv, cy = v.oy + (iy + 0.5) / v.inv,
                 cz = v.oz + (iz + 0.5) / v.inv;
    for (int b = 0; b < bx.n; ++b)
        if (cx >= bx.b[b][0] && cx <= bx.b[b][1] && cy >= bx.b[b][2] && cy <= bx.b[b][3]
            && cz >= bx.b[b][4] && cz <= bx.b[b][5])
            return true;
    return false;
}

__global__ void k_cav_seed(SphVox v, const unsigned char* __restrict__ occ,
                           unsigned char* __restrict__ lab, SphAirBoxes bx)
{
    const size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (size_t)v.nx * v.ny * v.nz) return;
    const int ix = (int)(id % v.nx), iy = (int)((id / v.nx) % v.ny), iz = (int)(id / ((size_t)v.nx * v.ny));
    bool air = ix == 0 || iy == 0 || iz == 0 || ix == v.nx - 1 || iy == v.ny - 1 || iz == v.nz - 1;
    if (!air && bx.n > 0) air = sph_in_airbox(v, bx, ix, iy, iz);
    lab[id] = (air && !occ[id]) ? 1 : 0;
}

// one relaxation sweep, in place (monotone 0 -> 1, so the races are benign)
__global__ void k_cav_flood(SphVox v, const unsigned char* __restrict__ occ,
                            unsigned char* lab, int* changed)
{
    const size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (size_t)v.nx * v.ny * v.nz) return;
    if (occ[id] || lab[id]) return;
    const int ix = (int)(id % v.nx), iy = (int)((id / v.nx) % v.ny), iz = (int)(id / ((size_t)v.nx * v.ny));
    const size_t sy = v.nx, sz = (size_t)v.nx * v.ny;
    if ((ix > 0 && lab[id - 1]) || (ix < v.nx - 1 && lab[id + 1]) ||
        (iy > 0 && lab[id - sy]) || (iy < v.ny - 1 && lab[id + sy]) ||
        (iz > 0 && lab[id - sz]) || (iz < v.nz - 1 && lab[id + sz]))
    {
        lab[id] = 1;
        *changed = 1;
    }
}

// near: is there an air voxel within a ball of R voxels (Euclidean, centre to
// centre)?  Only occupied voxels hold particles, so only they are tested; an
// empty voxel is near when it is air itself.  A ball, not a cube: a cube of
// half-width R reaches R*sqrt(3) along a diagonal and would see the outside air
// through a 3-layer wall (pump casing, pipes), turning the liquid inside it
// into class A.
// Inside an SPH_CAV_AIRBOX every voxel is near: the liquid of a tank is class A
// (it cannot carry tension: the class-A/class-V boundary must not run through
// a pool, where tension pulses from the pump would meet the p >= 0 clamp and
// the two completion rules would no longer balance).
__global__ void k_cav_near(SphVox v, const unsigned char* __restrict__ occ,
                           const unsigned char* __restrict__ lab,
                           unsigned char* __restrict__ near, int R, SphAirBoxes bx)
{
    const size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (size_t)v.nx * v.ny * v.nz) return;
    if (!occ[id]) { near[id] = lab[id]; return; }
    const int ix = (int)(id % v.nx), iy = (int)((id / v.nx) % v.ny), iz = (int)(id / ((size_t)v.nx * v.ny));
    if (bx.n > 0 && sph_in_airbox(v, bx, ix, iy, iz)) { near[id] = 1; return; }
    const int R2 = R * R;
    for (int dz = -R; dz <= R; ++dz)
    {
        const int jz = iz + dz; if (jz < 0 || jz >= v.nz) continue;
        for (int dy = -R; dy <= R; ++dy)
        {
            const int jy = iy + dy; if (jy < 0 || jy >= v.ny) continue;
            const int r2 = dz * dz + dy * dy;
            if (r2 > R2) continue;
            int w = 0;
            while ((w + 1) * (w + 1) + r2 <= R2) ++w;
            const int x0 = ix - w < 0 ? 0 : ix - w, x1 = ix + w >= v.nx ? v.nx - 1 : ix + w;
            const unsigned char* row = lab + ((size_t)jz * v.ny + jy) * v.nx;
            for (int jx = x0; jx <= x1; ++jx)
                if (row[jx]) { near[id] = 1; return; }
        }
    }
    near[id] = 0;
}

static unsigned vblocks(const SphVox& v) { return (unsigned)(((size_t)v.nx * v.ny * v.nz + BLK - 1) / BLK); }

template <class Real>
void launch_cav_occupy(SphPtrsT<Real> s, const SphVox& v, unsigned char* occ, unsigned int* cnt,
                       int thr, cudaStream_t st)
{
    k_cav_occupy<Real><<<nblocks(s.d.num), BLK, 0, st>>>(s, v, occ, cnt);
    k_cav_fluid_occ<<<vblocks(v), BLK, 0, st>>>(v, cnt, occ, thr);
}

void launch_cav_seed(const SphVox& v, const unsigned char* occ, unsigned char* lab,
                     const SphAirBoxes& bx, cudaStream_t st)
{
    k_cav_seed<<<vblocks(v), BLK, 0, st>>>(v, occ, lab, bx);
}

void launch_cav_flood(const SphVox& v, const unsigned char* occ, unsigned char* lab, int* changed, cudaStream_t st)
{
    k_cav_flood<<<vblocks(v), BLK, 0, st>>>(v, occ, lab, changed);
}

void launch_cav_near(const SphVox& v, const unsigned char* occ, const unsigned char* lab,
                     unsigned char* near, int R, const SphAirBoxes& bx, cudaStream_t st)
{
    k_cav_near<<<vblocks(v), BLK, 0, st>>>(v, occ, lab, near, R, bx);
}

void sph_set_soldbox(int on, double z, double y0, double y1)
{
    sph_use_soldbox = on ? 1 : 0;
    sph_soldbox_on_host = on ? 1 : 0;
    sph_soldbox_z_host = z;
    sph_soldbox_y0_host = y0;
    sph_soldbox_y1_host = y1;
    sph_apply_soldbox();
}

// ---------------------------------------------------------------------------
// Prescribed rotor (single-GPU path), see sph.h.  The host parses
// SPH_ROTOR="cx,cy,cz,ax,ay,az,omega" and installs the parameters here; the
// pass1_fluid wall branch reads the device symbols, so the host never touches
// the kernel signatures.
// ---------------------------------------------------------------------------
static int    sph_rotor_on_host = 0;
static double sph_rotor_cx_host = 0.0, sph_rotor_cy_host = 0.0, sph_rotor_cz_host = 0.0;
static double sph_rotor_ax_host = 0.0, sph_rotor_ay_host = 0.0, sph_rotor_az_host = 1.0;
static double sph_rotor_om_host = 0.0;
static double sph_rotor_tag_host = -3.0;

void sph_apply_rotor()
{
    cudaMemcpyToSymbol(sph_rotor_on,  &sph_rotor_on_host,  sizeof(int));
    cudaMemcpyToSymbol(sph_rotor_cx,  &sph_rotor_cx_host,  sizeof(double));
    cudaMemcpyToSymbol(sph_rotor_cy,  &sph_rotor_cy_host,  sizeof(double));
    cudaMemcpyToSymbol(sph_rotor_cz,  &sph_rotor_cz_host,  sizeof(double));
    cudaMemcpyToSymbol(sph_rotor_ax,  &sph_rotor_ax_host,  sizeof(double));
    cudaMemcpyToSymbol(sph_rotor_ay,  &sph_rotor_ay_host,  sizeof(double));
    cudaMemcpyToSymbol(sph_rotor_az,  &sph_rotor_az_host,  sizeof(double));
    cudaMemcpyToSymbol(sph_rotor_om,  &sph_rotor_om_host,  sizeof(double));
    cudaMemcpyToSymbol(sph_rotor_tag, &sph_rotor_tag_host, sizeof(double));
}

void sph_set_rotor(int on, double cx, double cy, double cz,
                   double ax, double ay, double az, double omega, double tag)
{
    sph_rotor_on_host = on ? 1 : 0;
    sph_rotor_cx_host = cx; sph_rotor_cy_host = cy; sph_rotor_cz_host = cz;
    sph_rotor_ax_host = ax; sph_rotor_ay_host = ay; sph_rotor_az_host = az;
    sph_rotor_om_host = omega;
    sph_rotor_tag_host = tag;
    sph_apply_rotor();
}

void sph_set_rotor_torq(void* dev_ptr)
{
    cudaMemcpyToSymbol(sph_torq_ptr, &dev_ptr, sizeof(void*));
}

void sph_set_rotor_vecn0(void* dev_ptr)
{
    cudaMemcpyToSymbol(sph_rotor_vecn0, &dev_ptr, sizeof(void*));
}

int gra_fallback_count()
{
    int n = 0;
    cudaMemcpyFromSymbol(&n, sph_gra_fallbacks, sizeof(int));
    return n;
}

template <class Real>
void launch_cell_hist(SphPtrsT<Real> s, int* d_count, int* d_solid, int* d_fluid, cudaStream_t st)
{
    k_cell_hist<Real><<<nblocks(s.d.numP), BLK, 0, st>>>(s, d_count, d_solid, d_fluid);
}

template <class Real>
void launch_build_solid_pack(SphPtrsT<Real> s, cudaStream_t st)
{
    // the pack covers every slot from ntotal to numP: the owned solids, then
    // the owned walls (unused, but Pia/solidPack are indexed by q - ntotal) and
    // finally the ghost solids, whose A arrives through the one-off exchange.
    // P13: owned solids first, then the ghost solids; walls and ghost fluids have
    // no slot at all
    if (s.d.solnum > 0)
        k_build_solid_pack<Real><<<nblocks(s.d.solnum), BLK, 0, st>>>(s, s.d.ntotal, 0, s.d.solnum);
    if (s.d.ngs > 0)
        k_build_solid_pack<Real><<<nblocks(s.d.ngs), BLK, 0, st>>>(s, s.d.gs0, s.d.solnum, s.d.ngs);
}

template <class Real>
void launch_copy_xf(SphPtrsT<Real> s, cudaStream_t st)
{
    k_copy_xf<Real><<<nblocks(s.d.numP), BLK, 0, st>>>(s);
}

template <class Real>
void launch_cavity_seed(SphPtrsT<Real> s, cudaStream_t st)
{
    k_cavity_seed<Real><<<nblocks(s.d.ntotal), BLK, 0, st>>>(s);
}

template <class Real>
void launch_solid_pair_count(SphPtrsT<Real> s, int* d_cnt, cudaStream_t st)
{
    k_solid_pair_count<Real><<<nblocks(s.d.nsolC), BLK, 0, st>>>(s, d_cnt);
}

template <class Real>
void launch_solid_pair_fill(SphPtrsT<Real> s, int* d_cur, cudaStream_t st)
{
    if (sph_a3_lean)
        k_solid_pair_fill<Real, true><<<nblocks(s.d.nsolC), BLK, 0, st>>>(s, d_cur);
    else
        k_solid_pair_fill<Real, false><<<nblocks(s.d.nsolC), BLK, 0, st>>>(s, d_cur);
}

template <class Real>
void launch_fluid_nbr_build(SphPtrsT<Real> s, cudaStream_t st)
{
    k_fluid_nbr_build<Real><<<nblocks(s.d.ntotal), BLK, 0, st>>>(s);
}

template <class Real>
void launch_pass1_fluid_over_list(SphPtrsT<Real> s, cudaStream_t st)
{
    k_pass1_fluid_body<Real, true><<<nblocks(s.d.ntotal), BLK, 0, st>>>(s);
}

void launch_cell_sort(const int* d_cellStart, int* d_sorted, int ncell,
                      const int* d_gid, cudaStream_t st)
{
    k_cell_sort<<<(ncell + BLK - 1) / BLK, BLK, 0, st>>>(d_cellStart, d_sorted, ncell, d_gid);
}

// P15: the exclusive scan over the cells used to be a single 512-thread block,
// which is fine for a per-rank grid but not for the *global* grid V2 hands every
// rank: at 19.3 M particles (3.1 M cells) that kernel costs 6.5 ms per rank per
// step, about +20 % on the K=8 step.  cub::DeviceScan does the same integer scan
// across the whole device in 0.012-0.030 ms, with identical output (an integer
// prefix sum is exact), so the cell lists and V2's byte-identity are unchanged.
//
// The input has ncell + 1 entries: the caller keeps a trailing zero, so the sum
// of all counts lands in start[ncell] exactly as the old kernel wrote it.  The
// scatter pass then wants the cursor array re-armed with the start offsets, which
// is one device-to-device copy.
void launch_cell_scan(int* d_cellStart, int* d_count, int ncell, int*& d_tmp,
                      size_t& tmp_bytes, cudaStream_t st)
{
    const int n = ncell + 1;
    size_t need = 0;
    CUB_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, need, d_count, d_cellStart, n, st));
    if (need > tmp_bytes)
    {
        if (d_tmp) CUDA_FREE(d_tmp);
        CUB_CHECK(cudaMalloc(&d_tmp, need));
        tmp_bytes = need;
    }
    CUB_CHECK(cub::DeviceScan::ExclusiveSum(d_tmp, tmp_bytes, d_count, d_cellStart, n, st));
    // re-arm the cursor (count[] becomes start[])
    if (ncell > 0)
        CUDA_CHECK(cudaMemcpyAsync(d_count, d_cellStart, (size_t)ncell * sizeof(int),
                                   cudaMemcpyDeviceToDevice, st));
}

template <class Real>
void launch_cell_scatter(SphPtrsT<Real> s, int* d_cursor, cudaStream_t st)
{
    k_cell_scatter<Real><<<nblocks(s.d.numP), BLK, 0, st>>>(s, d_cursor);
}

template <class Real>
void launch_count_pairs(SphPtrsT<Real> s, int* d_niac, cudaStream_t st)
{
    k_count_pairs<Real><<<nblocks(s.d.num), BLK, 0, st>>>(s, d_niac);
}

template <class Real>
void launch_nbr_count(SphPtrsT<Real> s, int* d_out, cudaStream_t st)
{
    k_nbr_count<Real><<<nblocks(s.d.num), BLK, 0, st>>>(s, d_out);
}

template <class Real>
void launch_nbr_list(SphPtrsT<Real> s, int target, int* d_out, int* d_n, cudaStream_t st)
{
    k_nbr_list<Real><<<1, 1, 0, st>>>(s, target, d_out, d_n);
}

template <class Real>
void launch_bench_loads(SphPtrsT<Real> s, Real* out, bool scatter, cudaStream_t st)
{
    if (scatter) k_bench_loads<Real, true><<<nblocks(s.d.ntotal), BLK, 0, st>>>(s, out);
    else         k_bench_loads<Real, false><<<nblocks(s.d.ntotal), BLK, 0, st>>>(s, out);
}

template <class Real>
void launch_prepare(SphPtrsT<Real> s, cudaStream_t st)
{
    if (sph_phase3)
        k_prepare<Real, true><<<nblocks(s.d.num), BLK, 0, st>>>(s);
    else
        k_prepare<Real><<<nblocks(s.d.num), BLK, 0, st>>>(s);
}

template <class Real>
void launch_gas_density(SphPtrsT<Real> s, cudaStream_t st)
{
    k_gas_density<Real><<<nblocks(s.d.ntotal), BLK, 0, st>>>(s);
}

template <class Real>
void launch_density_reinit(SphPtrsT<Real> s, cudaStream_t st)
{
    k_density_reinit_a<Real><<<nblocks(s.d.ntotal), BLK, 0, st>>>(s);
    k_density_reinit_b<Real><<<nblocks(s.d.ntotal), BLK, 0, st>>>(s);
}

template <class Real>
void launch_update_wall(SphPtrsT<Real> s, cudaStream_t st)
{
    const int n = s.d.num - s.d.nall;
    if (n <= 0) return;
    k_update_wall<Real><<<nblocks(n), BLK, 0, st>>>(s);
}

template <class Real>
void launch_finalize_wall_p(SphPtrsT<Real> s, cudaStream_t st)
{
    const int n = s.d.num - s.d.nall;
    if (n <= 0) return;
    k_finalize_wall_p<Real><<<nblocks(n), BLK, 0, st>>>(s);
}

template <class Real>
void launch_pass1(SphPtrsT<Real> s, cudaStream_t st)
{
    launch_pass1_fluid(s, st);
    launch_pass1_solid(s, st);
}

// CAV = SPH_CAV mode 2 (vapour void), RAMP = a spinning-up rotor
// (SPH_ROTOR_RAMP, alpha != 0); false/false compiles the HEAD kernels unchanged
template <class Real, bool CAV, bool RAMP>
static void launch_pass1_fluid_t(SphPtrsT<Real> s, cudaStream_t st)
{
    if (!sph_fast_fluid_loop)
    {
        k_pass1_fluid<Real, CAV, RAMP><<<nblocks(s.d.ntotal), BLK, 0, st>>>(s);
        return;
    }
    // S1: launch over the cell-sorted order.  sorted[] holds numP slots, which
    // is exactly what a decomposed rank has: the owned particles compute and the
    // ghost fluid/solid/wall slots fall out at the ntotal test.
    const int sorted = (sph_sorted_threads < 0)
                           ? (sizeof(Real) < sizeof(double) ? 1 : 0)
                           : sph_sorted_threads;
    if (sorted)
    {
        k_pass1_fluid_body<Real, false, true, CAV, RAMP><<<nblocks(s.d.numP), BLK, 0, st>>>(s);
        return;
    }
    // P1: the list pays off only in fp64; fp32 is traversal bound and the fused
    // kernel won on both GPUs measured so far (see docs, P1/P7).
    if constexpr (sizeof(Real) >= sizeof(double))
    {
        if (sph_use_fluid_list && s.fwidth > 0)
        {
            k_fluid_nbr_build<Real><<<nblocks(s.d.ntotal), BLK, 0, st>>>(s);
            k_pass1_fluid_body<Real, true, false, CAV, RAMP><<<nblocks(s.d.ntotal), BLK, 0, st>>>(s);
            return;
        }
        k_pass1_fluid_body<Real, false, false, CAV, RAMP><<<nblocks(s.d.ntotal), BLK, 0, st>>>(s);
    }
    else
    {
        k_pass1_fluid_body<Real, false, false, CAV, RAMP><<<nblocks(s.d.ntotal), BLK, 0, st>>>(s);
    }
}

// XM != 0: the extended pass-1 bodies (bit 1 multi-phase, bit 2 the Zhang 2022
// wall extras).  The host refuses SPH_CAV and SPH_LITERALFLUID with them; the
// fp64 neighbour list is a speed option only, so these use the fused walk, in
// the cell-sorted order where the build would use it.
template <class Real, bool RAMP, int XM>
static void launch_pass1_fluid_xm(SphPtrsT<Real> s, cudaStream_t st)
{
    const int sorted = (sph_sorted_threads < 0)
                           ? (sizeof(Real) < sizeof(double) ? 1 : 0)
                           : sph_sorted_threads;
    if (sorted)
        k_pass1_fluid_body<Real, false, true, false, RAMP, XM><<<nblocks(s.d.numP), BLK, 0, st>>>(s);
    else
        k_pass1_fluid_body<Real, false, false, false, RAMP, XM><<<nblocks(s.d.ntotal), BLK, 0, st>>>(s);
}
template <class Real, int XM>
static void launch_pass1_fluid_xm_r(SphPtrsT<Real> s, cudaStream_t st)
{
    if (sph_rotor_al_host != 0.0) launch_pass1_fluid_xm<Real, true, XM>(s, st);
    else                          launch_pass1_fluid_xm<Real, false, XM>(s, st);
}

template <class Real>
void launch_pass1_fluid(SphPtrsT<Real> s, cudaStream_t st)
{
    // the switches are host mirrors: a __device__ flag read here would be the
    // host shadow copy, always 0 (review C46)
    const int xm = (sph_phase3 ? 1 : 0) | (sph_wallx_host ? 2 : 0);
    if (xm == 1) { launch_pass1_fluid_xm_r<Real, 1>(s, st); return; }
    if (xm == 2) { launch_pass1_fluid_xm_r<Real, 2>(s, st); return; }
    if (xm == 3) { launch_pass1_fluid_xm_r<Real, 3>(s, st); return; }
    const bool ramp = (sph_rotor_al_host != 0.0);
    if (sph_cav_mode == 2)
    {
        if (ramp) launch_pass1_fluid_t<Real, true, true>(s, st);
        else      launch_pass1_fluid_t<Real, true, false>(s, st);
    }
    else
    {
        if (ramp) launch_pass1_fluid_t<Real, false, true>(s, st);
        else      launch_pass1_fluid_t<Real, false, false>(s, st);
    }
}

template <class Real>
void launch_pass1_solid(SphPtrsT<Real> s, cudaStream_t st)
{
    if (sph_use_static_solid)   // C19: one path for the whole run, even with no pair
    {
        if (sph_a3_lean)
            k_pass1_solid_static<Real, true><<<nblocks(s.d.nsolC), BLK, 0, st>>>(s);
        else
            k_pass1_solid_static<Real, false><<<nblocks(s.d.nsolC), BLK, 0, st>>>(s);
    }
    else
        k_pass1_solid<Real><<<nblocks(s.d.nsolC), BLK, 0, st>>>(s);
}

template <class Real>
void launch_pass2_fluid(SphPtrsT<Real> s, cudaStream_t st)
{
    k_pass2_fluid<Real><<<nblocks(s.d.ntotal), BLK, 0, st>>>(s);
}

template <class Real>
void launch_pass2_solid(SphPtrsT<Real> s, cudaStream_t st)
{
    if (sph_use_static_solid)   // C19: one path for the whole run, even with no pair
    {
        if (sph_a3_lean)
            k_pass2_solid_static<Real, true><<<nblocks(s.d.solnum), BLK, 0, st>>>(s);
        else
            k_pass2_solid_static<Real, false><<<nblocks(s.d.solnum), BLK, 0, st>>>(s);
    }
    else
        k_pass2_solid<Real><<<nblocks(s.d.solnum), BLK, 0, st>>>(s, s.d.ntotal);
}

template <class Real>
void launch_update_fluid(SphPtrsT<Real> s, cudaStream_t st)
{
    if (sph_phase3)
        k_update_fluid<Real, true><<<nblocks(s.d.ntotal), BLK, 0, st>>>(s, sph_reflect_guard);
    else
        k_update_fluid<Real><<<nblocks(s.d.ntotal), BLK, 0, st>>>(s, sph_reflect_guard);
}

template <class Real>
void launch_update_solid(SphPtrsT<Real> s, cudaStream_t st)
{
    k_update_solid<Real><<<nblocks(s.d.solnum), BLK, 0, st>>>(s, s.d.ntotal);
}

template <class Real>
void launch_update_pos(SphPtrsT<Real> s, cudaStream_t st)
{
    if (sph_phase3)
        k_update_pos<Real, true><<<nblocks(s.d.num), BLK, 0, st>>>(s);
    else
        k_update_pos<Real><<<nblocks(s.d.num), BLK, 0, st>>>(s);
}

template <class Real>
void launch_rotor_v(SphPtrsT<Real> s, Real theta, Real omega, Real dtheta, cudaStream_t st)
{
    k_rotor_v<Real><<<nblocks(s.d.num), BLK, 0, st>>>(s, theta, omega, dtheta);
}

template <class Real>
void launch_torq_reduce(const Real* torq, int num, double* out, cudaStream_t st)
{
    const int nb = num > 0 ? (num + 255) / 256 : 1;
    k_torq_reduce<Real><<<nb, 256, 0, st>>>(torq, num, out);
}

void sph_set_rotor_omega(double om)
{
    cudaMemcpyToSymbol(sph_rotor_om, &om, sizeof(double));
}

void sph_set_rotor_alpha(double al)
{
    cudaMemcpyToSymbol(sph_rotor_al, &al, sizeof(double));
    sph_rotor_al_host = al;
}

void sph_set_nu(double nu)
{
    cudaMemcpyToSymbol(sph_nu, &nu, sizeof(double));
}

void sph_set_eta(double eta_int, double eta_surf)
{
    cudaMemcpyToSymbol(sph_eta_int, &eta_int, sizeof(double));
    cudaMemcpyToSymbol(sph_eta_surf, &eta_surf, sizeof(double));
}

void sph_set_wall_dbp(int on)
{
    cudaMemcpyToSymbol(sph_wall_dbp, &on, sizeof(int));
}

void sph_set_wall_adami(int on)
{
    cudaMemcpyToSymbol(sph_wall_adami, &on, sizeof(int));
}

void sph_set_p_vap(double p_vap)
{
    cudaMemcpyToSymbol(sph_p_vap, &p_vap, sizeof(double));
}

void sph_set_rho_min(double rho_min)
{
    cudaMemcpyToSymbol(sph_rho_min, &rho_min, sizeof(double));
}

void sph_set_rho_cav(double rho_cav)
{
    cudaMemcpyToSymbol(sph_rho_cav, &rho_cav, sizeof(double));
}

void sph_set_cav_bc(int on)
{
    cudaMemcpyToSymbol(sph_cav_bc, &on, sizeof(int));
}

void sph_set_cav_alpha(int on)
{
    cudaMemcpyToSymbol(sph_cav_alpha, &on, sizeof(int));
}

void sph_set_cav_seed_r(double r)
{
    cudaMemcpyToSymbol(sph_cav_seed_r, &r, sizeof(double));
}

void sph_set_cav_tau(double tau)
{
    cudaMemcpyToSymbol(sph_cav_tau, &tau, sizeof(double));
}

void sph_set_h_cap(double cap)
{
    cudaMemcpyToSymbol(sph_h_cap, &cap, sizeof(double));
}

// ---------------------------------------------------------------------------
// Multi-phase model and the Zhang (2022) wall extras.  The device symbols are
// per GPU: the apply functions upload the stored host copy again, and they keep
// the host mirrors the launchers read (sph_phase3, sph_wallx_host).
// ---------------------------------------------------------------------------
static SphPhase3Params sph_mp_params_host;
static int    sph_penalty_on_host = 0, sph_wall_n_host = 0;
static double sph_penalty_c_host = 0.01, sph_penalty_invhs_host = 200.0;

void sph_set_phase3(const SphPhase3Params& P)
{
    sph_mp_params_host = P;
    sph_apply_phase3();
}
void sph_apply_phase3()
{
    const SphPhase3Params& P = sph_mp_params_host;
    sph_phase3 = P.on ? 1 : 0;
    const int    on    = sph_phase3;
    const int    tvf   = (P.on && P.tvf) ? 1 : 0;
    const double relax = (P.cav_tau > 0.0) ? exp(-(double)SPH_DT / P.cav_tau) : 0.0;
    const double rbk   = (P.cav_n0 > 0.0) ? 3.0 / (4.0 * SPH_PI_ * P.cav_n0) : 0.0;
    const double isig  = (P.sigma0 > 0.0) ? 1.0 / P.sigma0 : 0.0;
    cudaMemcpyToSymbol(sph_mp_on,   &on,           sizeof(int));
    cudaMemcpyToSymbol(sph_mp_cl,   &P.c_liq,      sizeof(double));
    cudaMemcpyToSymbol(sph_mp_patm, &P.p_atm,      sizeof(double));
    cudaMemcpyToSymbol(sph_mp_gam,  &P.gas_gamma,  sizeof(double));
    cudaMemcpyToSymbol(sph_mp_clin, &P.c_gas_lin,  sizeof(double));
    cudaMemcpyToSymbol(sph_mp_rhov, &P.rho_vap,    sizeof(double));
    cudaMemcpyToSymbol(sph_mp_amax, &P.alpha_max,  sizeof(double));
    cudaMemcpyToSymbol(sph_mp_relax, &relax,       sizeof(double));
    cudaMemcpyToSymbol(sph_mp_rp,   &P.cav_rp,     sizeof(int));
    cudaMemcpyToSymbol(sph_mp_rbk,  &rbk,          sizeof(double));
    cudaMemcpyToSymbol(sph_mp_cv,   &P.cav_cv,     sizeof(double));
    cudaMemcpyToSymbol(sph_mp_cc,   &P.cav_cc,     sizeof(double));
    cudaMemcpyToSymbol(sph_mp_anuc, &P.alpha_nuc,  sizeof(double));
    cudaMemcpyToSymbol(sph_mp_tvf,  &tvf,          sizeof(int));
    cudaMemcpyToSymbol(sph_mp_pb,   &P.tvf_pb,     sizeof(double));
    cudaMemcpyToSymbol(sph_mp_isig, &isig,         sizeof(double));
    cudaMemcpyToSymbol(sph_mp_dp,   &P.dp,         sizeof(double));
    cudaMemcpyToSymbol(sph_mp_open, &P.open,       sizeof(int));
    const double pbm = (P.pb_mom >= 0.0) ? P.pb_mom : P.p_atm;
    cudaMemcpyToSymbol(sph_mp_pbm,  &pbm,          sizeof(double));
    cudaMemcpyToSymbol(sph_mp_pbt,  &P.pb_tic,     sizeof(int));
    cudaMemcpyToSymbol(sph_mp_pfl,  &P.pb_floor,   sizeof(double));
}

void sph_set_penalty(int on, double hs, double scale)
{
    sph_penalty_on_host = on ? 1 : 0;
    sph_penalty_invhs_host = (hs > 0.0) ? 1.0 / hs : 200.0;
    sph_penalty_c_host = 0.01 * scale;          // 0.01 hs/hf, one resolution
    sph_apply_penalty();
}
void sph_apply_penalty()
{
    cudaMemcpyToSymbol(sph_penalty_on,    &sph_penalty_on_host,    sizeof(int));
    cudaMemcpyToSymbol(sph_penalty_c,     &sph_penalty_c_host,     sizeof(double));
    cudaMemcpyToSymbol(sph_penalty_invhs, &sph_penalty_invhs_host, sizeof(double));
    sph_wallx_host = (sph_penalty_on_host || sph_wall_n_host) ? 1 : 0;
}
void sph_set_wall_n(int on)
{
    sph_wall_n_host = on ? 1 : 0;
    sph_apply_wall_n();
}
void sph_apply_wall_n()
{
    cudaMemcpyToSymbol(sph_wall_n, &sph_wall_n_host, sizeof(int));
    sph_wallx_host = (sph_penalty_on_host || sph_wall_n_host) ? 1 : 0;
}

template <class Real>
void launch_rotor_unrotate(SphPtrsT<Real> s, Real theta, cudaStream_t st)
{
    k_rotor_unrotate<Real><<<nblocks(s.d.num), BLK, 0, st>>>(s, theta);
}

template <class Real>
void launch_constitution(SphPtrsT<Real> s, cudaStream_t st)
{
    k_constitution<Real><<<nblocks(s.d.nsolC), BLK, 0, st>>>(s);
}

template <class Real>
void launch_pass2(SphPtrsT<Real> s, cudaStream_t st)
{
    launch_pass2_fluid(s, st);
    launch_pass2_solid(s, st);
}

template <class Real>
void launch_update(SphPtrsT<Real> s, cudaStream_t st)
{
    if (sph_phase3)
    {
        k_update_fluid<Real, true><<<nblocks(s.d.ntotal), BLK, 0, st>>>(s, sph_reflect_guard);
        k_update_solid<Real><<<nblocks(s.d.solnum), BLK, 0, st>>>(s, s.d.ntotal);
        k_update_pos<Real, true><<<nblocks(s.d.num), BLK, 0, st>>>(s);
        return;
    }
    k_update_fluid<Real><<<nblocks(s.d.ntotal), BLK, 0, st>>>(s, sph_reflect_guard);
    k_update_solid<Real><<<nblocks(s.d.solnum), BLK, 0, st>>>(s, s.d.ntotal);
    k_update_pos<Real><<<nblocks(s.d.num), BLK, 0, st>>>(s);
}

template <class Real>
void launch_nor_sumvecn(SphPtrsT<Real> s, Real* d_sumvecn, cudaStream_t st)
{
    k_nor_sumvecn<Real><<<nblocks(s.d.num), BLK, 0, st>>>(s, d_sumvecn);
}

template <class Real>
void launch_nor_normalize(SphPtrsT<Real> s, Real* d_sumvecn, cudaStream_t st)
{
    k_nor_normalize<Real><<<nblocks(s.d.num), BLK, 0, st>>>(s, d_sumvecn);
}

template <class Real>
void launch_gra_correc(SphPtrsT<Real> s, Real* d_a, cudaStream_t st)
{
    k_gra_correc<Real><<<nblocks(s.d.solnum), BLK, 0, st>>>(s, d_a, s.d.ntotal);
}

template <class Real>
void launch_gra_invert(SphPtrsT<Real> s, Real* d_a, cudaStream_t st)
{
    k_gra_invert<Real><<<nblocks(s.d.solnum), BLK, 0, st>>>(s, d_a, s.d.ntotal);
}

// ---------------------------------------------------------------------------
// D1 exchange launchers (fp64 records, see k_xch_gather above)
//
// The records of ALL peers live in one pinned block per rank, at offsets the
// host computed once; the gather kernel writes them into a device staging
// block that is copied to host memory in one call, and the scatter kernel reads
// the relayed block after a single copy back.  One step therefore costs two
// kernel launches and two copies per exchange point, not two copies per peer.
// (With 8 ranks a 3-D block has up to 26 peers: per-peer cudaMemcpyAsync on
// Windows/WDDM is ~150 us even for 30 kB, which used to dominate the step.)
// ---------------------------------------------------------------------------
template <class Real>
void launch_xch_gather(SphPtrsT<Real> s, int mode, const int* d_idx, const int* d_off,
                       int n, double* d_stage, cudaStream_t st)
{
    if (n <= 0) return;
    switch (mode)
    {
        case 0: k_xch_gather<Real, 0><<<nblocks(n), BLK, 0, st>>>(s, d_idx, d_off, n, d_stage); break;
        case 1: k_xch_gather<Real, 1><<<nblocks(n), BLK, 0, st>>>(s, d_idx, d_off, n, d_stage); break;
        default: k_xch_gather<Real, 4><<<nblocks(n), BLK, 0, st>>>(s, d_idx, d_off, n, d_stage); break;
    }
}

template <class Real>
void launch_xch_scatter(SphPtrsT<Real> s, int mode, const int* d_idx, const int* d_off,
                        int n, const double* d_base, cudaStream_t st)
{
    if (n <= 0) return;
    switch (mode)
    {
        case 0: k_xch_scatter<Real, 0><<<nblocks(n), BLK, 0, st>>>(s, d_idx, d_off, n, d_base); break;
        case 1: k_xch_scatter<Real, 1><<<nblocks(n), BLK, 0, st>>>(s, d_idx, d_off, n, d_base); break;
        default: k_xch_scatter<Real, 4><<<nblocks(n), BLK, 0, st>>>(s, d_idx, d_off, n, d_base); break;
    }
}

// TASK 2 / P9: irho is 1/rho and p is a function of rho, so the ghost block
// rebuilds both instead of receiving them.  gs0 is the first ghost-solid slot,
// so [num, gs0) is the ghost *fluid* block -- the only block whose p is read.
template <class Real>
void launch_xch_fixup(SphPtrsT<Real> s, cudaStream_t st)
{
    const int n = s.d.numP - s.d.num;
    if (n <= 0) return;
    const int nfluid = s.d.gs0 - s.d.num;
    k_xch_fixup<Real><<<nblocks(n), BLK, 0, st>>>(s, s.d.num, nfluid);
}

template <class Real>
void launch_disp_max(const SphPtrsT<Real> s, const double* d_xbuild,
                     unsigned long long* d_max, cudaStream_t st)
{
    if (s.d.num <= 0) return;
    k_disp_max<Real><<<nblocks(s.d.num), BLK, 0, st>>>(s, d_xbuild, d_max);
}

// P17: the reduced value goes into the tail of the E1 staging block, so it is
// copied to the host with the records and relayed with them.
void launch_disp_store(const unsigned long long* d_max, double* d_out, cudaStream_t st)
{
    k_disp_store<<<1, 1, 0, st>>>(d_max, d_out);
}

// ---------------------------------------------------------------------------
// explicit instantiations (guard with the CMake switches)
// ---------------------------------------------------------------------------
#define SPH_INSTANTIATE(Real)                                                          \
    template void launch_cell_hist<Real>(SphPtrsT<Real>, int*, int*, int*, cudaStream_t); \
    template void launch_build_solid_pack<Real>(SphPtrsT<Real>, cudaStream_t);            \
    template void launch_copy_xf<Real>(SphPtrsT<Real>, cudaStream_t);                    \
    template void launch_cavity_seed<Real>(SphPtrsT<Real>, cudaStream_t);                \
    template void launch_solid_pair_count<Real>(SphPtrsT<Real>, int*, cudaStream_t);     \
    template void launch_solid_pair_fill<Real>(SphPtrsT<Real>, int*, cudaStream_t);      \
    template void launch_fluid_nbr_build<Real>(SphPtrsT<Real>, cudaStream_t);            \
    template void launch_pass1_fluid_over_list<Real>(SphPtrsT<Real>, cudaStream_t);      \
    template void launch_cell_scatter<Real>(SphPtrsT<Real>, int*, cudaStream_t);        \
    template void launch_count_pairs<Real>(SphPtrsT<Real>, int*, cudaStream_t);         \
    template void launch_nbr_count<Real>(SphPtrsT<Real>, int*, cudaStream_t);           \
    template void launch_nbr_list<Real>(SphPtrsT<Real>, int, int*, int*, cudaStream_t); \
    template void launch_bench_loads<Real>(SphPtrsT<Real>, Real*, bool, cudaStream_t);   \
    template void launch_prepare<Real>(SphPtrsT<Real>, cudaStream_t);                   \
    template void launch_gas_density<Real>(SphPtrsT<Real>, cudaStream_t);               \
    template void launch_density_reinit<Real>(SphPtrsT<Real>, cudaStream_t);            \
    template void launch_pass1<Real>(SphPtrsT<Real>, cudaStream_t);                     \
    template void launch_pass1_fluid<Real>(SphPtrsT<Real>, cudaStream_t);               \
    template void launch_pass1_solid<Real>(SphPtrsT<Real>, cudaStream_t);               \
    template void launch_pass2_fluid<Real>(SphPtrsT<Real>, cudaStream_t);               \
    template void launch_pass2_solid<Real>(SphPtrsT<Real>, cudaStream_t);               \
    template void launch_update_fluid<Real>(SphPtrsT<Real>, cudaStream_t);              \
    template void launch_update_wall<Real>(SphPtrsT<Real>, cudaStream_t);               \
    template void launch_finalize_wall_p<Real>(SphPtrsT<Real>, cudaStream_t);           \
    template void launch_update_solid<Real>(SphPtrsT<Real>, cudaStream_t);              \
    template void launch_update_pos<Real>(SphPtrsT<Real>, cudaStream_t);                \
    template void launch_rotor_v<Real>(SphPtrsT<Real>, Real, Real, Real, cudaStream_t); \
    template void launch_rotor_unrotate<Real>(SphPtrsT<Real>, Real, cudaStream_t);\
    template void launch_torq_reduce<Real>(const Real*, int, double*, cudaStream_t);   \
    template void launch_constitution<Real>(SphPtrsT<Real>, cudaStream_t);              \
    template void launch_pass2<Real>(SphPtrsT<Real>, cudaStream_t);                     \
    template void launch_cav_occupy<Real>(SphPtrsT<Real>, const SphVox&, unsigned char*, unsigned int*, int, cudaStream_t); \
    template void launch_update<Real>(SphPtrsT<Real>, cudaStream_t);                    \
    template void launch_nor_sumvecn<Real>(SphPtrsT<Real>, Real*, cudaStream_t);        \
    template void launch_nor_normalize<Real>(SphPtrsT<Real>, Real*, cudaStream_t);      \
    template void launch_gra_correc<Real>(SphPtrsT<Real>, Real*, cudaStream_t);         \
    template void launch_gra_invert<Real>(SphPtrsT<Real>, Real*, cudaStream_t);         \
    template void launch_xch_gather<Real>(SphPtrsT<Real>, int, const int*, const int*,   \
                                          int, double*, cudaStream_t);                  \
    template void launch_xch_scatter<Real>(SphPtrsT<Real>, int, const int*, const int*,  \
                                           int, const double*, cudaStream_t);           \
    template void launch_xch_fixup<Real>(SphPtrsT<Real>, cudaStream_t);                 \
    template void launch_disp_max<Real>(SphPtrsT<Real>, const double*,                  \
                                        unsigned long long*, cudaStream_t);

#if SPH_HAVE_FP64
SPH_INSTANTIATE(double)
#endif
#if SPH_HAVE_FP32
SPH_INSTANTIATE(float)
#endif

