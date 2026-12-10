# Multi-phase SPH for the pump: the `SPH_PHASE3` model reviewed, and the model that replaces it

| | |
|---|---|
| Date | 2026-12-08 (runs finished 2026-12-09) |
| Author | Claude (Opus 5.5) |
| Code | `10663c3` (branch `pump`); the model came in `6d4c757`. The replacement is [multiphase/multiphase.patch](multiphase/multiphase.patch): `cuda/src` only, and `SPH_PHASE3` stays off by default. It is also applied, uncommitted, to `cuda/src`. |
| Read | `docs/THREEPHASE_PUMP.md`, `docs/MULTIPHASE_LITERATURE.md`, `cases/dambreak_2p/README.md`, `cases/pump_v6_case/make_pump_v6_3p.py`; in `cuda/src`, every `SPH_PHASE3` path: EOS, floors, both pass-1 kernels and their launcher, `k_gas_density`, `k_tvf_update`, `k_density_reinit`, `k_update_fluid`, the host switches and the checkpoint |
| References | **R20:** Rezavand, Zhang & Hu, JCP 2020 (arXiv:1903.09216). **Riemann SPH:** Zhang, Hu & Adams, JCP 2017. **Wall ghosts (A12):** Adami, Hu & Adams, JCP 2012. **Transport velocity:** Adami, Hu & Adams, JCP 2013. **Z22:** Zhang et al., EJM/B Fluids 2022. **δ⁺-SPH tensile instability control:** Sun et al., CMAME 2018. **Vapour transfer:** Schnerr & Sauer 2001. |
| Test machine | one RTX 4090 (`sm_89`), CUDA 12.2, g++-11; fp32; dx = 5 mm, dt = 5 µs, c_l = 48 m/s |

Finding IDs continue the clogging note: C46–C55, P31, L6–L11, V14–V20, M13.

---

## 1. Summary

**The committed three-phase model never ran its pair physics (C46).** The pass-1 launcher tests a `__device__` flag from host code. The host reads the flag's host shadow copy, which is always 0, so every `SPH_PHASE3=1` run used the single-phase pass 1 for gas–water and gas–wall pairs. That covers:

- the two-phase dam break in `cases/dambreak_2p`;
- the pump numbers in `docs/THREEPHASE_PUMP.md` §10;
- the compression box in `docs/MULTIPHASE_LITERATURE.md`.

The impedance Riemann solver and the transport-velocity stress were dead code.

**What would have run was wrong in more places** (§2):

- **C47:** the impedance solver's interface velocity: a water particle's continuity took half the relative velocity of an air neighbour instead of 0.1 %.
- **C48:** the gas is a linear EOS at c = 48 m/s, 37 times more compressible than air.
- **C49:** the gas is floored at −110 Pa.
- **C50:** its density summation is 0.3 % high.
- **C51:** the vapour fraction never enters the pressure.
- **C52:** the transport-velocity kernel moves particles while its neighbours read them.
- **C53:** `SPH_REINIT_EVERY`, which the doc recommends at 20, resets every density to ρ0 and erases the pressure field, hydrostatics included.
- **C54:** a gas particle's wall ghost has water density.

**The replacement** (§3) is one weakly compressible Riemann-SPH formulation for every pair:

- **Air:** the isothermal ideal gas (c0 = 290.6 m/s, which fits the build's dt = 5 µs), with its density from the normalised particle summation.
- **Water:** the homogeneous liquid–vapour mixture. The vapour fraction α enters the EOS through the liquid density, and the vapour transfer is bounded by the equilibrium fraction.
- **Riemann solver:** the acoustic solver with the right interface velocity.
- **Walls:** ghosts in the particle's own phase.
- **Gas transport velocity:** without the race, and with the extra stress on all pairs.
- **Truncated supports:** completed by the atmosphere (gas) or by vapour (a cavitating liquid).
- **Tension:** each particle's own pressure is lifted to at least 5 kPa in its own forces. This last part is not in the literature in this form (§4).
- **Checkpoint:** α is saved.

With `SPH_PHASE3` off, 125 of 126 kernels compile to exactly the SASS of the commit before the multi-phase one, and the last differs by one struct offset (V14). HEAD's 11 % single-phase slowdown is gone (P31).

**Validation** (§5, all fp32, Adami walls):

| case | what is checked | result |
|---|---|---|
| piston: 100 mm of water between two 75 mm air springs in a closed 90 mm box | equilibrium, period, mixing | Δp across the water 970–1038 Pa (weight 980 Pa). The water settles 0.42 mm, where Boyle's law gives 0.363, and the period is 43.5 ms against 38.2: the air springs are 13–23 % soft (L9). The water rests on air, which is Rayleigh–Taylor unstable; gas fingers enter the interior at 0.15 s. |
| rest: 55 mm of water under 60 mm of air | mixing, hydrostatics | in four realisations: no mixing, hydrostatic error ≤ 5.1 Pa RMS after 0.1 s, water ≤ 0.05 m/s; single air particles burst at up to 2 m/s |
| barometer: 0.3 m column, p_vap = −2 kPa, closed tank | column drop, vapour, air pressure | the column falls 9.7 mm, with 9.1 mL of vapour at its top and the air at 399 Pa; the closed-tank model gives 14.7 mm, 16 mL and 772 Pa. The residual wall lock holds the rest (L6). |
| dam break, two-phase against single-phase, 0.8 s | front, impact, walls | the front is 0.85 % behind single-phase on average (README: 5.7 %). The impact peaks at 4.0 kPa, where single-phase spikes reach 16.3 kPa. The gas volume changes by 0.05 %. No water or air enters the walls (README: 377 water and 387 air particles by 1.0 s). A film of floor air stays under the water (L6). |
| pump_v6 as it is (open tanks): 0.6 s at the physical p_vap, 1 s at −10 kPa | prime | the pump loses its prime as HEAD's did. The impeller region falls to 52–53 % by 0.6 s, and the eye's median pressure never falls below −1.3 kPa (L7). At −10 kPa the blades also cavitate during the spin-up. |
| pump_v6 primed, with closed air over both pools, `SPH_MP_OPEN=0`, 0.6 s | prime, eye, flow | the pump stays primed and pumps, as the vacuum model of the pump note did, without its air boxes. The impeller region holds 87 % at 0.58 s (benchmark: 84 % at 0.5 s). The eye's median averages −20 kPa (−15 to −18 at the benchmark's sampled times), the lower pool feeds 1.16 L/s (1.0–1.1) and the torque is −19.5 N·m (−17.7). The eye never reaches p_vap; vapour forms only in the blade passages and the volute (0.2 mL at 0.6 s). Water that enters the walls (pump note C37) also goes to p_vap and carries most of the reported vapour. No air leaves the closed volume. |
| the same with air in the loop, 0.5 s | priming with three phases | the three phases run together and stay stable. The water runs in from both pools and compresses the air caught in the pump to 1.2 kPa; the impeller turns in air. The pump does not prime in 0.5 s: its air has to leave as bubbles. No vapour forms, and 7 air particles cross a wall. |
| resume from a checkpoint | bit identity | fluid positions and pressures bit-identical, 500–1500 steps after the resume (vapour and transport velocity active) |

**The part that took the longest was the fix for tension, which the literature does not cover** (§4).

The textbook remedy is one constant background pressure in the momentum equation: here, the absolute pressure p + p_atm. It removes the tensile instability that pulls air into water below the gauge zero. It also turns the discrete wall lattice into a washboard that the first two fluid rows need 8–11 kPa/m to slide over. Measured at p_atm:

- a 0.3 m barometer column hung in its tube instead of falling 14.7 mm;
- the dam break's air locked to the side walls, built ±700 Pa, and slowed the collapse by 26 %.

The washboard scales with the background. Lifting each particle's own pressure to max(p_i, 5 kPa) keeps the interfaces clean and brings the dam break back to the single-phase front. It still holds the cavitating water at −99 kPa where it needs to be held. It does so at a residual wall lock of 0.4–0.55 kPa/m (L6).

**Limits** (§7):

- **L6:** the residual wall lock.
- **L7:** a void in the liquid is classified as atmosphere or vapour by rule.
- **L8:** cavities larger than α_max are voids at p_vap.
- **L9:** the air springs are soft next to the walls.
- **L10:** torque and wall pressure exclude the tension term; the model is single-GPU.
- **L11:** an air layer must not border a void. Its free surface is not held, so every gas region has to be closed by walls.

**What to do next:**

1. Run the pump with closed air and `SPH_MP_OPEN=0` (§6), not with open tanks. Before long runs, fix the generator's walls (pump note C34, C36). `--lid` fills the one-site holes, through which the air leaked and the water inside the walls fell to the vapour pressure (V20). The 5,460 water particles inside the walls remain.
2. Write α into the result files (L10). Until then, a final checkpoint holds it.
3. Fix the docs (M13).
4. If slow flow along walls matters, smooth the wall representation (L6). The barometer column and the dam break's floor film both show the lock.

---

## 2. Findings in the committed model (6d4c757)

Line numbers are those of `cuda/src/sph_kernels.cu` at `10663c3`.

### C46 — The multi-phase pass 1 never ran (High)

`launch_pass1_fluid` chooses the kernel on the host with `if (sph_phase3_dev != 0)` (`:3794`). `sph_phase3_dev` is a `__device__` variable. Host code that names it reads the host shadow copy, which `cudaMemcpyToSymbol` never writes, so the test is always false. Every `SPH_PHASE3=1` run so far took the single-phase pass 1:

- the gas–liquid pairs used the single-phase Riemann solver: P* = (p_i + p_j)/2 plus 0.25 c (ρ_i + ρ_j) β dU, with ρ_i + ρ_j ≈ 1001 at a water–air pair;
- the gas–wall pairs used a water ghost, `rhoR = 1000 + PR/c²`;
- the impedance solver and the A term of the transport velocity were dead code.

The device-side parts did run: the phase EOS in `k_prepare`, the floors, `k_gas_density`, `k_tvf_update` and the vapour relaxation. So the numbers in `cases/dambreak_2p/README.md` and in `docs/THREEPHASE_PUMP.md` §10 come from that mixture. Two of the README's conclusions survive the fix: the front is as single-phase, and the air takes the spikes out of the impact (V19). Its wall penetration does not: with the fix, no water or air enters the walls.

The fix reads host mirrors (`sph_phase3`, `sph_wallx_host`), as the rotor ramp already did with `sph_rotor_al_host`.

### C47 — The impedance Riemann solver has the wrong interface velocity (High once C46 is fixed)

The MP branch (`:1600`) computes `U_L − U* = 0.5 dU − (P_L − P_R)/(Z_L + Z_R)`. The acoustic Riemann solution (R20 Eq. 8) gives

    U* = (Z_L U_L + Z_R U_R + P_L − P_R)/(Z_L + Z_R)  →  U_L − U* = (Z_R dU − (P_L − P_R))/(Z_L + Z_R).

The two agree only for Z_L = Z_R. At a water–air pair, Z_R/(Z_L + Z_R) is 0.0012 with the committed c = 48 for both phases. The water's continuity equation therefore took half of the relative velocity instead of about a thousandth, as if the air were water. The air side does not matter, because the gas density comes from the summation. P* was right.

### C48 — The gas is 37 times too compressible (High for the pump)

`p = c_g² (ρ − ρ0)` with c_g = 48 m/s gives the air a bulk modulus of ρ0 c_g² = 2.8 kPa. Air at constant temperature has p_atm = 101 kPa. The doc says this itself (§2.1: "1 kPa makes the air 36 % denser"). For a dam break, where the air only has to get out of the way, an artificial c_g is defensible. In the pump it is not: closed air pockets, the tank head spaces and the air in the loop change volume 37 times too much for a given pressure. An air spring's period comes out √37 ≈ 6 times too long.

The physical isothermal gas has c0 = √(p_atm/ρ0) = 290.6 m/s. That fits the build's dt = 5 µs: (290.6 + 30)·dt/h = 0.214.

### C49 — The gas cannot go below −110 Pa (Medium)

`sph_rho_floor` and `k_gas_density` floor the gas at 0.96 ρ0, which is p ≥ −110 Pa at c_g = 48 (`:205`, `:971`). Air drawn into the pump eye (−15 to −23 kPa in the SPH_CAV runs) or trapped behind a column cannot expand, so it behaves like vapour at −110 Pa. The floor was added because an isolated gas particle summed to 0.15 kg/m³ and pulled on the water (README §6). The new model handles that case where it arises, at a truncated or empty support (§3.2), and lets the gas expand everywhere else.

### C50 — The gas summation is not normalised (Low)

`k_gas_density` (`:950`) returns `m Σ W`. On the deck's own lattice that is σ0 dx³ = 1.00314 times ρ0, so the gas at rest reads +0.31 %. With the committed EOS that is +8.6 Pa; with the physical gas EOS it would be +318 Pa. R20 Eq. (4) and Z22 Eq. (10) normalise by the lattice value.

### C51 — The vapour fraction never enters the pressure (Medium)

- The liquid EOS takes the mixture density as the liquid density, `p = c_l² (ρ − ρ0)` (`sph_pressure_eos_i`).
- A particle with vapour sits on the density floor `ρ_sat − α_max (ρ_sat − ρ_v)`, so its pressure is pinned at p_vap whatever α is: α is only a label.
- Its sound speed is set to 0.1 c_l for any α > 0 (`:1095`). That is a step in impedance at the first trace of vapour, not a property of the mixture.

docs/THREEPHASE_PUMP.md §2.2 describes the right idea (an EOS on the liquid density) but writes it with the mass-fraction formula, 1/ρ = (1 − α)/ρ_l + α/ρ_v (see M13).

### C52 — The transport velocity moves particles while their neighbours read them, and the A term covers gas–gas pairs only (Medium)

`k_tvf_update` (`:988`) gathers its neighbours' positions and, in the same kernel, adds the shift to `s.x` of its own particle. Other threads read positions that are, or are not yet, shifted, so the result depends on scheduling.

The extra stress of R20 Eq. (12), (1/ρ_i) Σ_j V_j (A_i + A_j)·∇W_ij, sums over every neighbour. The pass-1 code that applied it took gas–gas pairs only, so A_i of a gas particle next to water or a wall was dropped. Because of C46, it was never applied at all.

### C53 — `SPH_REINIT_EVERY` resets every density to ρ0 (High when used; the doc recommends 20)

`k_density_reinit` (`:906`) computes Σ m_j w_j / Σ (m_j/ρ0_j) w_j over same-phase neighbours. Within a phase every particle has the same mass and ρ0, so the ratio is ρ0 exactly, whatever the weights. (The weights are also dW/dq rather than W, and there is no self term, but neither matters.)

So every N steps the liquid without vapour, and all the gas, returns to ρ0, and the pressure field is erased. That includes the hydrostatic pressure: 3.9 kPa at the bottom of the dam-break column. The dam-break README turned it off for that reason. `docs/THREEPHASE_PUMP.md` §1.2 still recommends `SPH_REINIT_EVERY=20` for the pump.

### C54 — A gas particle's wall ghost carries water density (Medium)

`sph_limit_wall_ghost` (`:789`) floors the ghost density at `sph_rho_min` (957–960 kg/m³) whenever cavitation is on, whichever phase the particle belongs to. In the MP branch, a gas particle next to a wall therefore met a ghost with water density: an impedance about 800 times its own.

### C55 — The DBP wall continuity multiplies by ρ_p instead of dividing (pre-existing since 0098e79; report only)

In both pass-1 kernels (`:1303` and `:1633`; `:1288` and `:1694` with the patch), the wall's continuity term is written `rho_q (m_p * rhoi) ...`. There `rhoi = s.rho[p]` is the density, not its inverse, so the term is ρ_p² ≈ 10⁶ times too large. The DBP wall density then jumps between its two clamps, ρ0 and 1.02 ρ0 (0 and 46 kPa).

This only matters with `SPH_WALL_BC=dbp`, which is opt-in and refused with `SPH_PHASE3`. It is left unchanged here, because fixing it changes the single-phase DBP results.

### P31 — The committed model slowed the single-phase solver by 11 % (Medium)

The MP terms were runtime branches inside the default pass-1 kernel. They cost registers and spills, even though C46 meant they were never taken. Measured on pump_v6, single-phase fp32, Adami walls, rotor, 3000 steps:

| build | ms/step |
|---|---|
| 9317469 (before the multi-phase commit) | 1.530 |
| 10663c3 (HEAD) | 1.702 (+11 %) |
| this patch | 1.529 |

The patch compiles the extensions into their own instantiations through the template parameter `XM` (bit 1 multi-phase, bit 2 the Z22 wall extras). The default kernel is again the code from before the multi-phase commit (V14).

### M13 — Documentation that no longer holds

- **`docs/THREEPHASE_PUMP.md`**
  - **§0, §10 and §10.1–10.3:** the measured status and the pump numbers came from the single-phase pass 1 (C46). §0's thin head spaces need a closed top (L11).
  - **§1.2:** `SPH_REINIT_EVERY=20` erases the pressure field (C53).
  - **§2.1:** the gas is now the ideal gas (C48).
  - **§2.2:** `1/ρ = (1 − α)/ρ_l + α/ρ_v` holds for a mass fraction, not a volume fraction. With α a volume fraction, `1/ρ − α/ρ_v` is negative for any α above about 2·10⁻⁵, which is why the text needs a clamp. The mixture is ρ = (1 − α) ρ_l + α ρ_v.
  - **§2.2, mixture speed:** `c_l √(ρ_l/ρ)` is not Wood's speed (Wood: 1/(ρc²) = Σ α_k/(ρ_k c_k²)), and it rises with α instead of falling.
  - **§5.4:** the 0.1 c_l soft speed (C51).
  - **§10.3 recipe:** −10 kPa gauge is not "water at 75 °C". Water at 75 °C has a vapour pressure of 38.6 kPa, −62.7 kPa gauge; −10 kPa gauge is water at about 97 °C. With its open tanks the pump loses its prime (V20); §6 gives the closed-air recipe.
  - **§10.4:** the barometer column held for a reason other than the model class; see V17 and L6.
  - **§11:** α is now in the checkpoint (V18).
- **`docs/MULTIPHASE_LITERATURE.md` §6:** the L1–L6 status and the compression-box numbers came from runs with the single-phase pass 1 (C46).
- **`cases/dambreak_2p/README.md`:** the results came from the single-phase pass 1, and "c = 48 for both phases, as R20" is now an option (`SPH_C_GAS=48`), not the model.

---

## 3. The model now in `cuda/src` (`SPH_PHASE3=1`)

The deck format does not change. Fluid particles with `itype` 2 are liquid (water, which may carry vapour). `itype` 3 is gas (air). Walls, solids and the rotor are as before. Every fluid particle carries its phase's ρ0 in the deck's ρ0 column, and the gas mass is ρ0,gas dx³. One weakly compressible Riemann-SPH formulation (Zhang, Hu & Adams 2017; R20) acts on every pair.

### 3.1 Equations of state

**Gas:** the ideal gas in gauge form,

    p = p_atm ((ρ/ρ0)^γ − 1),   c² = γ (p + p_atm)/ρ,

with γ = 1 (isothermal) by default. For air, c0 = 290.6 m/s. `SPH_C_GAS=c` restores the linear R20 form c² (ρ − ρ0) as an option.

**Liquid with vapour:** the homogeneous equilibrium mixture. A particle of density ρ (mass over volume) holds a vapour volume fraction α at the saturated vapour density ρ_v. Its liquid is therefore at

    ρ_l = (ρ − α ρ_v)/(1 − α),   p = c_l² (ρ_l − ρ0) ≥ p_vap,   c = c_l/√(1 − α).

c is the frozen speed of this EOS: α is fixed over an acoustic step. At α = 0 this is the single-phase EOS bit for bit.

### 3.2 Densities

**Gas:** from the particle number density (R20 Eq. 4, Z22 Eq. 10),

    ρ_i = ρ0 σ_i/σ0,   σ_i = Σ_j W_ij  (j = i included; liquid, gas, walls and solids alike).

σ0 is the same sum over the deck's own lattice (σ0 dx³ = 1.00314), so the gas at rest reads ρ0 exactly (C50). Where the support is truncated (§3.6), the summation is short: 75 % in the surface row and 98.4 % one row down, which would be −1650 Pa. The gas there borders the atmosphere, so its density is not taken below ρ0. This replaces the 0.96 ρ0 floor (C49). An empty support (no neighbour at all) counts as truncated: an isolated gas particle would otherwise sum to its self term, 0.148 kg/m³ or −88.8 kPa, and take that into its first contact.

**Liquid:** the continuity equation with the Riemann velocity, kept in fp32 with the carried rounding as in the single-phase path. Its floor is ρ_sat − α_max (ρ_sat − ρ_v), with ρ_sat = ρ0 + p_vap/c_l², the density at which a particle reaches α_max.

### 3.3 Vapour (`SPH_P_VAP < 0`)

After the density step:

1. **The vapour rides with the flow.** α V is constant, so α ← α ρ_new/ρ_old, and compression or expansion goes into the liquid.
2. **Transfer toward the equilibrium fraction** α_eq(ρ) = (ρ_sat − ρ)/(ρ_sat − ρ_v), never past it, within [0, α_max]. The rate is either
   - an exponential relaxation over τ (`SPH_CAV_TAU3`, default 10⁻⁴ s), or
   - the Schnerr–Sauer rate (`SPH_CAV_RP`) with nuclei, n0 and the coefficients C_v and C_c.
   
   The bound keeps the explicit step stable at any rate.

A particle that has reached α_eq sits on the vapour pressure. Its volume is what the cavity occupies.

### 3.4 Pairs: the acoustic Riemann solver

For a pair (i, j), with L = i, R = j, dU = (v_i − v_j)·e_ij and Z = ρc:

    U_L − U* = (Z_R dU − (p_L − p_R)) / (Z_L + Z_R)
    P*       = (Z_L p_R + Z_R p_L + Z_L Z_R β dU) / (Z_L + Z_R),   β = min(3 max(dU, 0)/c̄, 1)

The momentum and continuity equations are the single-phase ones with these values. Equal states give back the single-phase expressions. At a water–air pair, P* is the air's pressure plus 0.7 % of the water's, and the water's continuity sees 0.7 % of the relative velocity (C47).

Viscous terms take the harmonic mean of the dynamic viscosities, so the pair force stays equal and opposite. A wall's Adami ghost is an image of the particle itself:

- p_g = p_i + ρ_i (g − a_w)·(r_g − r_i), floored at the particle's phase floor (p_vap for a cavitating liquid, −0.9 p_atm for gas);
- ρ_g = ρ_i + (p_g − p_i)/c_i², with c_g = c_i (C54).

### 3.5 Tension: a per-particle background pressure

A fluid below the gauge zero is in tension in the pair forces. That includes:

- the upper air of a closed tank;
- air drawn into the pump eye;
- a liquid carrying tension down to p_vap.

Every pair then attracts. A gas particle beside a slightly irregular liquid surface is pulled into the liquid: 8 mm in 2 ms at −500 Pa, measured. A constant background p_b in the momentum equation (Adami 2013; Hu & Adams 2006) removes the tension, and on its own it adds −2 p_b E_i/ρ_i to particle i, with E_i = Σ_j V_j ∇W_ij.

The constant has a cost here (L6). A fluid row sliding past a fixed lattice of wall particles sees E oscillate with its offset, |E|max = 0.039–0.055 /m in the first two rows (§4.1). The constant then acts as a washboard potential. To slide, those rows need a pressure gradient along the wall of 2 p_b |E|max: 8–11 kPa/m at p_b = p_atm. For comparison, water's hydrostatic gradient is 9.8 kPa/m. The threshold is the same for both phases, but air has no other force of that size. At p_b = p_atm:

- the dam break's air locked to the walls and built ±700 Pa, and the collapse ran 26 % slow;
- a 0.3 m barometer column hung in its tube.

The model therefore lifts each particle's own pressure, and only as far as needed:

    p_b,i = max(0, p_f − p_i),   effective pressure of i:  max(p_i, p_f).

p_f is `SPH_MP_PB=tic,p_f`, default 5 kPa. Where |p| ≪ p_f, this is a constant background p_f. Where the liquid is in deep tension (p_vap = −99 kPa for water at 20 °C), it is p_f − p_i, and only for those particles, which in the pump are in the fast flow at the eye and the blades. For p_i > p_f, nothing is added.

The term is not momentum-conserving. The difference between two particles' p_b is their pressure difference, so the error is that of the difference form of the pressure gradient, the tensile instability control of δ⁺-SPH (Sun et al. 2018). `SPH_MP_PB=<Pa>` gives a constant background instead.

### 3.6 Truncated supports: voids and the atmosphere

A support is truncated when |Σ V gradW·r| < 2.5 for the particle (−3 when full, 0 when empty), or for any fluid neighbour on the previous step. The particle's own test alone misses the second row under a surface: −2.83 on a lattice, and above −2.95 at 10 % disorder. The neighbour test flags rows 0–2 up to 20 % disorder ([multiphase/surf_check.py](multiphase/surf_check.py)).

There the missing neighbours are a void at pressure pv, and the background is replaced by the completion (p_i + pv) E_i/ρ_i. This is the pair force of the void with P* = (p_i + pv)/2.

| particle | the void is | pv |
|---|---|---|
| gas | the atmosphere (small or brief voids only: L11) | 0 |
| liquid with vapour, or p < p_vap + dp, or `SPH_MP_OPEN=0` | vapour | p_vap |
| other liquid | an open surface (single-phase free surface, p ≥ 0, no vapour) | — |

dp defaults to max(1000, −p_vap/2): 49.5 kPa for water.

`SPH_MP_OPEN=0` is for decks without an open liquid surface: closed tanks, or every liquid surface under explicit gas. There, every void in the liquid is vapour.

### 3.7 Light-phase transport velocity

This is Adami 2013, as R20 Eq. 11–12, `SPH_TVF` (default on). A gas particle is advected with v + dv, where dv = −dt (2 p_t/max(ρ, ρ0)) E. Its momentum carries (1/ρ_i) Σ_j V_j (A_i + A_j)·∇W_ij, with A = ρ v⊗dv.

dv is written to a second buffer and swapped on the host, so no thread reads a shift another thread is writing (C52). A_j uses the previous step's dv of every neighbour; a liquid's is 0. There is no shift at a truncated support, where E measures the void. p_t = 4 ρ0 c0² = 405 kPa for air.

### 3.8 Time step and checks

The host prints the acoustic CFL (c_max + v_max) dt/h at start-up. It refuses a build whose c dt/h > 0.25: air at 290.6 m/s gives 0.214 at dt = 5 µs. The `[phase]` report gives per phase:

- the particle count and volume;
- the particles that carry vapour, and the vapour volume;
- the gas density and pressure range.

α and the transport-velocity shift are in the checkpoint (V18).

### 3.9 Switches

| switch | default | meaning |
|---|---|---|
| `SPH_PHASE3=1` | off | the model; a deck with gas particles requires it |
| `SPH_P_VAP=p` | −98986 | vapour pressure, Pa gauge (water at 20 °C); 0 = no vapour, p ≥ 0 clamp |
| `SPH_P_ATM=p` | 101325 | the gauge zero of the gas EOS |
| `SPH_GAS_GAMMA=γ` | 1 | polytropic exponent of the gas |
| `SPH_C_GAS=c` | — | linear gas EOS c² (ρ − ρ0) instead (R20) |
| `SPH_RHO_VAP` | 0.0173 | saturated vapour density, kg/m³ |
| `SPH_ALPHA_MAX` | 0.5 | largest vapour fraction of a particle |
| `SPH_CAV_TAU3` | 10⁻⁴ s | relaxation time of the vapour transfer |
| `SPH_CAV_RP=1[,n0[,Cv[,Cc[,α_nuc]]]]` | off | Schnerr–Sauer rate instead of the relaxation |
| `SPH_TVF=0\|1[,p_t]` | on, 4 ρ0 c0² | gas transport velocity |
| `SPH_MP_PB=tic[,p_f] \| p` | tic, 5 kPa | per-particle background with floor p_f, or a constant one |
| `SPH_MP_DP=dp` | max(1000, −p_vap/2) | a liquid within dp of p_vap borders vapour |
| `SPH_MP_OPEN=0` | 1 | no open liquid surface: every void in the liquid is vapour |
| `SPH_PHASE_REPORT=n` | 5000 | `[phase]` report every n steps |
| `SPH_REINIT_EVERY=n` | 0 | Shepard filter of the liquid density (C53 fixed; not needed in the runs here) |
| `SPH_WALL_N`, `SPH_PENALTY` | off | Z22 wall extras, as committed; now in their own instantiation |

### 3.10 Where it is in the code

| place | what |
|---|---|
| `sph.h` | `SphPhase3Params` (every switch above); `SphPtrsT::c, alpha, vt, vtn`; `sph_is_gas`, `sph_is_liq`; the model summary |
| `sph_kernels.cu:151–188` | the device copies of the parameters; host mirrors `sph_phase3`, `sph_wallx_host` (C46) |
| `sph_mp_gas_eos`, `sph_mp_liq_praw`, `sph_mp_rho_sat`, `sph_mp_alpha_eq`, `sph_mp_state` (`:190–293`) | §3.1 |
| `k_prepare<MP>` (`:924`) | the phase EOS for every fluid particle |
| `k_gas_density` (`:1011`) | §3.2, after the cell sort and before pass 1 |
| `k_density_reinit_a/_b` (`:1059`, `:1083`) | the Shepard filter (C53), two passes so no thread reads a replaced density; a particle whose liquid support is incomplete keeps its density |
| `k_pass1_fluid_body<…, XM>` (`:1434`) | `XM & 1`: the Riemann solver of §3.4, the phase ghost, the truncation test, the tension control, the void completion, the transport velocity and A (§3.5–3.7); `XM & 2`: the Z22 wall extras |
| `sph_mp_update_density`, `k_update_fluid<MP>` (`:2602`, `:2671`) | the liquid density step and the vapour (§3.3) |
| `k_update_pos<MP>` (`:2824`) | the gas moves with v + dv |
| `launch_pass1_fluid` (`:3905`) | dispatch on host mirrors (C46) |
| `sph_host.cu`, `Solver::mp_from_deck` | σ0, the gas sound speed, the transport-velocity p_t, the dp default, the CFL check, the `[phase]` start-up lines |
| `sph_host.cu`, the step loop | `launch_gas_density` after the sort; the vt ↔ vtn swap after the step; `report_phase` |
| `sph_host.cu`, the checkpoint | α and vt (flag 128); a resume refuses a phase mismatch |
| `sph_host.cu`, `main` | the switches and their refusals |

Removed: `k_tvf_update` (C52), `k_density_reinit` (C53), the 0.96 ρ0 gas floor (C49), the 0.1 c_l soft speed (C51), and the gas branch of `sph_limit_wall_ghost` (C54).

---

## 4. Tension and walls: how the background pressure was chosen

### 4.1 The washboard

Take a lattice of fluid particles beside a lattice of wall particles at the same spacing. E_i = Σ_j V_j ∇W_ij vanishes only when the two lattices are in register. Sliding the fluid along the wall by a fraction of dx gives (Wendland C2, h = 1.5 dx, perfect lattices):

| fluid row from the wall | max \|E_tangential\| | E_normal over the offset |
|---|---|---|
| 0 | 0.039 /m | 0 to 0.176 /m |
| 1 | 0.055 /m | up to 0.079 /m |
| 2 | ≈ 0 | ≈ 0 |

With a background p_b the force on a particle in these rows is −2 p_b E/ρ. That is a potential: E is the gradient of Σ_j V_j W_ij, which is periodic in the offset. To slide past it, the rows need a pressure gradient along the wall of 2 p_b |E|max.

- At p_b = p_atm the gradient is 8–11 kPa/m. Water's hydrostatic gradient is 9.8 kPa/m, so a slow water column is held.
- Per unit mass the same force is 8–11 m/s² for water and 7–9·10³ m/s² for air. Air has no other force of that size.

### 4.2 What was tried

| formulation | piston (gas in the water by 0.2 s) | rest (mixing) | barometer (column drop; model 14.7 mm) | dam break (front at 0.195 s; single-phase 0.403 m) |
|---|---|---|---|---|
| gauge pressures only (the committed form) | gas drawn into the water: 8 mm in 2 ms at −500 Pa | — | — | — |
| constant p_b = p_atm (absolute pressure) | 0 | none | 1.0–1.3 mm: hangs | 0.297 m (−26 %) |
| p_atm on the gas only | 1,098 | 158 gas below, 136 water above | ≈ 20 mm | — |
| p_atm on the gas, and on the water in proportion to its gas neighbours (3 × their share of the support, at most 1) | 2,456 | 470 gas below, 355 water above | breaks up (the pool sprays to the lid) | — |
| p_atm with the wall's E projected on the wall normal | 4,674; ±12 kPa | water rises into the air | chaotic | — |
| constant p_b = 25 kPa | 0 | — | — | 0.372 m (−8 %) |
| constant p_b = 10 kPa | 0 | — | — | 0.393 m (−2.5 %) |
| constant p_b = 5 kPa | 11 (interior, late) | none | 10.8 mm | — |
| constant p_b = 2.5 / 2 kPa | — | — | 15.1 mm, still falling | 0.412 m (2 kPa) |
| per particle, max(0, 0 − p_i) | 570 | none, but the resting air stirs itself to 2 m/s | 20.5 mm, little vapour | 0.398 m |
| per particle, max(0, 10 kPa − p_i) | 0 | none | 6.1 mm | 0.393 m |
| **per particle, max(0, 5 kPa − p_i) (default)** | **16 (interior, from 0.15 s)** | **none** | **9.7 mm** | **0.403 m** |

The variants that split the background between phases fail because a background that differs between neighbours is an unbalanced force. The interface-weighted one gave a jump of about 80 kPa between adjacent rows.

The wall-normal projection fails at corners. On a perfect lattice it leaves E = (−29.7, −29.7) /m on the corner particle, which is 7·10⁶ m/s² for air.

The per-particle form is the tensile instability control of δ⁺-SPH (Sun et al. 2018) with a floor. Two neighbours' backgrounds differ by their pressure difference, so the error is that of the difference form of the gradient. Without the floor, nothing keeps the gas ordered: the air of the rest case stirred itself to 2 m/s, and its mean pressure rose 213 Pa as the lattice disordered.

### 4.3 The piston is Rayleigh–Taylor unstable

The piston rests 100 mm of water on air in a 90 mm box. A real one would not hold: a 30 mm mode grows with σ = √(gk) ≈ 45 /s, which is e⁹ in 0.2 s. So "no gas in the water" is not a pass criterion here.

At p_f = 5 kPa the first gas reaches the water at 0.15 s. It arrives as fingers 15–35 mm from the side walls and 5–12 mm above the interface, not along the walls. A larger background delays this by stiffening the lattice: none by 0.2 s at 10 kPa or above. The rest case, air over water, is the stable configuration, and it stays clean at every floor that was tried.

---

## 5. Results

All runs are fp32 with Adami walls and the default model (`SPH_MP_PB=tic,5000`, transport velocity on), unless a row says otherwise. They use the final source; the two builds before the last fixes of §3.2 are named where they appear. Validation decks come from `multiphase/make_cases.py`. For part of the runs the GPU was shared with another user's job, so step times scatter by about ±10 %; the P31 comparison ran back to back.

### 5.1 V14 — the single-phase solver is the code from before the multi-phase commit

`cuobjdump -sass` of `sph_kernels.cu`, compared with the same build of `9317469` (constant-bank offsets normalised):

- 125 of the 126 kernels are instruction-for-instruction identical.
- `k_update_pos<float>` differs only in one immediate: a struct offset that grew by 24 bytes with the new pointer fields.

The fp32 production instance of `k_pass1_fluid_body` (sorted, single-phase) keeps 64 registers, a 72 B stack and 80 B of spill stores. The multi-phase instance sits at the same 64-register cap with an 88 B stack and 184 B of spill stores.

### 5.2 P31 — cost

| run | ms/step |
|---|---|
| pump_v6, single-phase, `9317469` / HEAD / patch | 1.530 / 1.702 / 1.529 |
| pump_v6, open tanks, multi-phase with vapour (205,476 liquid) | 1.99 |
| pump_v6, closed air over both tanks (205,476 liquid, 237,333 gas) | 7.59 |
| pump_v6, closed air, air in the loop (167,044 liquid, 275,765 gas) | 8.44 |
| dam break, single-phase (22,400 water) / two-phase (+76,727 air) | 0.62 / 2.22 |
| dam break, two-phase, committed model (README) | 6.15 |

The multi-phase cost on the pump is the larger pass-1 instance, plus the gas summation kernel when there is gas. With closed air the gas is more than half of the particles, and a step costs 3.8 times one with open tanks.

### 5.3 V15 — piston

The deck is 100 mm of water between two 75 mm air layers in a closed 90 × 90 mm column. Boyle's law gives a drop of δ = 0.363 mm, Δp = ρgH = 980 Pa and T = 38.2 ms.

| window | mean water drop | p lower / upper air | Δp | gas in the water |
|---|---|---|---|---|
| 0–0.05 s | 0.380 mm | 445 / −439 Pa | 884 Pa | 0 |
| 0.05–0.10 s | 0.407 mm | 489 / −481 Pa | 970 Pa | 0 |
| 0.10–0.15 s | 0.437 mm | 521 / −517 Pa | 1038 Pa | 0 |
| 0.15–0.20 s | 0.453 mm | 509 / −523 Pa | 1032 Pa | 16 |

A damped-cosine fit gives T = 43.5 ms, decaying over 0.24 s, about a mean drop of 0.418 mm (upward zero crossings 43.5 ms apart). The water carries its weight: Δp ≈ 980 Pa. But the air springs are soft, 13 % in the mean drop and 23 % in the period.

Two contributions are visible, but they have not been separated (L9). Both are averages over 0.1–0.2 s:

- **Boundary rows read low.** The gas rows against the side walls, the floor and the water read 30–50 Pa below the bulk: 476–485 Pa against 525–537 Pa. With the atmospheric background the deficit was 150–200 Pa.
- **The interface is not flat.** The core's top gas row stands 0.69 mm above its start while the layer as a whole sinks 0.37 mm. This is the Rayleigh–Taylor bulge.

With the constant atmospheric background the period was 38.7 ms. That agreement came from the wall lock stiffening the springs: the period falls monotonically with p_b (38.7, 42.1, 43.2 and 43.5 ms at p_atm, 25, 10 and 5 kPa).

The gas that enters at 0.15 s is the Rayleigh–Taylor onset of §4.3.

### 5.4 V16 — rest

The deck is 55 mm of water under 60 mm of air in a closed 120 mm box. The initial pressures are the deck's; the deck has no hydrostatic initialisation, so the hydrostatic error starts at 287 Pa RMS.

The start-up waves make this run chaotic. Two runs that differ by 0.14 Pa at step 0 (the builds before and after the empty-support fix of §3.2), or by a 1 µm shift of one air particle, differ by 10⁻⁷ m at 5 ms and have swapped particles by 20 ms. The numbers below cover four such realisations: both builds, each with and without the shift.

| quantity, after 0.1 s unless stated | range over the four runs |
|---|---|
| hydrostatic error of the water | 4.2–5.1 Pa RMS at most; 2.3–3.7 Pa at 0.2 s |
| mean height of the water over the run | within an 11 µm band |
| fastest water particle | 0.045–0.048 m/s |
| gas below the interface, water above it | 0 in every frame |
| fastest air particle | 0.11, 0.27, 1.0 and 2.0 m/s |
| mean air pressure at 0.2 s | −1.8 to +7.8 Pa |

The water is at rest in every realisation. The air is not quite: in each run a few single particles beside the interface or in a lid corner are expelled at 0.3–2 m/s for a few milliseconds, from local pressures of 100–220 Pa. Their kinetic energy is negligible, and they disturb neither the water nor the interface. With the constant atmospheric background the water itself jittered at 0.07–0.19 m/s, from the washboard.

`SPH_REINIT_EVERY=20` (the Shepard filter, C53 fixed) keeps the hydrostatic field. Without a guard against incomplete supports it compressed the surface rows: the water sank 61 µm in 0.2 s, the error grew to 11 Pa RMS and the air pressure fell 100 Pa. The patch adds the guard, so a particle whose liquid support sums below 0.995 keeps its density. With it the filtered run matches the unfiltered ones: error ≤ 4.9 Pa RMS after 0.1 s, the water within a 7 µm band, air ≤ 0.04 m/s.

### 5.5 V17 — barometer

The deck is a closed quasi-2-D tank (four particles deep) with 145 mm of water under air, and an inverted tube full of water to its cap, 0.300 m above the pool. With p_vap = −2 kPa (`SPH_MP_OPEN=0`) the column top starts at −2943 Pa. It has to cavitate and fall until p_air − ρgh = p_vap. In the closed tank the model gives:

- column drop 14.7 mm;
- vapour 16 mL;
- p_air 772 Pa.

| background | column drop at 0.49 s | vapour at 0.45 s | p_air |
|---|---|---|---|
| constant p_atm | 1.0–1.3 mm | 0.4 mL | 27–39 Pa |
| per particle, 10 kPa floor | 6.1 mm | 5.4 mL | 242 Pa |
| **per particle, 5 kPa floor (default)** | **9.7 mm** | **9.1 mL** | **399 Pa** |
| constant 5 kPa | 10.8 mm | 9.9 mL | 440 Pa |
| constant 2.5 kPa | 15.1 mm (still falling) | 12.2 mL | 594 Pa |
| model | 14.7 mm | 16 mL | 772 Pa |

Vapour forms where it should: the top at p_vap, up to α_max. The column settles where the residual wall lock balances it (L6). This is the most demanding case for the lock: a slow column in a slab only four particles deep, every one of which touches a wall. Docs §10.4 reported a hanging column and blamed the equilibrium model class. With the lock reduced, the same equilibrium model lets the column fall.

### 5.6 V18 — checkpoint and determinism

On the barometer deck (vapour and transport velocity active), compare:

- two fresh runs, 4000 steps each;
- a run checkpointed at step 2000 and resumed to 4000.

Every fluid row (x, y, z, p) is bit-identical at every 500-step frame, including 500, 1000 and 1500 steps after the resume. α and the transport-velocity shift are in the checkpoint (flag 128). Only the walls' diagnostic contact pressure differs, 1,100–5,200 rows at relative 10⁻⁵–10⁻⁴, and as much between two fresh runs: it is an atomicAdd sum whose order varies between any two runs.

### 5.7 V19 — dam break

This is the case of `cases/dambreak_2p`:

- a 0.20 × 0.40 m water column in a closed 0.60 m tank of air, 7 particles deep;
- hydrostatic initial density;
- `SPH_REINIT_EVERY=0`;
- run to 0.8 s here (the README ran to 1.0 s).

Fronts are in m, from the case's `analyze.py`, which bins them at 5 mm. The columns are:

- **committed:** the README's two-phase run, which used the single-phase pass 1 (C46);
- **p_atm:** this model with a constant atmospheric background (§4), stopped at 0.4 s;
- **final:** this model as patched.

| t (s) | single-phase | committed | p_atm | final |
|---|---|---|---|---|
| 0.10 | 0.278 | 0.273 | 0.242 | 0.273 |
| 0.15 | 0.343 | — | 0.273 | 0.338 |
| 0.20 | 0.412 | 0.412 | 0.302 | 0.412 |
| 0.25 | 0.497 | — | 0.333 | 0.487 |
| 0.30 | 0.573 | 0.552 | 0.352 | 0.552 |
| reaches the wall | 0.315 s | by 0.34 s | not by 0.4 s | 0.325 s |

- **Front.**
  - Over 0.03–0.34 s the two-phase front is 0.85 % behind the single-phase one on average, and 3.8 % at most. The README had 5.7 %.
  - Both runs pass x = 0.288 m, the Z = 1.44 station of Martin & Moyce (1952), at 0.115 s: T = 1.14 against their 1.19.
  - The committed run has the same fronts to the bin, although its gas pairs used the single-phase pass 1. The air is 0.4 % of the mass, so the front does not test the air model.
  - The constant atmospheric background held the front back by 23 % on average (§4).
- **Impact.**
  - From 0.30 to 0.50 s the single-phase run has spikes of up to 16.3 kPa in single particles, above 5 kPa in 22 of 41 frames.
  - The two-phase maximum stays at 1.8–4.0 kPa; the hydrostatic ρgH is 3.9 kPa. The README saw the same: 5.8–20.8 against 2.2–4.2 kPa.
  - The 99th percentile is the same in both runs, 1.6–2.3 kPa. So the air changes only the few particles that strike the wall.
- **Air.**
  - The gas volume changes by +0.05 % in 0.7 s, from 9.591 to 9.596 L. The README had +2.5 %.
  - Single gas particles range from −1.7 to +1.5 kPa.
  - Within 3 cm of the floor, the air falls from 3,318 particles to 258 by 0.8 s (README: 239 at 1.0 s).
  - Those 258 are not entrained bubbles. 256 of them started on the floor to the right of the column, and the water ran over them. They lie in the first two rows by the floor, under up to 0.13 m of water at its hydrostatic pressure: the highest air pressures, 1.1–1.5 kPa, are there. They move 0.4 mm in 0.1 s. Buoyancy would lift a free bubble; a film one or two rows thick is held by the residual wall lock (L6).
- **Walls.** No water or air particle crosses the fluid-side plane of a wall in 0.8 s (`analyze.py`'s `water_out` and `gas_out` stay 0). In the committed run the air drilled into the wall lattice from 0.25 s and the water followed from 0.37 s (README §3.1): 119 water particles by 0.5 s and 377 by 1.0 s, with 317 + 70 gas particles. The fixes that bear on this are the gas ghost in the gas's own phase (C54) and the solved gas–wall pairs (C46); which one stops it was not separated.
- **Cost.** 2.22 ms/step against 0.62 for the single-phase run: 3.6 times, for 4.4 times the particles. The README measured 6.15 ms/step for the committed model, and 0.66 single-phase.

### 5.8 V20 — pump_v6

This is the pump note's case: the pump_v6 deck (`input.sphbin`) with 205,476 water particles and 303,741 wall and rotor particles. The rotor turns at 70 rad/s after a 0.2 s ramp. The four runs below differ in the air and in how a void in the water is read (L7). The closed decks come from `pump3p_from_deck.py`.

| run | deck | air | p_vap | `SPH_MP_OPEN` | length |
|---|---|---|---|---|---|
| open tanks | `input.sphbin`, as it is | none | −98,986 Pa (20 °C) | 1 | 0.6 s |
| open tanks, hot | the same | none | −10 kPa (97 °C) | 1 | 1 s |
| closed air | `--primed --tanks --lid` | 237,333 particles (29.7 L) over both pools and in the return pipe, closed by walls | −98,986 Pa | 0 | 0.6 s |
| closed air, air in the loop | `--tanks --lid` | the same, plus 38,432 particles that fill the suction line, the pump and the riser | −98,986 Pa | 0 | 0.5 s |

The benchmark is the pump note's "fix, ramped" run: the single-phase solver with that note's vacuum model (`SPH_CAV`). Its air is empty space, and boxes mark where a void is atmosphere.

From `pumpstat.py`, `pumpmp.py` and the `[rotor]` and `[phase]` lines. The "impeller region" count includes the particles that the deck puts inside the walls (pump note C36), as in the pump note. Every other count leaves them out. "On p_vap" is liquid within 100 Pa of p_vap. The torque is the mean over the 0.1 s before t. The last frames are at 0.58 s and 0.98 s.

| run | t (s) | impeller region | eye p10 / p50 (kPa) | lower pool (L) | torque (N·m) | liquid on p_vap: free / in-wall | vapour (mL) | out of the box |
|---|---|---|---|---|---|---|---|---|
| SPH_CAV, pump note | 0.50 | 84 % | −19.3 / −15.9 | −0.40 | −17.7 | — | 0.5 | 0 |
| SPH_CAV, pump note | 0.98 | 83 % | −16.9 / −14.8 | −0.93 | −17.3 | — | 0.5 | 7 |
| closed air | 0.20 | 92 % | −23.1 / −21.3 | −0.05 | −15.6 | 1 / 4 | 0.2 | 0 |
| closed air | 0.40 | 88 % | −23.3 / −21.0 | −0.29 | −18.6 | 12 / 2 | 0.6 | 1 |
| closed air | 0.50 | 87 % | −20.0 / −17.3 | −0.40 | −19.5 | 53 / 4 | 1.7 | 1 |
| open tanks | 0.20 | 86 % | −1.2 / 0.2 | +0.01 | −13.2 | 2 / 25 | 2.5 | 0 |
| open tanks | 0.40 | 64 % | −0.5 / 0.2 | −0.02 | −12.2 | 41 / 43 | 6.5 | 5 |
| open tanks | 0.50 | 57 % | −0.8 / 0.0 | −0.04 | −11.7 | 46 / 48 | 7.6 | 9 |
| open tanks, hot | 0.20 | 86 % | −1.4 / 0.0 | 0.00 | −13.6 | 132 / 43 | 17.4 | 0 |
| open tanks, hot | 0.50 | 57 % | −0.8 / 0.1 | −0.05 | −11.4 | 147 / 79 | 18.3 | 9 |
| open tanks, hot | 0.80 | 45 % | 0.0 / 0.5 | −0.10 | −8.7 | 341 / 90 | 31.3 | 34 |

The SPH_CAV vapour is its `[cav]` count: 4 enclosed empty voxels of the deck, present from t = 0 (pump note §4.1).

![Fig. 1](multiphase/pump_mp.png)

*Fig. 1. Liquid in the pump (casing, volute and discharge bend), eye pressure, and water drawn from the lower pool, for the four runs. In-wall particles (C36) are left out.*

**Closed air holds the prime, as the vacuum model did, with nothing marked by hand.**

- **The comparison at 0.5 s.** The impeller region holds 87 % (benchmark 84 %), and the eye's median is −17.3 kPa (−15.9). The lower pool has given 0.40 L (0.40), and the torque is −19.5 N·m (−17.7).
- **Flow.** From 0.2 to 0.58 s the lower pool feeds the pump at 1.16 L/s (1.0–1.1).
- **The eye.** It keeps 89 % of its particles. After the spin-up its median swings between −11 and −25 kPa from frame to frame, −19.7 kPa on average. That is far above p_vap: none of its water reaches the vapour pressure.
- **Vapour.** In the water it forms only in the blade passages and the volute, where up to 44 particles touch p_vap at a time. At 0.6 s the final checkpoint holds 0.20 mL of vapour in the water, all of it in the impeller region (15 particles above α = 0.01; `ckvapour.py`).
- **Water that goes into a wall goes to p_vap, and holds most of the vapour.**
  - As in the pump note (C37), water enters the casing walls. At 0.6 s, 36 particles of the water have fewer than 10 fluid particles within 3 dx, where 99 % of the water has 42 or more: 29 in or behind the casing back wall near the top of the volute, 4 in the volute tongue, and 3 that went through the volute's outer wall, one of them now out of the box.
  - Inside or behind a wall, a particle's support is almost empty, and with `SPH_MP_OPEN=0` the model reads that as vapour (L7).
  - So the table's free count and vapour volume include them: 3 of the 12 free particles at 0.40 s, and 9 of the 53 at 0.50 s. Of the checkpoint's 1.22 mL of vapour, 0.94 mL is in those 36 particles and 0.08 mL in the deck's in-wall water (C36).
- **The air.** It stays at the atmosphere: the 1st and 99th percentiles of its pressure stay within −0.43 and +0.51 kPa, and its volume goes from 29.67 to 29.64 L.
- **What decides a void.** In the benchmark, five boxes said where a void is atmosphere. Here the atmosphere is the air, and every void in the water is vapour.

**Open tanks lose the prime, at either vapour pressure (L7).**

- **The eye empties.** It holds 1,518 particles at t = 0 and 930 at 0.58 s (899 hot), and its median pressure never falls below −1.3 kPa. The impeller region falls to 53 % by 0.58 s (52 % hot) and to 39 % by 0.98 s.
- **No flow.** The lower pool gives 0.06 L by 0.58 s. What the upper pool gains (0.93 L) is the pump and the riser draining.
- **This is HEAD's failure in the pump note** (impeller region 43 % at 0.5 s). A void that opens in the eye is taken for atmosphere, because the water there is far above p_vap + dp.
- **At −10 kPa the blades cavitate during the spin-up:** 132 particles on p_vap and 17 mL of vapour at 0.2 s. Later, most of the vapour is spray in the open upper tank: the rule takes it for vapour once it falls below p_vap + dp = −5 kPa (341 particles at 0.8 s).

**Air in the loop: the three phases run together, and the pump does not prime in 0.5 s.**

Here the suction line, the pump and the riser start full of air, and the water has to displace it. From `pumpmp.py` and the `[rotor]` print nearest each time; volumes in litres:

| t (s) | water in the suction pipe / riser / pump | water in the eye and impeller region | air in the pump, median p (kPa) | lower / upper pool | torque (N·m) |
|---|---|---|---|---|---|
| 0.10 | 0.016 / 0.018 / 0 | 0 | 0.04 | −0.02 / −0.02 | −0.03 |
| 0.22 | 0.076 / 0.053 / 0 | 0 | 1.14 | −0.08 / −0.05 | −0.08 |
| 0.34 | 0.102 / 0.034 / 0.012 | 0 | 0.71 | −0.10 / −0.05 | −0.09 |
| 0.48 | 0.145 / 0.026 / 0.031 | 0 | 0.27 | −0.15 / −0.06 | −0.09 |

- **The water comes from both pools.** The lower pool runs into the suction pipe, a third of its 0.41 L by 0.48 s. The upper pool runs down the riser.
- **The air between them is caught and compressed,** to a median of 1.2 kPa at 0.25 s; then it eases as some leaves.
- **The impeller turns in air.** No water reaches the eye or the impeller by 0.5 s. The torque is −0.02 to −0.09 N·m, against −19 N·m in water.
- **No vapour forms.** The air volume holds at 34.44–34.49 L, and 7 air particles cross a wall (2 of them born inside one).
- **What this run shows.** To prime, the air in the casing has to leave as bubbles, up the riser or back through the suction pipe. That takes longer than 0.5 s. So the run shows the three phases together at full rotor speed, not the priming.

**The deck's walls (pump note C34, C36).**

- **The leak.** The first closed run, before `--lid` filled the walls' one-site holes, lost air through the return pipe's wall: 244 particles by 0.58 s.
  - They left from 0.38 s on, when the discharge first splashed the junction with the upper tank.
  - The 45° pipe's voxelised wall has diagonal one-site gaps, which open to the outside at its top. The air crossed the two wall layers inside them.
  - With the holes filled, 2 particles left the box by 0.58 s: one born in the wall at the suction bend's junction with the front cap (pump note C34, C36), and one through the volute's outer wall (C37).
- **The in-wall water.** The holes also exposed the water that the deck puts inside the walls.
  - In the first closed run, 101–155 of those particles sat on p_vap and carried most of the vapour: 11 mL at 0.5 s, against 1.7 mL with the holes filled.
  - 20 of them dropped out of the walls by 0.58 s.
- **The flow was not affected.** The rest of the first closed run (impeller region, eye, flow, torque) was within a few percent of the rerun.

**Cost.** 7.59 ms/step for the closed deck, against 1.99 with open tanks (P31). The air is 54 % of the fluid particles.

---

## 6. Running the pump with the multi-phase model

Give the deck explicit air, closed by walls, and run with `SPH_MP_OPEN=0` (L7, L11). From the repository root, with the solver built as in §8:

```bash
M=review/Claude/multiphase
python3 $M/pump3p_from_deck.py input.sphbin work/pump_closed.sphbin --primed --tanks --lid
mkdir -p work/closed && cd work/closed
export SPH_PHASE3=1 SPH_MP_OPEN=0 SPH_WALL_BC=adami SPH_OUT_F32=1
export SPH_ROTOR=0.02,0.20,-0.36,0,1,0,70 SPH_ROTOR_TAG=-3 SPH_ROTOR_RAMP=0.2
export SPH_PHASE_REPORT=10000                  # [phase] every 0.05 s
export SPH_MAXSTEP=120000 SPH_OUTCADENCE=4000  # 0.6 s, a frame every 0.02 s
../../sph_mp ../pump_closed.sphbin --fp32 > run.log
python3 ../../$M/pumpmp.py ../pump_closed.sphbin . -98986 --every 5
```

- **The deck.** `--tanks` puts air over both pools and in the dry bore of the return pipe. `--lid` closes the lower tank and the gap in the upper tank's wall, and fills the walls' one-site holes (6,671 sites, half of them in the return pipe's wall). Without `--primed`, the dry part of the loop holds air too.
- **The vapour pressure.** The default is water at 20 °C (−98,986 Pa gauge). The −10 kPa of docs §10 is water near 97 °C. The primed pump's eye runs at a median of about −20 kPa (V20), so at −10 kPa it would cavitate; that run was not made. With open tanks at −10 kPa the blades cavitate during the spin-up.
- **Open tanks.** The pump_v6 deck itself (`input.sphbin`, open tanks) also runs, with the default `SPH_MP_OPEN=1`. Its voids are then classified by rule (L7), and the pump loses its prime as HEAD's did, at either vapour pressure (V20). Use it only for flows in which the water does not carry tension.
- **Leave alone:**
  - `SPH_MP_PB`, `SPH_TVF` and `SPH_REINIT_EVERY` (0) at their defaults;
  - `SPH_C_GAS` unset (the linear gas EOS is for comparison with R20, not for the pump).
- **Refused combinations.** The model refuses `SPH_RANKS` (single GPU only), `SPH_CAV`, `SPH_WALL_BC=dbp` and `SPH_LITERALFLUID`.
- **Cost.** 7.6 ms/step for the 442,809 fluid particles, against 1.99 with open tanks and 1.53 single-phase (P31). One second of pump time is 200,000 steps, 25 minutes on the 4090. The air is more than half of the particles. Ceilings closer to the pools would cut most of it, as long as the water never reaches them.
- **The deck's in-wall water (pump note C36).** The 5,460 fluid sites the generator puts inside the walls are still there. Next to a hole in the wall they fall to the vapour pressure: up to 155 at a time in the first closed run, with most of its `[phase]` vapour volume. With `--lid`'s hole fill, 2–4 do. `pumpmp.py` counts them apart (`n_vapw`). The generator fix of the pump note removes them.
- **Water that goes into the walls (pump note C37)** falls to p_vap too: inside or behind a wall its support is almost empty, and `SPH_MP_OPEN=0` reads that as vapour. `pumpmp.py` counts it with the free water, and the `[phase]` vapour volume includes it: in the closed run it holds most of that volume. At a checkpoint, `ckvapour.py` puts it apart (V20).

## 7. Limits and next steps

### L6 — The tension control still locks slow flow to the walls, at a twentieth of the strength (Medium)

The floor p_f = 5 kPa is the regularising pressure the gas needs (§4.2). It leaves a washboard of 2 p_f |E| = 0.4–0.55 kPa/m in the first two rows by a wall: 4–6 % of water's hydrostatic gradient.

- **Barometer:** the column stops at 9.7 of 14.7 mm.
- **Dam break:** the front is as single-phase.
- **Deep tension:** where the liquid is in deep tension (the eye, with the physical p_vap = −99 kPa), the background is p_f − p_i and the full lock returns locally, about 10 kPa/m. There the flow is fast.

The source is the discrete wall: E of a fluid row is not zero out of register. A smoother wall would remove it, for example wall particles at dx/2, or the wall's part of E replaced by the integral over a continuous wall. That is a change to the wall model, not to the multi-phase one.

### L7 — Whether a void in the water is air or vapour is a rule (Medium for the pump)

A liquid particle with a truncated support decides from its own state:

- **vapour** if it carries vapour, or if p < p_vap + dp;
- **the atmosphere** otherwise (the single-phase free surface, p ≥ 0).

`SPH_MP_OPEN=0` makes every void vapour. An open-tank deck needs the rule: a void that opens inside the pump before the water there reaches p_vap + dp is taken for atmosphere. That is the "air from nowhere" of HEAD's p ≥ 0 clamp (vacuum note C24), now bounded by dp = 49.5 kPa for water.

On pump_v6 that is what happens (V20). With open tanks the eye loses 39 % of its particles in 0.6 s, its median pressure never falls below −1.3 kPa, and the impeller region drains to 53 %. That holds for both the physical p_vap and −10 kPa.

The clean form puts air over every free liquid surface, closes the air with walls (L11), and runs with `SPH_MP_OPEN=0`. For pump_v6 that is `pump3p_from_deck.py --primed --tanks --lid` (V20). Docs §0 says thin head spaces suffice; with an open top they do not (L11). The cost: water that leaks into a wall (pump note C37) also finds a void there and goes to p_vap, so the vapour volume counts it (V20).

### L8 — Cavities larger than α_max are voids (Low)

A particle holds at most α_max = 0.5 of vapour. A cavity that needs more opens between particles, as a void completed at p_vap. Its volume is not in the `[phase]` vapour count (Σ α V), and no mass transfer is modelled across it. Particles around it stay on the vapour pressure until it closes. `SPH_ALPHA_MAX` (at most 0.95) moves that threshold.

### L9 — The air springs are soft (Low)

The piston's water settles 13 % lower than Boyle's law gives, and oscillates 13 % slower. The gas rows against walls and the interface read 30–50 Pa below the bulk, and the interface bends. Closed air volumes in the pump respond up to that much too softly.

### L10 — Diagnostics and scope (Low)

- **Torque and wall pressure:** the rotor torque and the wall contact pressure come from the pair forces. The tension term and the void completion act on the fluid only, with no reaction on the walls or the rotor. For p > p_f they are zero; below, their mean over a lattice period is small but not zero.
- **Result files:** they carry x, y, z and p only. Vapour shows in the pressure (p_vap) and in the `[phase]` totals, not per particle.
- **Single GPU:** the D1 driver does not carry the multi-phase state, and `SPH_PHASE3` refuses `SPH_RANKS`.

### L11 — An air layer must not border a void (Medium for the pump)

The completion of §3.6 treats a gas particle's missing neighbours as the atmosphere at p = 0. That holds a small or brief void: an isolated particle, the edge of a jet, a gap beside an off-lattice wall. It does not hold the free surface of an air layer.

Per unit mass, a pressure of a few pascals is 30 g for air, while the layer's own weight is 0.06 Pa per row. So nothing holds the surface rows against acoustic noise. With the density floor at the truncated rows (§3.2), compressions push the rows out and nothing pulls them back. With continuity densities there instead, the rows can hold tension, but then they go tensile-unstable.

The test is the rest deck with its lid removed. The air's top rose in 0.08 s by:

| variant | rise |
|---|---|
| the model (floor at the truncated rows) | 75 mm |
| the model, transport velocity off | 304 mm |
| the model, background off | 105 mm |
| the model, both off | 307 mm |
| continuity densities at the truncated rows | 261 mm |
| the same, transport velocity off | 480 mm |
| the same, background off | 13 mm |
| the same, both off | 447 mm |

On the pump deck with air over both tanks, the head space of the open lower tank lifted off the water within 0.1 s. The one near-stable variant (continuity, no background) is the committed gauge form, which draws air into water under tension (§4.2). A background that is switched off within a band around the atmosphere might combine the two; that is not tried here.

The rule for now: close every gas region with walls. An open tank becomes a closed one with a large head space.

For pump_v6, two converter options do this:

- `pump3p_from_deck.py --lid` closes the lower tank and the gap above the return pipe in the upper tank (pump note C34). It also fills the one-site holes in the static walls: without that, the air leaked out through the return pipe's wall (V20).
- `--tanks` fills the dry return pipe with air.

The two head spaces and the pipe are then one closed air volume of 29.7 L. Pumping water from one tank to the other does not change its volume. A pressure (open) boundary for the gas would be the general fix.

### Next steps

1. **The pump with closed air and `SPH_MP_OPEN=0` (§6, V20) for the 30 s of the pump note**, after that note's generator fixes C33–C38. Its walls need no holes and no water inside them. At 7.6 ms/step, 30 s is about 13 hours on the 4090; lower ceilings over the pools would cut that.
2. **α as a fifth result field.** The writer and `tools/sph2vtp.py` both need it.
3. **The documentation (M13).**
4. **L6, if slow flows along walls matter:** a smoother wall representation.

---

## 8. Reproduction

Every block runs from the repository root and writes under `work/`. Build into the root (CMakeLists.txt carries MSVC-only flags):

```bash
(cd cuda/src && nvcc -ccbin g++-11 -O3 -std=c++17 --fmad=true -arch=sm_89 -DSPH_HSML=0.005 -DSPH_DT=5e-6 \
                     -I. sph_kernels.cu sph_host.cu -o ../../sph_mp)
```

Piston, rest and barometer (V15–V17):

```bash
M=review/Claude/multiphase
python3 $M/make_cases.py . work                      # piston, rest, baro (.sphbin + .json)
COMMON="SPH_PHASE3=1 SPH_WALL_BC=adami SPH_SOLDBOX=off SPH_OUT_F32=1 SPH_STEPTIME=1"
mkdir -p work/piston work/rest work/baro
(cd work/piston && env $COMMON SPH_MAXSTEP=40000 SPH_OUTCADENCE=200 ../../sph_mp ../piston.sphbin --fp32 > run.log)
(cd work/rest   && env $COMMON SPH_MAXSTEP=40000 SPH_OUTCADENCE=200 ../../sph_mp ../rest.sphbin --fp32 > run.log)
(cd work/baro   && env $COMMON SPH_P_VAP=-2000 SPH_MP_OPEN=0 SPH_MAXSTEP=100000 SPH_OUTCADENCE=400 \
                      ../../sph_mp ../baro.sphbin --fp32 > run.log)
python3 $M/piston.py work/piston.sphbin work/piston 200
python3 $M/rest.py   work/rest.sphbin   work/rest 0.0625 200   # one of the four realisations
python3 $M/baro.py   work/baro.sphbin   work/baro -2000 400
```

Dam break (V19): the case's own deck and hydrostatic initialiser (`cases/dambreak_2p`, README §4), two-phase and single-phase:

```bash
for c in 2p 1p; do
  python3 tools/geom2deck.py cases/dambreak_$c/case.json --sphbin work/dam$c.sphbin --hsml 0.005 --dt 5e-6
  python3 cases/dambreak_2p/init_hydrostatic.py --deck work/dam$c.sphbin --out work/dam${c}_hydro.sphbin \
          --level 0.40 --c 48
done
DAM="SPH_WALL_BC=adami SPH_REINIT_EVERY=0 SPH_MAXSTEP=160000 SPH_OUTCADENCE=1000 SPH_OUT_F32=1"
mkdir -p work/dam2p work/dam1p
(cd work/dam2p && env $DAM SPH_PHASE3=1 SPH_PHASE_REPORT=20000 ../../sph_mp ../dam2p_hydro.sphbin --fp32 > run.log)
(cd work/dam1p && env $DAM ../../sph_mp ../dam1p_hydro.sphbin --fp32 > run.log)
for c in 2p 1p; do
  python3 cases/dambreak_2p/analyze.py --deck work/dam${c}_hydro.sphbin --dir work/dam$c --out work/dam$c/metrics.csv
done
```

Pump (V20), from the pump_v6 deck `input.sphbin` in the root (gitignored; md5 `38f8e803993e319bd314965d290a68da`, as in the pump note). §6 explains the settings; the `[rotor]` and `[phase]` lines of each `run.log` give the torque and the vapour volume.

```bash
M=review/Claude/multiphase; P=input.sphbin
python3 $M/pump3p_from_deck.py $P work/pump_closed.sphbin --primed --tanks --lid    # closed air
python3 $M/pump3p_from_deck.py $P work/pump3p_closed.sphbin --tanks --lid          # closed air, air in the loop
PUMP="SPH_PHASE3=1 SPH_WALL_BC=adami SPH_OUT_F32=1 SPH_STEPTIME=1 SPH_PHASE_REPORT=10000 SPH_OUTCADENCE=4000"
ROT="SPH_ROTOR=0.02,0.20,-0.36,0,1,0,70 SPH_ROTOR_TAG=-3 SPH_ROTOR_RAMP=0.2"
mkdir -p work/closed work/aircl work/open work/pv10 work/fig
(cd work/closed && env $PUMP $ROT SPH_MP_OPEN=0 SPH_MAXSTEP=120000 SPH_CKPT=final.ckpt \
                       ../../sph_mp ../pump_closed.sphbin --fp32 > run.log)
(cd work/aircl  && env $PUMP $ROT SPH_MP_OPEN=0 SPH_MAXSTEP=100000 SPH_CKPT=final.ckpt \
                       ../../sph_mp ../pump3p_closed.sphbin --fp32 > run.log)
(cd work/open   && env $PUMP $ROT SPH_MAXSTEP=120000 ../../sph_mp ../../$P --fp32 > run.log)
(cd work/pv10   && env $PUMP $ROT SPH_P_VAP=-10000 SPH_MAXSTEP=200000 ../../sph_mp ../../$P --fp32 > run.log)
for r in closed:work/pump_closed.sphbin:-98986 aircl:work/pump3p_closed.sphbin:-98986 \
         open:$P:-98986 pv10:$P:-10000; do
  IFS=: read n deck pv <<< "$r"
  python3 $M/pumpmp.py $deck work/$n $pv --csv work/fig/${n}_mp.csv            # liquid, vapour, air by region
  python3 review/Claude/pump/pumpstat.py work/$n --csv work/fig/${n}_stat.csv    # volumes, eye pressure
done
python3 $M/figure_mp.py work/fig work/fig/pump_mp.png                           # Fig. 1
python3 $M/ckvapour.py work/pump_closed.sphbin work/closed/final.ckpt            # vapour at 0.6 s by region
```

| script | what it does |
|---|---|
| `make_cases.py` | writes the piston, rest and barometer decks through `tools/geom2deck.py` |
| `piston.py` | water drop, air-layer pressures, gas in the water and period against Boyle's law |
| `rest.py` | interface position, mixing, hydrostatic error by row, phase speeds |
| `baro.py` | column drop, vapour, air pressure against the closed-tank model |
| `pump3p_from_deck.py` | pump_v6 deck → three-phase decks: air in the loop, or the loop primed (`--primed`); air over both tanks and in the return pipe (`--tanks`); the lower tank, the upper tank's wall gap and the one-site holes in the static walls closed (`--lid`) |
| `pumpmp.py` | per frame: liquid volumes by region, liquid on the vapour pressure by region, air by region, air pressure percentiles; the deck's in-wall particles (pump note C36) counted apart |
| `figure_mp.py` | the V20 figure from `pumpstat.py` and `pumpmp.py` CSVs |
| `ckvapour.py` | the vapour volume by region from a checkpoint's α (L10); the deck's in-wall water (C36) and the liquid that has gone into or through a wall (pump note C37) apart |
| `surf_check.py` | the truncation test of §3.6 on perturbed lattices |
