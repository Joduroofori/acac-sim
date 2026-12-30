# ACAC-SIM Equation Reference

Every equation listed here is implemented in the source file named next to it. Internal units: m, s, C in
mg/L (= g/m³), q in mg/g, ρ_b in g/L, so ρ_b·q is in mg/L and every term of the column balance is in
mg L⁻¹ s⁻¹. Closed-form breakthrough models use laboratory units (min, L, mg, g, cm).

## 1. Geometry and flow (`models/column_geometry.py`)

| Quantity | Equation | Units |
|---|---|---|
| Cross-sectional area | A = πD²/4 | m² |
| Bed volume | V_b = A·H | m³ |
| Carbon mass | m_c = ρ_b·V_b | g (ρ_b in g/L, V_b in L) |
| Empty bed contact time | EBCT = V_b/Q | s |
| Superficial velocity | u_s = Q/A | m/s |
| Interstitial velocity | u_i = u_s/ε | m/s |
| Nominal liquid residence time | t_r = εV_b/Q | s |

Density definitions: skeletal ρ_s (solid only) > particle/envelope ρ_p (includes internal pores) > bulk
ρ_b = (1 − ε)ρ_p (includes inter-particle voids). EBCT uses the empty bed volume; t_r is the ideal mean time of
liquid in the voids for a fully wetted bed with no stagnant volume and differs from a measured residence-time
distribution.

## 2. Hydraulics (`models/fluid_dynamics.py`)

**Ergun equation** (Ergun, 1952), with equivalent diameter d_e = φ·d_p for non-spherical particles:

ΔP/L = 150 μ(1−ε)² u_s / (ε³ d_e²) + 1.75 ρ(1−ε) u_s² / (ε³ d_e)      [Pa/m]

Assumptions: rigid randomly packed uniform particles, Newtonian incompressible fluid, uniform porosity, no wall
effects (D/d_p > ~10), clean bed. Excludes hydrostatic head. Real beds can show higher losses (fines, fouling,
compaction, wall effects, air binding).

**Reynolds numbers** (both reported, neither is a pipe Reynolds number):
* particle Reynolds number Re_p = ρ u_s d_p / μ
* Ergun modified Reynolds number Re_E = ρ u_s φ d_p / [μ(1−ε)]; viscous regime for Re_E < ~10.

**Water properties**: density from Kell (1975); viscosity from the Vogel-type equation
μ = 0.02939 mPa·s · exp[507.88 / (T − 149.3 K)] (checked against 0.890 mPa·s at 25 °C and 1.002 mPa·s at 20 °C in the tests).

**Axial dispersion** (Chung & Wen, 1968): ε D_L ρ/μ = Re_p / (0.20 + 0.011 Re_p^0.48), D_L interstitial [m²/s].
Alternatives: user-specified bed Peclet number Pe = u_i H / D_L, or user-specified D_L.

## 3. Equilibrium (`models/adsorption_equilibrium.py`)

| Model | Equation | Parameters |
|---|---|---|
| Langmuir | q* = q_max K_L C/(1 + K_L C) | q_max [mg/g], K_L [L/mg] |
| Freundlich | q* = K_F C^(1/n) | K_F [(mg/g)(L/mg)^(1/n)], n [–] |
| Linear | q* = K_d C | K_d [L/g] |

Langmuir separation factor R_L = 1/(1 + K_L C₀); 0 < R_L < 1 favourable. Freundlich is empirical with no finite
saturation capacity. In the column model only, Freundlich is replaced by the chord q*(C_lin)·C/C_lin below
C_lin = 10⁻³·C₀ to remove the infinite slope at C = 0 (numerical regularisation, reported in the run info).

## 4. Kinetics (`models/adsorption_kinetics.py`)

Linear driving force: ∂q/∂t = k_LDF (q* − q), k_LDF [1/s]. Optional estimate (only with a user-supplied effective
diffusivity D_e): k_LDF ≈ 15 D_e / R_p² (Glueckauf, 1955). Batch-only empirical models:
pseudo-first-order q_t = q_e(1 − e^(−k₁t)); pseudo-second-order q_t = k₂q_e²t/(1 + k₂q_e t). Their constants are not
column transport coefficients.

## 5. One-dimensional column model (`models/transport_pde.py`)

ε ∂C/∂t + ρ_b ∂q/∂t = D_ax ∂²C/∂z² − u_s ∂C/∂z,        ∂q/∂t = k_LDF (q*(C) − q)

**Dispersion convention**: the balance is per unit total bed volume with the superficial velocity, so the
dispersive flux per unit total cross-section is −εD_L ∂C/∂z and D_ax = ε·D_L. Dividing by ε gives the
interstitial form ∂C/∂t + (ρ_b/ε)∂q/∂t = D_L ∂²C/∂z² − u_i ∂C/∂z. Pe = u_iH/D_L = u_sH/D_ax.

**Unit check**: ε∂C/∂t [mg L⁻¹ s⁻¹]; ρ_b∂q/∂t [g L⁻¹ · mg g⁻¹ s⁻¹ = mg L⁻¹ s⁻¹]; D_ax∂²C/∂z² [m² s⁻¹ · mg L⁻¹ m⁻²];
u_s∂C/∂z [m s⁻¹ · mg L⁻¹ m⁻¹]. All consistent.

**Initial conditions**: C(z,0) = C_init (default 0), q(z,0) = f·q*(C₀) (default f = 0, clean bed).

**Boundary conditions** (Danckwerts, 1953), z measured from the inlet along the flow:
inlet u_s C₀ = u_s C(0⁺) − D_ax ∂C/∂z|₀₊ (total flux = feed flux); outlet ∂C/∂z|_H = 0. The physical flow direction
(up/down) affects only the drawing; gravity/density effects are neglected.

**Discretisation**: N finite-volume cells; face flux F = u_s C_face − D_ax (C_j − C_{j−1})/Δz; F₀ = u_s C₀ (inlet,
exact Danckwerts), F_N = u_s C_N (outlet). Advective face values: first-order upwind or van Leer TVD
reconstruction C_face = C_{j−1} + ½·2ab/(a+b) (for ab > 0, else 0), a = C_{j−1} − C_{j−2}, b = C_j − C_{j−1}
(van Leer, 1974). Integration: SciPy `solve_ivp` (BDF, Radau with Jacobian sparsity, or LSODA). The cumulative
outlet mass is an additional ODE state used for an independent mass-balance check.

**Analytical benchmark** (verification only): van Genuchten & Alves (1982), third-type inlet, semi-infinite
domain, linear equilibrium with R = 1 + ρ_bK_d/ε.

## 6. Closed-form breakthrough models (`models/breakthrough.py`)

| Model | Equation | Units |
|---|---|---|
| Thomas (1944) | C/C₀ = 1/(1 + exp[k_Th(q₀m/Q − C₀t)]) | k_Th L mg⁻¹ min⁻¹, q₀ mg/g, m g, Q L/min, C₀ mg/L, t min |
| Yoon–Nelson (1984) | C/C₀ = 1/(1 + exp[k_YN(τ − t)]) | k_YN min⁻¹, τ min |
| Adams–Bohart (1920) | C/C₀ = exp(k_AB C₀ t − k_AB N₀ Z/u_s) | k_AB L mg⁻¹ min⁻¹, N₀ mg/L bed, Z cm, u_s cm/min |

Exponent arguments are dimensionless in these units. Equivalences: k_YN = k_Th C₀, τ = q₀m/(C₀Q); Adams–Bohart is the
C ≪ C₀ limit of the same logistic form (N₀ = ρ_b q₀). Adams–Bohart is shown and fitted only for C/C₀ ≤ a
user-set limit (default 0.15).

## 7. Performance (`simulations/simulation_engine.py`)

* Instantaneous removal η(t) = (C₀ − C_out)/C₀ × 100 %
* Net removal from the stream M_ads(t) = Q ∫₀ᵗ (C₀ − C_out) dτ [mg] (includes liquid hold-up)
* Cumulative removal = M_ads/(Q C₀ t) × 100 %
* Dynamic capacity q_dyn = M_ads(t_b)/m_c at the stated criterion
* Stoichiometric time t_st = (εV_bC₀ + m_c q*(C₀))/(QC₀) = ∫₀^∞(1 − C/C₀)dt
* Bed utilisation U_b = solid inventory at t_b / (m_c q*(C₀)) × 100 %
* Length of unused bed LUB = H(1 − t_b/t_st); treated volume V = Q t_b

## 8. Statistics (`simulations/parameter_estimation.py`)

RMSE = √(Σ(y − ŷ)²/N), MAE = Σ|y − ŷ|/N, R² = 1 − SS_res/SS_tot, AIC = N ln(SS_res/N) + 2p. Parameter standard
errors come from the linearised covariance (curve_fit / least_squares Jacobian; delta method for log-parameters).

## References (methods implemented)

* Bohart, G. S., & Adams, E. Q. (1920). J. Am. Chem. Soc., 42(3), 523–544.
* Chung, S. F., & Wen, C. Y. (1968). AIChE J., 14(6), 857–866.
* Danckwerts, P. V. (1953). Chem. Eng. Sci., 2(1), 1–13.
* Ergun, S. (1952). Chem. Eng. Prog., 48(2), 89–94.
* Freundlich, H. (1906). Z. Phys. Chem., 57, 385–470.
* Glueckauf, E. (1955). Trans. Faraday Soc., 51, 1540–1551.
* Kell, G. S. (1975). J. Chem. Eng. Data, 20(1), 97–105.
* Langmuir, I. (1918). J. Am. Chem. Soc., 40(9), 1361–1403.
* Thomas, H. C. (1944). J. Am. Chem. Soc., 66(10), 1664–1666.
* van Genuchten, M. Th., & Alves, W. J. (1982). USDA Technical Bulletin 1661.
* van Leer, B. (1974). J. Comput. Phys., 14(4), 361–370.
* Yoon, Y. H., & Nelson, J. H. (1984). Am. Ind. Hyg. Assoc. J., 45(8), 509–516.

Check each citation against the original before using it in academic work.
