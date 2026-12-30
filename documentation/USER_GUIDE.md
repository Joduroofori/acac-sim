# ACAC-SIM User Guide

This guide assumes no previous experience of adsorption columns. Work through the modules in order, or jump to
the one you need. Every number shown by ACAC-SIM comes from an implemented equation or numerical solver; all
default parameters are **hypothetical illustrative values**.

## Module 1: Introduction

ACAC-SIM simulates how a packed column of granular activated carbon (GAC) removes a dissolved contaminant from
water. It calculates the column's design quantities, solves a transport model for the concentration inside the
bed and at the outlet, and evaluates performance (breakthrough time, removal, capacity used). It can also fit
models to your own measurements, run sensitivity studies, and produce Word/PDF reports.

Two modes are available (sidebar):

* **Educational** – simplified inputs, explanations in plain language, preset examples.
* **Research** – full parameter set, solver and grid controls, PDE parameter estimation, verification studies,
  uncertainty propagation.

The optional **AI Research Assistant** (Claude) explains results but never computes or changes them.

## Module 2: Adsorption Fundamentals

* **Adsorption** – molecules from a fluid accumulate on the *surface* of a solid (including the walls of its
  internal pores). **Absorption** – molecules dissolve into the *bulk* of another phase (e.g. a gas dissolving in
  a liquid).
* **Adsorbent** – the solid (here, activated carbon). **Adsorbate** – the substance that is adsorbed (the
  contaminant).
* **Mechanisms** – physical adsorption (van der Waals and hydrophobic interactions, usually reversible) and
  chemisorption (chemical bonding with surface groups). Electrostatic interactions matter for charged species and
  depend on pH.
* **Isotherm** – the equilibrium relationship between the concentration left in water, C [mg/L], and the amount
  held by the carbon, q* [mg/g], at constant temperature (Langmuir, Freundlich, linear).
* **Kinetics** – how fast equilibrium is approached; in ACAC-SIM represented by the linear driving force (LDF)
  coefficient k_LDF.

## Module 3: Activated Carbon

Activated carbon is made from carbon-rich precursors (coal, coconut shell, wood) that are carbonised and
activated with steam/CO₂ or chemicals, creating a very large internal surface area in micro- and mesopores.
Granular carbon (typically 0.5–2.5 mm) is used in packed beds; powdered carbon is dosed into water and later
separated. GAC removes many organic micropollutants, taste and odour compounds and residual oxidants. Its
performance depends on the contaminant, competing natural organic matter, pH, temperature and contact time.
Three densities must not be confused: skeletal (solid only), particle/envelope (including internal pores) and
bulk (mass per total bed volume, including the voids between granules).

## Module 4: Packed-Bed Columns

A fixed-bed column contains: an inlet distributor, the packed carbon bed (often supported by a mesh or gravel
layer), free-board space, and an outlet collector. Water usually flows **downwards**; upflow is also used. As water
passes, the carbon near the inlet saturates first. A **mass-transfer zone (MTZ)** – the region where the carbon is
partly loaded – moves along the bed. When it reaches the outlet, the outlet concentration starts to rise:
**breakthrough**. When the outlet approaches the inlet concentration the bed is **exhausted**.

Key design quantities: empty bed contact time EBCT = V_b/Q, superficial velocity u_s = Q/A, pressure drop.

## Module 5: Entering Parameters

| Input | Unit | Meaning and typical relevance |
|---|---|---|
| Column diameter D | cm | Sets the cross-section; D/d_p should exceed ~10 to limit wall channelling |
| Bed height H | cm | Longer beds give longer EBCT and later breakthrough |
| Flow rate Q | mL/min | Higher flow shortens EBCT and brings breakthrough earlier |
| Inlet concentration C₀ | mg/L | Driving force for adsorption; affects q*(C₀) |
| Bulk density ρ_b | g/cm³ | Carbon mass per bed volume (GAC: ~0.35–0.55) |
| Bed porosity ε | – | Fraction of bed volume that is void between granules (~0.35–0.50) |
| Particle diameter d_p | mm | Affects pressure drop, dispersion and (through a chosen relationship) kinetics |
| Sphericity φ | – | Shape correction for Ergun (Research mode) |
| Temperature | °C | Water density and viscosity (Research mode) |
| Isotherm parameters | various | From measured isotherms or literature for your system |
| k_LDF | 1/s | Lumped mass-transfer rate; 1/k_LDF is the particle equilibration time |

Inputs are checked: impossible values (e.g. porosity ≥ 1, zero flow) block the simulation with an error;
unusual values give a warning. Each parameter is tagged *assumed*, *user*, *measured*, *fitted* or *calculated*.

## Module 6: Running Simulations

1. Open **Column Design** and enter the geometry, flow and packing. Check the calculated EBCT and pressure drop.
2. Open **Adsorption Models**, choose the isotherm and its parameters, and set k_LDF on the *Kinetics* tab.
3. Open **Simulation Laboratory**. The model runs automatically. In Research mode, set the dispersion option,
   number of cells, advection scheme, integrator and tolerances.
4. Check the **Numerical verification diagnostics** (mass balance, non-negativity, solver convergence).
5. Press **▶ Start** under the animation to watch the front move; use ⏸ Pause, ⏮ Reset, the speed buttons or the
   time slider. Use the *Selected time* slider to read outlet concentration, efficiency and loading.
6. Download the time series as CSV.

## Module 7: Understanding Breakthrough Curves

The breakthrough curve plots C_out/C₀ against time. Early on the outlet is almost clean. The **breakthrough
time** t_b is when C_out/C₀ reaches the chosen criterion (e.g. 0.05 or 0.10 – always state which). The
**exhaustion time** is when it reaches e.g. 0.90. A steep curve means a narrow MTZ and good use of the carbon; a
spread-out curve means slow mass transfer, strong dispersion or an unfavourable isotherm. The **stoichiometric
time** t_st is when the bed would be saturated if the front were perfectly sharp. The **length of unused bed**
LUB = H(1 − t_b/t_st) measures the carbon still unused when the column must be taken off-line.

The closed-form models (Thomas, Yoon–Nelson, Adams–Bohart) describe the curve with two parameters. Thomas and
Yoon–Nelson are mathematically the same logistic curve; Adams–Bohart is valid only for the initial part of the
curve (low C/C₀). Fitting both Thomas and Yoon–Nelson does not give two independent confirmations.

## Module 8: Sensitivity Analysis

Choose a parameter (flow rate, bed height, inlet concentration, particle size), enter a list of values and press
**Run sensitivity study**. Each value is a complete model solution; results are overlaid and tabulated (EBCT,
pressure drop, breakthrough and exhaustion times, treated volume, dynamic capacity, utilisation, LUB) with the
change relative to the baseline. For particle size, select how k_LDF depends on d_p – *constant*, *Glueckauf with
your D_e*, or *your own power law*. ACAC-SIM never assumes an unsupported relationship. Research mode adds grid
independence, tolerance studies and Monte Carlo uncertainty propagation.

## Module 9: Experimental Data

1. Prepare a CSV or Excel file with at least: time, inlet concentration, outlet concentration (optional: flow
   rate, temperature, bed height, pH, pressure, replicate).
2. Upload it in **Experimental Data** (or load the clearly labelled *synthetic* demonstration file).
3. Map the columns and choose the time unit.
4. Read the validation report (missing values, negative or non-numeric entries, duplicates, unsorted times,
   outlet > inlet). Correct values in the table editor or select rows to exclude – nothing is deleted silently.
5. Select models and press **Fit**. Check convergence, parameter ± standard error, RMSE, MAE, R², AIC and the
   residual plot. Residuals should scatter randomly around zero.
6. Optionally apply fitted parameters; they are then tagged *fitted* throughout the app and in reports.

Make sure the column geometry in Column Design matches the experiment: the carbon mass and flow rate enter the
Thomas model.

## Module 10: Exporting Results

* Every chart has a camera icon (PNG export).
* CSV buttons are provided for time series, breakthrough curves, profiles, sensitivity results and fits.
* **Report Generator** produces a numbered Word and PDF report with title page, methodology, parameter table with
  source classification, results, figures, limitations, references and appendices. AI text is included only if
  you request it and is labelled as an AI-generated draft.
* Parameter sets can be saved and loaded as JSON (sidebar).

## Module 11: Troubleshooting

| Symptom | Cause and remedy |
|---|---|
| Red error under inputs | A physically impossible value (e.g. ε ≥ 1, Q ≤ 0). Correct the input. |
| "not reached" breakthrough time | The criterion is not reached within the simulated time: increase the horizon factor or simulated time. |
| Solver reports failure | Very fast kinetics or very high Peclet numbers make the system stiff: use BDF or Radau, loosen rtol to 1e-5, or reduce the number of cells. |
| Mass-balance warning | Tighten rtol/atol; check for extreme parameter values. |
| Small negative concentrations | Usually solver round-off at the 1e-10 level; if larger, switch to the TVD scheme, refine the grid or tighten tolerances. Values are never clipped. |
| Curve looks jagged | Increase the number of output points or cells. |
| Fit does not converge | Check units, the time column, the C₀ column and the geometry; remove clearly erroneous points; start from better parameter values. |
| AI assistant unavailable | Set ANTHROPIC_API_KEY (see README). The simulator works without it. |

## Module 12: Mathematical Reference

**Geometry and hydraulics**: A = πD²/4, V_b = AH, m_c = ρ_bV_b, EBCT = V_b/Q, u_s = Q/A, u_i = u_s/ε,
t_r = εV_b/Q, and the Ergun equation with d_e = φd_p.

**Equilibrium**: Langmuir q* = q_maxK_LC/(1 + K_LC); Freundlich q* = K_FC^(1/n); linear q* = K_dC.

**Kinetics**: ∂q/∂t = k_LDF(q* − q).

**Column model**: ε∂C/∂t + ρ_b∂q/∂t = D_ax∂²C/∂z² − u_s∂C/∂z with D_ax = εD_L, Danckwerts inlet
u_sC₀ = u_sC(0⁺) − D_ax∂C/∂z and outlet ∂C/∂z = 0; solved by finite volumes (method of lines) and an implicit
ODE integrator.

**Breakthrough models**: Thomas, Yoon–Nelson, Adams–Bohart (see EQUATION_REFERENCE.md for units).

**Performance**: η = (C₀ − C_out)/C₀·100; M_ads = Q∫(C₀ − C_out)dt; q_dyn = M_ads/m_c; V = Qt;
LUB = H(1 − t_b/t_st).

The full derivations, units and references are in `documentation/EQUATION_REFERENCE.md`.
