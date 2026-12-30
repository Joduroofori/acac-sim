# ACAC-SIM Technical Manual

## 1. Architecture

```
app.py                      Streamlit UI (12 pages, Educational/Research modes); no numerics of its own
core/                       parameters (dataclasses + source classification), validation, units, constants
models/                     pure numerical models: geometry, hydraulics, isotherms, kinetics,
                            closed-form breakthrough, 1-D transport PDE
simulations/                engine (runs + performance indicators), sensitivity/grid/tolerance/Monte Carlo,
                            parameter estimation, model comparison
visualization/              Plotly figures (column diagram, animation, profiles, breakthrough) + Matplotlib exports
ai/                         optional Claude client, structured-context builder, report assistant
reports/                    DOCX (python-docx) and PDF (ReportLab) generator, reference list
data/                       SYNTHETIC example datasets (+ generator script), example parameter sets (JSON)
tests/                      pytest suite + run_validation.py (writes VALIDATION_REPORT.md)
```

The numerical layers (`core`, `models`, `simulations`) import neither Streamlit nor the Anthropic SDK and work
offline. The UI calls them through cached wrappers (`st.cache_data`, keyed by the JSON of all parameters), so
identical inputs are never recomputed and results are reproducible.

## 2. Data flow

1. UI widgets edit `ColumnParams`, `IsothermParams`, `KineticParams`, `TransportSettings`,
   `BreakthroughModelParams` held in `st.session_state`.
2. `core.validation` returns a list of issues (errors block, warnings inform).
3. `simulation_engine.run_transport` validates, sets the time horizon (default 1.6 × stoichiometric time) and calls
   `transport_pde.simulate`, which returns a `TransportResult` (C, q fields, outlet curve, inventories,
   mass-balance error, solver statistics).
4. `simulation_engine.performance/time_series` derive the Part XI indicators.
5. Visualisation functions take results and return figures; the report generator turns blocks into DOCX/PDF.

## 3. Numerical method details

* Finite-volume method of lines, N equal cells, cell-centred values; outlet concentration = last-cell value.
* Danckwerts inlet imposed as the exact total flux u_s·C₀ through the inlet face → no artificial mass source.
* Van Leer TVD reconstruction (first-order at the first interior face); first-order upwind available.
* `solve_ivp` with BDF (default), Radau (both with a banded Jacobian sparsity pattern for finite-difference
  Jacobians) or LSODA. Default rtol = 1e-6, atol = 1e-9; first step limited to t_r/N to resolve the start-up.
* State vector [C₁..C_N, q₁..q_N, M_out]; M_out (cumulative outlet mass) is integrated independently to provide
  the mass-balance check |M_in − M_out − ΔM_liq − ΔM_sol|/M_in.
* Negative concentrations are not clipped; their minimum is reported (`min_C`). The Freundlich isotherm is
  regularised below 10⁻³·C₀ (see EQUATION_REFERENCE §3).
* Typical cost: 60 cells, default case ≈ 0.2–0.5 s on a laptop; sweeps of 5 cases ≈ 2–5 s; PDE parameter fits
  ≈ 3–10 s (40 cells).

## 4. Parameter estimation

* Thomas, Yoon–Nelson, Adams–Bohart: `scipy.optimize.curve_fit` (trust-region reflective with bounds), Yoon–Nelson
  used as the initial guess for Thomas; Adams–Bohart fitted only to points with 0 < C/C₀ ≤ limit.
* PDE fit: `scipy.optimize.least_squares` on log(k_LDF) (and optionally the log capacity parameter), each residual
  evaluation solving the PDE with 40 cells at the measurement times.
* Standard errors from the linearised covariance; metrics RMSE, MAE, R², AIC. These describe goodness of fit, not
  predictive validity.

## 5. AI integration

`ai/claude_client.py` wraps `anthropic.Anthropic().messages.create`. Key from `ANTHROPIC_API_KEY` (environment or
`.streamlit/secrets.toml`), model from `ACACSIM_CLAUDE_MODEL` or the selector (which lists models available to the
key via the Models API). All exceptions are caught and returned as an error message; the key is masked in any
error text and never logged or exported. `explanation_engine.build_context` sends a JSON object containing
parameters, sources, equations, assumptions, sampled curves, indicators and validation status, with a system
prompt that forbids inventing results, data or references and requires uncertainty and limitation statements.
Context is passed as JSON in the message; the SDK's structured-output features are not required.

## 6. Extending the software

* **New isotherm**: add the function and metadata in `adsorption_equilibrium.py`, a branch in
  `transport_pde._qstar_fn`, validation rules, and the option in the UI select box.
* **New breakthrough model**: add the function and threshold-time inverse in `breakthrough.py`, include it in
  `simulation_engine.closed_form_curves/closed_form_threshold_times`, and a fit function in
  `parameter_estimation.py`.
* **New kinetic law** (e.g. pore diffusion): extend the state vector in `transport_pde.build_rhs` and the sparsity
  pattern.
* Add a test for each addition and re-run `python -m tests.run_validation`.

## 7. Limitations

Single solute; isothermal; constant feed; uniform packing; 1-D plug flow with axial dispersion; lumped LDF kinetics;
clean-bed Ergun pressure drop; no NOM fouling, biological activity or competitive adsorption. Default parameters
are illustrative and uncalibrated.
