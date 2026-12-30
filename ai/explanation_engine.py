"""Builds structured JSON context from deterministic simulation output and sends
interpretation requests to Claude under strict scientific rules (Part XIII)."""
from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np

from . import claude_client

SYSTEM_PROMPT = """You are a chemical-engineering teaching and research assistant embedded in ACAC-SIM,
a simulator of fixed-bed activated-carbon adsorption columns. You receive a JSON object
produced by the deterministic numerical engine. Rules you must follow:
1. Use ONLY the numbers in the JSON. Never invent, alter, extrapolate or "correct" simulation
   results; if a number is needed that is not provided, say that the model must be re-run.
2. Never fabricate experimental data or measurements.
3. Never cite literature references, authors or years unless they appear in the JSON
   'references' field. Explain from established principles instead.
4. Clearly distinguish assumed/illustrative parameters, fitted parameters and measured data
   (see 'parameter_sources' and 'validation_status').
5. State explicitly when a conclusion depends on uncalibrated (assumed) parameters.
6. Identify model limitations and uncertainty.
7. Do not make claims about drinking-water safety or regulatory compliance; removal of one
   modelled contaminant does not establish water safety.
8. Use correct units and SI-consistent reasoning. Be concise and structured (short headings,
   bullet points where useful). Write for the audience level given in 'audience'."""


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(f"{float(o):.4g}")
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    return o


def build_context(col, iso, kin, settings, geometry, hydraulics, res, perf, audience="undergraduate",
                  extra=None, n_curve_points=25):
    ctx = {
        "software": "ACAC-SIM",
        "audience": audience,
        "selected_model": "1-D axial dispersion + linear driving force (method of lines)",
        "governing_equations": [
            "eps dC/dt + rho_b dq/dt = D_ax d2C/dz2 - u_s dC/dz",
            "dq/dt = k_LDF (q*(C) - q)",
            f"isotherm: {iso.model}",
            "Danckwerts inlet: u_s C0 = u_s C(0+) - D_ax dC/dz; outlet: dC/dz = 0",
        ],
        "column_parameters": asdict(col),
        "isotherm_parameters": asdict(iso),
        "kinetic_parameters": asdict(kin),
        "parameter_sources": {"column": col.sources, "isotherm": iso.source, "kinetics": kin.source},
        "numerical_settings": {k: v for k, v in asdict(settings).items()},
        "design_calculations": {name + f" [{unit}]": val for name, _, val, unit in geometry.as_table()},
        "hydraulics": {"pressure_drop_Pa": hydraulics.dP_Pa, "Re_particle": hydraulics.Re_p,
                       "Re_Ergun": hydraulics.Re_ergun, "regime": hydraulics.regime},
        "assumptions": ["isothermal", "incompressible liquid", "uniform porosity and packing",
                        "plug flow with axial dispersion, no radial gradients", "single solute",
                        "lumped LDF kinetics", "constant feed concentration and flow", "no fouling or "
                        "biological activity", "parameters are illustrative unless marked fitted/measured"],
        "references": [],
    }
    if res is not None:
        idx = np.linspace(0, len(res.t_s) - 1, n_curve_points).astype(int)
        ctx["results"] = {
            "breakthrough_curve_sampled": {"time_h": res.t_h[idx], "C_out_over_C0": (res.C_out / res.C0)[idx]},
            "solver": {"success": res.success, "runtime_s": res.runtime_s, **res.info},
        }
        ctx["validation_status"] = {"mass_balance_relative_error": res.mass_balance_rel_error,
                                    "min_concentration_mg_L": res.min_C,
                                    "calibrated_against_experiment": iso.source == "fitted" or kin.source == "fitted"}
    if perf is not None:
        ctx["performance_indicators"] = {
            "breakthrough_criterion_C_over_C0": perf.threshold,
            "breakthrough_time_h": None if perf.t_b_s is None else perf.t_b_s / 3600,
            "exhaustion_criterion": perf.exhaustion_threshold,
            "exhaustion_time_h": None if perf.t_exh_s is None else perf.t_exh_s / 3600,
            "stoichiometric_time_h": perf.t_st_s / 3600, "q_star_at_C0_mg_g": perf.q_star_C0,
            "dynamic_capacity_at_tb_mg_g": perf.q_dyn_mg_g, "bed_utilisation_at_tb_pct": perf.utilisation_pct,
            "LUB_cm": perf.LUB_cm, "treated_volume_at_tb_L": perf.V_treated_tb_L,
            "values_at_end_of_run": perf.final,
        }
    if extra:
        ctx["additional_context"] = extra
    return _clean(ctx)


TASKS = {
    "Explain my results": "Explain the simulated behaviour and the main performance indicators. Answer the "
                          "user's question using the JSON results.",
    "Explain this equation": "Explain the selected equation: variables, units, physical significance, "
                             "assumptions, applications and limitations.",
    "Help me interpret my graph": "Describe the main features of the graph whose data are in the JSON "
                                  "(shape, characteristic times, spreading of the front) and what they mean "
                                  "physically.",
    "Research discussion draft": "Draft a scientific 'Discussion' section (about 350-500 words) based strictly "
                                 "on the results. Include a limitations paragraph. Mark it clearly as an "
                                 "AI-generated draft that must be checked by the author.",
    "Compare simulations": "Explain the calculated differences between the compared operating conditions "
                           "listed in additional_context, using only the numbers provided.",
    "Educational assistant": "Answer the student's question about adsorption, packed-bed flow, mass transfer, "
                             "numerical modelling or breakthrough behaviour. Use the JSON only if relevant.",
}


def run_task(task: str, context: dict, question: str = "", model=None):
    user = (f"TASK: {TASKS[task]}\n\nUSER QUESTION: {question or '(none)'}\n\n"
            f"SIMULATION CONTEXT (JSON):\n```json\n{json.dumps(context, indent=1, default=str)}\n```")
    return claude_client.ask(SYSTEM_PROMPT, user, model=model)
