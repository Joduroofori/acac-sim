"""Deterministic DOCX / PDF technical report generator (Part XIV).

The report is assembled as a list of neutral content blocks and then rendered by
two back-ends (python-docx, ReportLab). Essential sections are written from
deterministic templates populated with computed numbers; an optional AI-written
discussion is inserted only when supplied and is visibly labelled.
"""
from __future__ import annotations

import datetime as _dt
import io
from dataclasses import asdict

import numpy as np

from models import adsorption_equilibrium as eq
from visualization import dashboards as dash

from .references import REFERENCES

EQUATIONS = [
    ("Cross-sectional area", r"A=\frac{\pi D^2}{4}"),
    ("Bed volume and carbon mass", r"V_b=AH,\quad m_c=\rho_b V_b"),
    ("Empty bed contact time and velocities", r"EBCT=\frac{V_b}{Q},\quad u_s=\frac{Q}{A},\quad u_i=\frac{u_s}{\varepsilon}"),
    ("Ergun equation (d_e = φ d_p)", r"\frac{\Delta P}{L}=\frac{150\mu(1-\varepsilon)^2u_s}{\varepsilon^3 d_e^2}+\frac{1.75\rho(1-\varepsilon)u_s^2}{\varepsilon^3 d_e}"),
    ("Column mass balance", r"\varepsilon\frac{\partial C}{\partial t}+\rho_b\frac{\partial q}{\partial t}=D_{ax}\frac{\partial^2 C}{\partial z^2}-u_s\frac{\partial C}{\partial z}"),
    ("Linear driving force", r"\frac{\partial q}{\partial t}=k_{LDF}\,(q^*-q)"),
    ("Danckwerts boundary conditions", r"u_sC_0=u_sC(0^+)-D_{ax}\frac{\partial C}{\partial z}|_{0^+},\quad \frac{\partial C}{\partial z}|_{H}=0"),
    ("Langmuir isotherm", r"q^*=\frac{q_{max}K_LC}{1+K_LC}"),
    ("Freundlich isotherm", r"q^*=K_FC^{1/n}"),
    ("Thomas model", r"\frac{C_t}{C_0}=\frac{1}{1+\exp[k_{Th}(q_0m/Q-C_0t)]}"),
    ("Yoon–Nelson model", r"\frac{C_t}{C_0}=\frac{1}{1+\exp[k_{YN}(\tau-t)]}"),
    ("Adams–Bohart (initial region)", r"\frac{C_t}{C_0}=\exp\left(k_{AB}C_0t-\frac{k_{AB}N_0Z}{u_s}\right)"),
    ("Net removal from the stream", r"M_{ads}(t)=Q\int_0^t (C_0-C_{out})\,d\tau"),
]


def _f(x, sig=3, unit=""):
    return dash.fmt_sig(x, sig, unit)


def build_blocks(meta, col, iso, kin, settings, geom, hyd, res, perf, ts, sens=None, ai_discussion=None,
                 bparams=None, closed_form=None, objectives=None):
    B = []
    H = lambda lvl, t: B.append(("heading", lvl, t))
    P = lambda t: B.append(("para", t))
    T = lambda hdr, rows, cap: B.append(("table", hdr, rows, cap))
    F = lambda png, cap: B.append(("figure", png, cap))
    used_refs = ["danckwerts", "chung_wen" if "Chung" in res.info["dispersion_method"] else None, "ergun",
                 "kell", {"Langmuir": "langmuir", "Freundlich": "freundlich"}.get(iso.model),
                 "van_leer" if settings.scheme.startswith("TVD") else None]
    fig_no = [0]
    tab_no = [0]

    def fcap(t):
        fig_no[0] += 1
        return f"Figure {fig_no[0]}. {t}"

    def tcap(t):
        tab_no[0] += 1
        return f"Table {tab_no[0]}. {t}"

    H(1, "1. Introduction")
    P(f"This report documents a computational study of contaminant removal from water in a fixed bed of "
      f"granular activated carbon, carried out with ACAC-SIM. The contaminant is designated "
      f"'{col.contaminant_name}'. Water containing the contaminant at a constant inlet concentration "
      f"C₀ = {_f(col.C0_mg_L, 3, 'mg/L')} flows {col.flow_direction.lower()} through a packed bed of height "
      f"{_f(col.bed_height_cm, 3, 'cm')}. The contaminant is progressively transferred to the carbon, so a "
      f"mass-transfer zone travels through the bed until the outlet concentration rises (breakthrough).")
    P("IMPORTANT: unless explicitly marked 'fitted' or 'measured', the parameter values in this report are "
      "hypothetical illustrative values. The results therefore illustrate model behaviour and are not "
      "predictions for a specific carbon, contaminant or plant. No statement about drinking-water safety or "
      "regulatory compliance is implied.")

    H(1, "2. Objectives")
    for o in (objectives or ["Calculate column design and hydraulic parameters.",
                             "Predict the outlet breakthrough curve and the axial concentration profiles.",
                             "Evaluate removal efficiency, uptake, dynamic capacity and bed utilisation."]):
        P(f"• {o}")

    H(1, "3. Methodology")
    H(2, "3.1 Column configuration")
    P(f"Internal diameter {_f(col.diameter_cm, 3, 'cm')}, bed height {_f(col.bed_height_cm, 3, 'cm')}, "
      f"flow rate {_f(col.flow_mL_min, 3, 'mL/min')}, flow direction {col.flow_direction.lower()}, "
      f"temperature {_f(col.temperature_C, 3, '°C')}.")
    H(2, "3.2 Mathematical models")
    P("The column is described by a one-dimensional axial-dispersion mass balance coupled to a linear "
      f"driving force (LDF) uptake rate and a {iso.model} equilibrium isotherm. The balance is written per unit "
      "total bed volume with the superficial velocity; the axial dispersion coefficient is therefore "
      "D_ax = ε·D_L, where D_L is the interstitial dispersion coefficient "
      f"(obtained from: {res.info['dispersion_method']}).")
    H(2, "3.3 Assumptions")
    for a in ["Isothermal operation; incompressible liquid; constant flow and feed concentration.",
              "Uniform bed porosity and bulk density; no radial gradients or wall channelling.",
              "Single contaminant (no competitive adsorption, no natural organic matter fouling).",
              "Lumped LDF kinetics combining film, pore and surface resistances.",
              "Clean-bed Ergun pressure drop; no compaction, fines or biological growth."]:
        P(f"• {a}")
    H(2, "3.4 Initial and boundary conditions")
    P(f"Initial condition: C(z,0) = {_f(settings.initial_C_mg_L, 3, 'mg/L')}, "
      f"q(z,0) = {settings.initial_loading_fraction:.2f}·q*(C₀). Inlet: Danckwerts flux condition "
      "u_s·C₀ = u_s·C(0⁺) − D_ax·∂C/∂z. Outlet: ∂C/∂z = 0. The coordinate z is measured from the inlet along "
      "the flow direction.")
    H(2, "3.5 Numerical solution")
    P(f"Method of lines with {res.info['N']} finite-volume cells (Δz = {_f(res.info['dz_m'] * 1000, 3, 'mm')}); "
      f"advection scheme: {settings.scheme}; time integration: SciPy solve_ivp ({settings.method}) with "
      f"rtol = {settings.rtol:g}, atol = {settings.atol:g}. Simulated time {_f(res.t_h[-1], 3, 'h')}.")

    H(1, "4. Input parameters")
    src = col.sources
    rows = [
        ("Column internal diameter", "D", col.diameter_cm, "cm", src.get("diameter_cm")),
        ("Packed-bed height", "H", col.bed_height_cm, "cm", src.get("bed_height_cm")),
        ("Flow rate", "Q", col.flow_mL_min, "mL/min", src.get("flow_mL_min")),
        ("Inlet concentration", "C₀", col.C0_mg_L, "mg/L", src.get("C0_mg_L")),
        ("Bulk density", "ρ_b", col.bulk_density_g_cm3, "g/cm³", src.get("bulk_density_g_cm3")),
        ("Bed porosity", "ε", col.porosity, "–", src.get("porosity")),
        ("Particle diameter", "d_p", col.particle_diameter_mm, "mm", src.get("particle_diameter_mm")),
        ("Sphericity", "φ", col.sphericity, "–", src.get("sphericity")),
        ("Temperature", "T", col.temperature_C, "°C", src.get("temperature_C")),
        ("LDF coefficient", "k_LDF", kin.k_LDF, "1/s", kin.source),
    ]
    if iso.model == "Langmuir":
        rows += [("Langmuir capacity", "q_max", iso.q_max, "mg/g", iso.source),
                 ("Langmuir constant", "K_L", iso.K_L, "L/mg", iso.source)]
    elif iso.model == "Freundlich":
        rows += [("Freundlich constant", "K_F", iso.K_F, "(mg/g)(L/mg)^(1/n)", iso.source),
                 ("Freundlich exponent", "n", iso.n_F, "–", iso.source)]
    elif iso.model == "Sips":
        rows += [("Sips capacity", "q_max", iso.q_max, "mg/g", iso.source),
                 ("Sips affinity", "K_S", iso.K_S, "L/mg", iso.source),
                 ("Sips exponent", "n", iso.n_S, "–", iso.source)]
    elif iso.model == "Toth":
        rows += [("Toth capacity", "q_max", iso.q_max, "mg/g", iso.source),
                 ("Toth constant", "b", iso.b_T, "(mg/L)^t", iso.source),
                 ("Toth exponent", "t", iso.t_T, "–", iso.source)]
    else:
        rows += [("Distribution coefficient", "K_d", iso.K_d, "L/g", iso.source)]
    T(["Parameter", "Symbol", "Value", "Unit", "Classification"],
      [(a, b, f"{c:.4g}", d, e or "assumed") for a, b, c, d, e in rows], tcap("Input parameters and their source."))

    H(1, "5. Results")
    H(2, "5.1 Column design calculations")
    drows = [(n, s, f"{v:.3g}", u, "calculated") for n, s, v, u in geom.as_table()]
    drows += [("Fluid density", "ρ", f"{hyd.rho_kg_m3:.4g}", "kg/m³", "calculated (Kell)"),
              ("Fluid viscosity", "μ", f"{hyd.mu_Pa_s * 1000:.3g}", "mPa·s", "calculated"),
              ("Particle Reynolds number ρu_sd_p/μ", "Re_p", f"{hyd.Re_p:.3g}", "–", "calculated"),
              ("Ergun Reynolds number ρu_sφd_p/[μ(1−ε)]", "Re_E", f"{hyd.Re_ergun:.3g}", "–", "calculated"),
              ("Pressure drop (Ergun, clean bed)", "ΔP", f"{hyd.dP_Pa / 1000:.3g}", "kPa", "calculated"),
              ("Bed Peclet number", "Pe", f"{res.info['Pe_bed']:.3g}", "–", "calculated")]
    T(["Quantity", "Symbol", "Value", "Unit", "Classification"], drows, tcap("Design and hydraulic calculations."))
    H(2, "5.2 Breakthrough curve")
    tb_h = None if perf.t_b_s is None else perf.t_b_s / 3600
    extra = None
    if closed_form:
        extra = {k: v for k, v in closed_form.items()}
    F(dash.mpl_breakthrough(res, perf.threshold, tb_h, extra=extra),
      fcap(f"Simulated outlet breakthrough curve; breakthrough criterion C/C₀ = {perf.threshold:.2f}."))
    H(2, "5.3 Concentration profiles")
    times = list(np.linspace(0, res.t_h[-1], 6)[1:])
    q_ref = float(eq.q_eq(col.C0_mg_L, iso))
    F(dash.mpl_profiles(res, times, q_ref), fcap("Axial profiles of liquid concentration and adsorbed loading."))
    H(2, "5.4 Performance indicators")
    prow = [
        ("Breakthrough criterion", f"C/C₀ = {perf.threshold:.2f}", ""),
        ("Breakthrough time t_b", _f(tb_h, 3), "h"),
        (f"Exhaustion time (C/C₀ = {perf.exhaustion_threshold:.2f})",
         _f(None if perf.t_exh_s is None else perf.t_exh_s / 3600, 3), "h"),
        ("Stoichiometric time t_st", _f(perf.t_st_s / 3600, 3), "h"),
        ("Equilibrium capacity q*(C₀)", _f(perf.q_star_C0, 3), "mg/g"),
        ("Net removal at t_b, M_ads", _f(perf.M_ads_tb_mg, 3), "mg"),
        ("Dynamic (working) capacity at t_b", _f(perf.q_dyn_mg_g, 3), "mg/g"),
        ("Bed utilisation at t_b (solid inventory / m_c q*(C₀))", _f(perf.utilisation_pct, 3), "%"),
        ("Length of unused bed", _f(perf.LUB_cm, 3), "cm"),
        ("Treated volume at t_b", _f(perf.V_treated_tb_L, 3), "L"),
        ("Cumulative removal at end of run", _f(perf.final.get("cumulative_removal_pct"), 3), "%"),
        ("Global mass-balance error", f"{res.mass_balance_rel_error:.1e}", "–"),
    ]
    T(["Indicator", "Value", "Unit"], prow, tcap("Calculated performance indicators."))
    if sens is not None:
        H(2, "5.5 Sensitivity analysis")
        label, df, curves = sens
        F(dash.mpl_sweep(curves, label), fcap(f"Breakthrough curves for different values of {label.lower()}."))
        cols = [c for c in df.columns if c in ("value", "EBCT_min", "dP_kPa") or c.startswith("t_b") or
                c.startswith("t_exh") or c.startswith("utilisation")]
        T(cols, [tuple(_f(x, 3) if isinstance(x, (float, int, np.floating)) else str(x) for x in r)
                 for r in df[cols].itertuples(index=False)], tcap(f"Sensitivity results ({label})."))

    H(1, "6. Discussion")
    P(_auto_discussion(col, iso, perf, res, geom))
    if ai_discussion:
        H(2, "6.1 AI-assisted discussion draft")
        P(ai_discussion)

    H(1, "7. Limitations")
    for l in ["Adsorption equilibrium and kinetic parameters are uncertain; values marked 'assumed' are "
              "illustrative and must be replaced with measured or literature data for a specific system.",
              "The model assumes isothermal, single-solute, uniform plug flow with axial dispersion; competitive "
              "adsorption, natural organic matter, fouling, biological activity and channelling are ignored.",
              "Numerical results depend on grid resolution and solver tolerances; see the numerical settings and "
              "mass-balance error.",
              "Experimental calibration and independent validation are required before the predictions are used "
              "for design.",
              "Real packed beds can deviate from ideal behaviour (wall effects, non-uniform packing, compaction)."]:
        P(f"• {l}")

    H(1, "8. Conclusions")
    P(_conclusions(perf, res))

    H(1, "9. References")
    for k in [r for r in used_refs if r]:
        P(REFERENCES[k])

    H(1, "Appendix A. Governing equations")
    for name, latex in EQUATIONS:
        B.append(("equation", latex, name))
    H(1, "Appendix B. Numerical settings")
    T(["Setting", "Value"], [(k, str(v)) for k, v in asdict(settings).items()] +
      [("solver success", str(res.success)), ("function evaluations", str(res.nfev)),
       ("runtime [s]", f"{res.runtime_s:.2f}")], tcap("Numerical settings."))
    return B, meta


def _auto_discussion(col, iso, perf, res, geom):
    s = []
    if perf.t_b_s is not None:
        s.append(f"With the selected parameters the outlet concentration reaches the breakthrough criterion "
                 f"(C/C₀ = {perf.threshold:.2f}) after about {perf.t_b_s / 3600:.3g} h, compared with a "
                 f"stoichiometric time of {perf.t_st_s / 3600:.3g} h, i.e. the time needed to supply the mass that "
                 f"would saturate the bed at equilibrium with the feed.")
        if perf.LUB_cm is not None:
            s.append(f"The difference corresponds to a length of unused bed of about {perf.LUB_cm:.2g} cm "
                     f"({perf.LUB_cm / col.bed_height_cm:.0%} of the bed), reflecting the width of the "
                     "mass-transfer zone produced by finite mass-transfer rate and axial dispersion.")
    else:
        s.append("The breakthrough criterion was not reached within the simulated time; extend the simulation "
                 "horizon to determine t_b.")
    if iso.model == "Langmuir":
        RL = 1 / (1 + iso.K_L * col.C0_mg_L)
        s.append(f"The Langmuir separation factor R_L = {RL:.2g} indicates a favourable isotherm, which tends to "
                 "sharpen the adsorption front into a constant-pattern profile.")
    s.append(f"The empty bed contact time is {geom.EBCT_s / 60:.3g} min. These statements describe model "
             "behaviour for the stated (illustrative unless marked) parameters and require experimental "
             "confirmation.")
    return " ".join(s)


def _conclusions(perf, res):
    parts = [f"The 1-D transport model was solved successfully (mass-balance error {res.mass_balance_rel_error:.1e})."]
    if perf.t_b_s is not None:
        parts.append(f"Predicted breakthrough time at C/C₀ = {perf.threshold:.2f}: {perf.t_b_s / 3600:.3g} h; "
                     f"bed utilisation at breakthrough: {_f(perf.utilisation_pct, 3)} %.")
    parts.append("These are computational findings for the stated parameters and are not a substitute for "
                 "pilot-scale testing.")
    return " ".join(parts)


# ------------------------------------------------------------------ renderers
def to_docx(blocks, meta) -> bytes:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt, RGBColor

    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(11)
    for lvl in (1, 2):
        doc.styles[f"Heading {lvl}"].font.color.rgb = RGBColor(0x1B, 0x2A, 0x4A)

    # title page
    for _ in range(4):
        doc.add_paragraph()
    t = doc.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t.add_run(meta["title"])
    r.bold = True
    r.font.size = Pt(22)
    r.font.color.rgb = RGBColor(0x1B, 0x2A, 0x4A)
    for line in [meta.get("subtitle", ""), f"Simulation ID: {meta['sim_id']}", f"Date: {meta['date']}",
                 meta.get("author", ""), meta.get("institution", ""), "Generated with ACAC-SIM"]:
        if line:
            p = doc.add_paragraph(line)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_page_break()

    # footer page number field
    sec = doc.sections[0]
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = fp.add_run("Page ")
    for code in ("begin", None, "end"):
        if code is None:
            instr = OxmlElement("w:instrText")
            instr.set(qn("xml:space"), "preserve")
            instr.text = "PAGE"
            fp.add_run()._r.append(instr)
        else:
            fld = OxmlElement("w:fldChar")
            fld.set(qn("w:fldCharType"), code)
            fp.add_run()._r.append(fld)

    for b in blocks:
        kind = b[0]
        if kind == "heading":
            doc.add_heading(b[2], level=b[1])
        elif kind == "para":
            doc.add_paragraph(b[1])
        elif kind == "table":
            hdr, rows, cap = b[1], b[2], b[3]
            c = doc.add_paragraph(cap)
            c.runs[0].italic = True
            tbl = doc.add_table(rows=1, cols=len(hdr))
            tbl.style = "Light Grid Accent 1"
            for i, h in enumerate(hdr):
                tbl.rows[0].cells[i].text = str(h)
            for row in rows:
                cells = tbl.add_row().cells
                for i, v in enumerate(row):
                    cells[i].text = str(v)
            doc.add_paragraph()
        elif kind == "figure":
            doc.add_picture(io.BytesIO(b[1]), width=Inches(6.0))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            c = doc.add_paragraph(b[2])
            c.alignment = WD_ALIGN_PARAGRAPH.CENTER
            c.runs[0].italic = True
        elif kind == "equation":
            doc.add_paragraph(b[2]).runs[0].bold = True
            doc.add_picture(io.BytesIO(dash.equation_png(b[1])), height=Inches(0.45))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def to_pdf(blocks, meta) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.lib.utils import ImageReader
    from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                    TableStyle)
    from xml.sax.saxutils import escape

    navy = colors.HexColor("#1B2A4A")
    ss = getSampleStyleSheet()
    ss["Heading1"].textColor = navy
    ss["Heading2"].textColor = navy
    body = ParagraphStyle("body", parent=ss["BodyText"], fontName="Helvetica", fontSize=10, leading=14)
    cap = ParagraphStyle("cap", parent=body, fontName="Helvetica-Oblique", fontSize=9, alignment=TA_CENTER)
    cell = ParagraphStyle("cell", parent=body, fontSize=8, leading=10)
    # Helvetica lacks some Unicode glyphs; register DejaVu if available
    try:
        import os

        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        import matplotlib
        fdir = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
        pdfmetrics.registerFont(TTFont("DejaVu", os.path.join(fdir, "DejaVuSans.ttf")))
        pdfmetrics.registerFont(TTFont("DejaVu-Bold", os.path.join(fdir, "DejaVuSans-Bold.ttf")))
        pdfmetrics.registerFont(TTFont("DejaVu-Oblique", os.path.join(fdir, "DejaVuSans-Oblique.ttf")))
        for s_ in (body, cell):
            s_.fontName = "DejaVu"
        cap.fontName = "DejaVu-Oblique"
        ss["Heading1"].fontName = ss["Heading2"].fontName = ss["Title"].fontName = "DejaVu-Bold"
    except Exception:
        pass

    def img(png, width_cm):
        ir = ImageReader(io.BytesIO(png))
        w, h = ir.getSize()
        W = width_cm * cm
        return Image(io.BytesIO(png), width=W, height=W * h / w)

    story = [Spacer(1, 5 * cm), Paragraph(escape(meta["title"]), ss["Title"])]
    for line in [meta.get("subtitle", ""), f"Simulation ID: {meta['sim_id']}", f"Date: {meta['date']}",
                 meta.get("author", ""), meta.get("institution", ""), "Generated with ACAC-SIM"]:
        if line:
            story.append(Paragraph(escape(line), ParagraphStyle("c", parent=body, alignment=TA_CENTER)))
    story.append(PageBreak())
    for b in blocks:
        kind = b[0]
        if kind == "heading":
            story.append(Paragraph(escape(b[2]), ss["Heading1" if b[1] == 1 else "Heading2"]))
        elif kind == "para":
            story.append(Paragraph(escape(b[1]).replace("\n", "<br/>"), body))
            story.append(Spacer(1, 3))
        elif kind == "table":
            hdr, rows, c = b[1], b[2], b[3]
            story.append(Paragraph(escape(c), cap))
            data = [[Paragraph(f"<b>{escape(str(h))}</b>", cell) for h in hdr]] + \
                   [[Paragraph(escape(str(v)), cell) for v in r] for r in rows]
            t = Table(data, repeatRows=1, colWidths=[17 * cm / len(hdr)] * len(hdr))
            t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCEFF0")),
                                   ("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
                                   ("VALIGN", (0, 0), (-1, -1), "TOP")]))
            story += [t, Spacer(1, 8)]
        elif kind == "figure":
            story += [img(b[1], 15), Paragraph(escape(b[2]), cap), Spacer(1, 8)]
        elif kind == "equation":
            story += [Paragraph(f"<b>{escape(b[2])}</b>", body), img(dash.equation_png(b[1]), 9), Spacer(1, 4)]

    def on_page(canvas, doc_):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.grey)
        canvas.drawCentredString(A4[0] / 2, 1.2 * cm, f"ACAC-SIM report {meta['sim_id']} — page {doc_.page}")
        canvas.restoreState()

    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm,
                      bottomMargin=2 * cm, title=meta["title"]).build(story, onFirstPage=on_page,
                                                                        onLaterPages=on_page)
    return buf.getvalue()


def default_meta(title="Water Treatment Using an Activated Carbon Adsorption Column", author="", institution=""):
    now = _dt.datetime.now()
    return {"title": title, "subtitle": "Computational simulation report", "author": author,
            "institution": institution, "date": now.strftime("%Y-%m-%d"),
            "sim_id": "ACAC-" + now.strftime("%Y%m%d-%H%M%S")}
