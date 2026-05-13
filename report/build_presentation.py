"""
Build the project deck from ppt_template.pptx using python-pptx.
Run from repo root:  python report/build_presentation.py

Slide count is checked in main() (currently 23 slides: title, deep-dive
content, figures, closing).

Equation slides render LaTeX via matplotlib into PNGs placed on slides.
"""
from __future__ import annotations

import os
import sys
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.enum.text import PP_ALIGN

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORT = os.path.join(ROOT, "report")
FIG = os.path.join(ROOT, "visualization", "figures")
EQ_DIR = os.path.join(REPORT, "eq_images")
TEMPLATE = os.path.join(REPORT, "ppt_template.pptx")
OUT = os.path.join(REPORT, "Gun_Barrel_RUL_Project_20slides.pptx")

os.makedirs(EQ_DIR, exist_ok=True)


def render_equations_to_png(
    latex_lines: list[str],
    filename: str,
    fontsize: int = 20,
) -> str:
    """Render a list of LaTeX math strings into a single PNG image."""
    path = os.path.join(EQ_DIR, filename)
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(latex_lines)))
    ax.set_axis_off()
    joined = "\n".join(latex_lines)
    ax.text(
        0.05, 0.5, joined,
        fontsize=fontsize,
        verticalalignment="center",
        horizontalalignment="left",
        family="serif",
        transform=ax.transAxes,
    )
    fig.savefig(path, dpi=220, bbox_inches="tight", pad_inches=0.15,
                facecolor="white", transparent=False)
    plt.close(fig)
    return path


def add_equation_slide(
    prs, title: str,
    text_lines: list[str],
    latex_lines: list[str],
    eq_filename: str,
    text_font_pt: int = 15,
    eq_fontsize: int = 20,
    eq_width: float = 8.5,
):
    """Slide with short text bullets on top and a rendered equation image below."""
    slide = prs.slides.add_slide(prs.slide_layouts[3])
    # title
    tb_title = slide.shapes.add_textbox(Inches(0.4), Inches(0.2), Inches(9.2), Inches(0.55))
    tb_title.text_frame.text = title
    tb_title.text_frame.paragraphs[0].font.size = Pt(22)
    tb_title.text_frame.paragraphs[0].font.bold = True
    # text bullets
    y_cursor = 0.85
    if text_lines:
        tb = slide.shapes.add_textbox(Inches(0.5), Inches(y_cursor), Inches(9.0),
                                      Inches(0.38 * len(text_lines)))
        tf = tb.text_frame
        tf.word_wrap = True
        for idx, line in enumerate(text_lines):
            if idx == 0:
                tf.paragraphs[0].text = line
                tf.paragraphs[0].font.size = Pt(text_font_pt)
            else:
                p = tf.add_paragraph()
                p.text = line
                p.font.size = Pt(text_font_pt)
        y_cursor += 0.38 * len(text_lines) + 0.1
    # equation image
    eq_path = render_equations_to_png(latex_lines, eq_filename, fontsize=eq_fontsize)
    if os.path.isfile(eq_path):
        slide.shapes.add_picture(
            eq_path,
            Inches((10.0 - eq_width) / 2),
            Inches(y_cursor),
            width=Inches(eq_width),
        )
    return slide


def delete_slide(prs, slide) -> None:
    sid = slide.slide_id
    for i, sld in enumerate(prs.slides._sldIdLst):
        if sld.id == sid:
            prs.part.drop_rel(sld.rId)
            del prs.slides._sldIdLst[i]
            return


def clear_and_fill_body(tf, lines: list[str], font_pt: int = 17) -> None:
    tf.clear()
    if not lines:
        return
    p0 = tf.paragraphs[0]
    p0.text = lines[0]
    p0.font.size = Pt(font_pt)
    for line in lines[1:]:
        p = tf.add_paragraph()
        p.text = line
        p.level = 0
        p.font.size = Pt(font_pt)


def add_content_slide(prs, title: str, bullets: list[str], font_pt: int = 17):
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = title
    ph = slide.placeholders[2]
    clear_and_fill_body(ph.text_frame, bullets, font_pt=font_pt)
    return slide


def add_picture_slide(prs, title: str, rel_img: str, left=Inches(0.6), top=Inches(1.15), width=Inches(9.0)):
    path = os.path.join(FIG, rel_img)
    slide = prs.slides.add_slide(prs.slide_layouts[3])
    tb = slide.shapes.add_textbox(Inches(0.5), Inches(0.25), Inches(9), Inches(0.65))
    tb.text_frame.text = title
    tb.text_frame.paragraphs[0].font.size = Pt(22)
    tb.text_frame.paragraphs[0].font.bold = True
    if os.path.isfile(path):
        slide.shapes.add_picture(path, left, top, width=width)
    else:
        slide.shapes.add_textbox(Inches(0.7), Inches(3.0), Inches(8), Inches(1)).text_frame.text = (
            f"(Missing: {rel_img})"
        )
    return slide


def add_two_picture_slide(prs, title: str, img_a: str, img_b: str):
    slide = prs.slides.add_slide(prs.slide_layouts[3])
    tb = slide.shapes.add_textbox(Inches(0.5), Inches(0.2), Inches(9), Inches(0.55))
    tb.text_frame.text = title
    tb.text_frame.paragraphs[0].font.size = Pt(20)
    tb.text_frame.paragraphs[0].font.bold = True
    w = Inches(4.35)
    y = Inches(1.0)
    for i, name in enumerate((img_a, img_b)):
        p = os.path.join(FIG, name)
        if os.path.isfile(p):
            slide.shapes.add_picture(p, Inches(0.5 + i * 4.75), y, width=w)
    return slide


def add_title_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[3])
    box = slide.shapes.add_textbox(Inches(0.7), Inches(1.35), Inches(8.5), Inches(4.6))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Gun barrel remaining useful life: simulation and LSTM"
    p.font.size = Pt(30)
    p.font.bold = True
    p.alignment = PP_ALIGN.CENTER
    p2 = tf.add_paragraph()
    p2.text = (
        "Interior ballistics simulation, wear and crack growth, Monte Carlo barrel runs, "
        "and an LSTM trained on 50-shot windows to predict remaining shots."
    )
    p2.font.size = Pt(17)
    p2.alignment = PP_ALIGN.CENTER
    p3 = tf.add_paragraph()
    p3.text = "\nUtsav (22321036) · Arsh Attri (22123010)\nB.Tech. project · IIT Roorkee"
    p3.font.size = Pt(15)
    p3.alignment = PP_ALIGN.CENTER
    return slide


def add_closing_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[4])
    slide.shapes.title.text = "Thank you. Questions?"
    return slide


def main() -> None:
    if not os.path.isfile(TEMPLATE):
        print("Missing template:", TEMPLATE)
        sys.exit(1)
    prs = Presentation(TEMPLATE)
    while len(prs.slides):
        delete_slide(prs, prs.slides[0])

    add_title_slide(prs)

    add_content_slide(
        prs,
        "Background",
        [
            "Each shot produces high chamber pressure and temperature. The bore can wear and "
            "cracks can grow over many shots, so accuracy and safety depend on how much life is left.",
            "Remaining useful life (RUL) means: at the current shot index, how many shots remain "
            "until a fixed failure criterion (bore limit or crack limit in our code).",
            "Full CFD and detailed FEA per shot are too slow and too heavy for generating a large "
            "training set in this project. We use a simpler physics model and check that outputs "
            "are reasonable, then add ML on top.",
            "Goal: simulate many barrel lives, record per-shot variables, and train an LSTM on "
            "the last 50 shots to predict RUL.",
        ],
        font_pt=18,
    )

    add_content_slide(
        prs,
        "Approach",
        [
            "Hybrid setup: the simulator produces time series and RUL labels; the LSTM learns "
            "a mapping from a short history window to RUL. Inference is a single forward pass after scaling.",
            "Labels are fully defined by the simulator (RUL at each shot from the known failure shot). "
            "The model is not trained on external field data in this work.",
            "Code outputs include Python sources, CSV / npz data, Keras weights, scaler pickle, "
            "training history JSON, and figures for the report and slides.",
        ],
        font_pt=18,
    )

    add_content_slide(
        prs,
        "Software pipeline",
        [
            "interior_ballistics.py: integrates one shot; outputs P(t), T(t); we use P_max and T_max per shot.",
            "monte_carlo_generator.py: runs many barrels with random propellant scaling each shot; "
            "updates wear and crack length; stops at failure; writes barrel_life_histories.csv.",
            "data_preprocessor.py: 50-shot sliding windows, 4 features per shot, Min–Max scaling to [0,1]; "
            "writes training_sequences.npz, manifest CSV, models/scaler.pkl.",
            "lstm_model.py: Keras model, MAE loss, Adam, early stopping; plots_generator.py builds figures.",
            "Optional: analyze_training_data.py for quick distribution plots on the CSVs.",
        ],
        font_pt=18,
    )

    add_content_slide(
        prs,
        "Lumped interior ballistics vs CFD",
        [
            "CFD resolves the flow in space and time and is accurate for detail, but one shot can take hours.",
            "Lumped-parameter models (LPM) use a small set of ODEs: bullet motion, burn fraction, gas energy. "
            "They are standard in interior ballistics when speed matters.",
            "We need peak pressure and a reasonable P(t) shape to feed the wear and crack rules, not full 3-D flow.",
            "Cost: less spatial detail. Benefit: many shots can be simulated in reasonable time for ML data.",
        ],
        font_pt=18,
    )

    add_equation_slide(
        prs,
        "Ballistics: state and equations",
        text_lines=[
            "State vector  y = [x, v, Z, U] :  position, velocity, burned fraction, gas energy.",
            "These four coupled ODEs are integrated per shot with scipy RK45.",
        ],
        latex_lines=[
            r"$\mathrm{Kinematics:}\quad \dfrac{dx}{dt} = v$",
            "",
            r"$\mathrm{Newton\ (projectile):}\quad m\,\dfrac{dv}{dt} = A\,(P - P_{\mathrm{atm}})$",
            "",
            r"$\mathrm{Vieille\ burn:}\quad \dfrac{dZ}{dt} = u_1\, P^{\,n} \quad (Z < 1)$",
            "",
            r"$\mathrm{Energy:}\quad \dfrac{dU}{dt} = q\, m_p\, \dfrac{dZ}{dt}\;-\; P\, A\, v$",
            "",
            r"$\mathrm{Volume:}\quad V = V_0 + A\, x$",
            "",
            r"$\mathrm{Noble\text{-}Abel:}\quad P = \dfrac{R\,\rho\, T}{1 - b\,\rho}"
            r"\quad\mathrm{(fallback:}\ P \approx (\gamma-1)\,U / V\,\mathrm{)}$",
        ],
        eq_filename="eq_ballistics.png",
        eq_fontsize=17,
    )

    add_two_picture_slide(prs, "Single-shot traces (from dummy_shots_data.csv)", "01_pressure_single_shot.png", "02_temperature_single_shot.png")

    add_content_slide(
        prs,
        "Ballistics: implementation notes",
        [
            "Pressure was fixed so the solver does not stick at atmospheric values; Noble–Abel with clipping gives peaks in a sensible range.",
            "Propellant mass is set each shot as nominal mass times the random factor; it does not accumulate across shots.",
            "Blowdown: acceleration must not stop when Z = 1. Gas still expands after burn-out; the code applies force while P > P_atm.",
            "Parameters (V0, Vieille constants, limits) were adjusted so P(t) shows rise, peak, and decay similar to reference interior ballistics curves.",
        ],
        font_pt=18,
    )

    add_content_slide(
        prs,
        "Wear and fatigue models",
        [
            "Bore wear: Archard-type increment from P_max and barrel length, with (P_max − P_atm) scaling and a per-shot cap. Simple scalar model, easy to tune.",
            "Crack growth: Paris law da/dN = C·(ΔK)^m with ΔK from (P_max − P_atm) and √a, plus thresholds and caps in code.",
            "Failure if bore exceeds initial + 0.1 mm or crack exceeds 5 mm. Either mode can end life first.",
            "Analytic laws keep the Monte Carlo loop fast compared with finite-element damage each shot.",
        ],
        font_pt=18,
    )

    add_equation_slide(
        prs,
        "Degradation: equations and RUL label",
        text_lines=[
            "Each shot records P_max, T_max, bore diameter D, crack length a.",
            "Failure if D exceeds initial + 0.1 mm or a exceeds 5 mm.",
        ],
        latex_lines=[
            r"$\mathrm{Archard\ wear:}\quad \Delta D = k \cdot P_{\max} \cdot L \cdot \dfrac{P_{\max} - P_{\mathrm{atm}}}{P_{\max}}\,,\quad D_n = D_{n-1} + \Delta D$",
            "",
            r"$\mathrm{Stress\ intensity:}\quad \Delta K = F\,(P_{\max} - P_{\mathrm{atm}})\,\sqrt{a}$",
            "",
            r"$\mathrm{Paris\ law:}\quad \dfrac{da}{dN} = C\,(\Delta K)^{m}\,,\quad a_n = a_{n-1} + \Delta a$",
            "",
            r"$\mathrm{RUL\ label:}\quad \mathrm{RUL}_n = N_f - n$",
        ],
        eq_filename="eq_degradation.png",
        eq_fontsize=18,
    )

    add_two_picture_slide(prs, "Degradation over life (Monte Carlo CSV)", "03_bore_degradation.png", "04_crack_growth.png")

    add_picture_slide(prs, "End-of-life spread across barrels", "05_failure_distribution.png", width=Inches(7.4), left=Inches(1.15))

    add_content_slide(
        prs,
        "Monte Carlo variation",
        [
            "Each shot multiplies propellant mass by a random factor (clipped Gaussian, about ±2% in the default setup).",
            "Small changes in load change P_max over many shots, so failure shot N_f differs between barrels.",
            "That variation stops the network from fitting a single fixed life curve for all barrels.",
            "Log output uses ASCII-only text so Windows consoles do not fail on Unicode characters.",
        ],
        font_pt=18,
    )

    add_content_slide(
        prs,
        "Preprocessing and labels",
        [
            "Each sample is 50 consecutive shots. Each timestep has 4 inputs: P_max, T_max, D, a. Tensor shape (50, 4) per sample before batching.",
            "The target is RUL at the last shot of the window. Sliding the window by one shot adds one new training row per barrel.",
            "Min–Max scaling is fit on all values of each feature across flattened timesteps, then reshaped to (N, 50, 4) so scale is consistent.",
            "training_sequences.npz stores X and y; the manifest CSV has metadata; scaler.pkl is required at inference with the same scaling.",
        ],
        font_pt=18,
    )

    add_picture_slide(prs, "Network layout (Keras diagram)", "06_lstm_architecture.png", width=Inches(8.0), left=Inches(0.95))

    add_equation_slide(
        prs,
        "LSTM model and training",
        text_lines=[
            "LSTM gates let information persist across many timesteps (unlike plain RNNs).",
            "Architecture: LSTM(64) -> Dropout -> Dense(32, ReLU) -> Dropout -> Dense(1, linear).",
            "Optimizer: Adam with early stopping on validation MAE.",
        ],
        latex_lines=[
            r"$\mathbf{f}_t = \sigma(W_f\,[\mathbf{h}_{t-1},\, \mathbf{x}_t] + b_f)\qquad\mathrm{(forget\ gate)}$",
            "",
            r"$\mathbf{i}_t = \sigma(W_i\,[\mathbf{h}_{t-1},\, \mathbf{x}_t] + b_i)\qquad\mathrm{(input\ gate)}$",
            "",
            r"$\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1}\;+\;\mathbf{i}_t \odot \tanh(W_c\,[\mathbf{h}_{t-1},\, \mathbf{x}_t] + b_c)\qquad\mathrm{(cell\ state)}$",
            "",
            r"$\mathbf{h}_t = \sigma(W_o\,[\mathbf{h}_{t-1},\, \mathbf{x}_t] + b_o)\;\odot\;\tanh(\mathbf{c}_t)\qquad\mathrm{(hidden\ state)}$",
            "",
            r"$\mathrm{Loss\ (MAE):}\quad \mathcal{L} = \dfrac{1}{N}\,\sum_{i=1}^{N} \left|\,\hat{y}_i - y_i\,\right|$",
        ],
        eq_filename="eq_lstm.png",
        eq_fontsize=17,
    )

    add_picture_slide(prs, "Training vs validation loss (saved history JSON)", "lstm_training_loss.png", width=Inches(8.0), left=Inches(0.95))

    add_content_slide(
        prs,
        "Summary of design choices",
        [
            "LPM instead of CFD: needed large numbers of shots per barrel and many barrels.",
            "Archard and Paris instead of FEA each shot: keeps run time small.",
            "Random propellant mass: simple way to vary life between simulated barrels.",
            "LSTM instead of a non-sequence model: shot order matters; permuting the same 50 values would be unphysical.",
        ],
        font_pt=18,
    )

    add_picture_slide(prs, "Cohort view (digital twin CSV)", "10_digital_twin_comparison.png", width=Inches(9.0), left=Inches(0.5))

    add_picture_slide(prs, "Code & file pipeline", "11_data_pipeline.png", width=Inches(8.6), left=Inches(0.7))

    add_content_slide(
        prs,
        "Results (read from your latest run)",
        [
            "Pressure and temperature: rise to a peak, then decay while gas still drives the bullet after burn-out (blowdown).",
            "Degradation plots: bore diameter increases; crack length grows with Paris law; life histogram shows spread across barrels from Monte Carlo.",
            "Training: train and validation MAE should decrease; large gap suggests overfitting (dropout and early stopping reduce that risk).",
            "Use numbers from your current training JSON for the report; figures may change if you change seeds or hyperparameters.",
            "Predicted vs actual RUL scatter: points near the y = x line mean the model tracks the label.",
        ],
        font_pt=18,
    )

    add_content_slide(
        prs,
        "Limitations and scope",
        [
            "RUL labels come from the simulator, not from instrumented range tests. Absolute shot counts are only as good as the physics and damage models.",
            "Random train/test splits by row can put windows from the same barrel in both sets. A stricter test is to hold out whole barrels.",
            "Omitted effects include copper fouling, barrel heating history, and other maintenance factors. This is a student-project scope.",
            "The same pipeline can be reused later with better material data or real telemetry if it becomes available.",
        ],
        font_pt=18,
    )

    add_closing_slide(prs)

    prs.save(OUT)
    n = len(prs.slides)
    print("Wrote:", OUT)
    print("Slide count:", n)
    expected_slides = 23
    if n != expected_slides:
        print(f"WARNING: expected {expected_slides} slides, got", n)


if __name__ == "__main__":
    main()
