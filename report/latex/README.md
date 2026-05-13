# LaTeX 40-page style report

## Contents

- `main.tex` — root document, packages, front matter, bibliography stub.
- `chapters/ch00_errors.tex` — **error budget first** (metrics, propagation, checklist).
- `chapters/ch01_ballistics.tex` — ~10-page block: LPM, Noble–Abel, burn, numerics, validation, figures 01–02.
- `chapters/ch02_materials.tex` — ~10-page block: Archard, Paris, coupling, figures 03–05.
- `chapters/ch03_lstm.tex` — ~10-page block: formulation, architecture, training, figures 06 + `lstm_training_loss.png`.
- `chapters/ch04_results.tex` — ~10-page block: pipeline, metrics, figures 07–11, roadmap.
- `chapters/appendix_data.tex` — artifact table + build instructions.

## Build

### Option A — Tectonic (bundles TeX; no MiKTeX install)

A portable Windows binary was used successfully from `report/latex/_tectonic/tectonic.exe`:

```powershell
cd report\latex
.\_tectonic\tectonic.exe --outdir . main.tex
```

This writes `main.pdf` in the same folder. A copy for submission is kept at `report/Gun_Barrel_Digital_Twin_Full_Report.pdf`.

### Option B — pdfLaTeX (TeX Live / MiKTeX)

From `report/latex`:

```bash
pdflatex main.tex
pdflatex main.tex
```

Figures resolve to `../../visualization/figures/` under the project root. Run `interior_ballistics.py` and `plots_generator.py` first so PNGs exist.

## Page count note

Actual page count depends on local compilation, float placement, and whether high-resolution figures are included. To **push toward $\sim$40 pages**, you can:

- Set `\usepackage{setspace}\onehalfspacing` in `main.tex`.
- Add `\appendix` extra sections (derivations, long tables of parameters per shot).
- Include more bibliography and discussion.

The narrative structure matches **10 + 10 + 10 + 10** technical blocks plus an upfront error chapter.
