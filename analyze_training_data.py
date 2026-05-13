"""
Quick sanity checks for physics-driven CSVs used by the LSTM pipeline.

Run from project root:
  python analyze_training_data.py

Reads:
  data/dummy_shots_data.csv   (single-shot interior trace)
  data/barrel_life_histories.csv  (Monte Carlo per-shot extrema)
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd


def _describe_series(name: str, s: pd.Series) -> None:
    s = pd.to_numeric(s, errors="coerce").dropna()
    if s.empty:
        print(f"  {name}: (empty)")
        return
    print(f"  {name}: min={s.min():.6g}  max={s.max():.6g}  mean={s.mean():.6g}  std={s.std():.6g}")


def analyze_dummy_shots(path: str = "data/dummy_shots_data.csv") -> bool:
    print("\n=== dummy_shots_data.csv (single-shot P(t), T(t)) ===")
    if not os.path.isfile(path):
        print(f"  Missing: {path}  (run: python interior_ballistics.py)")
        return False
    df = pd.read_csv(path)
    for col in ["pressure_Pa", "temperature_K", "velocity_m_s"]:
        if col in df.columns:
            _describe_series(col, df[col])
    p = df["pressure_Pa"]
    pmax, pmin = float(p.max()), float(p.min())
    print(f"  Pressure span: {(pmax - pmin) / 1e6:.3f} MPa (max={pmax/1e6:.2f} MPa)")
    if pmax < 5e6:
        print("  [!] Peak pressure looks like near-atmospheric — check interior_ballistics.")
    elif pmax < 150e6:
        print("  [i] Peak pressure is low vs typical rifle peak (~300 MPa) but may be OK for a reduced model.")
    return True


def analyze_barrel_histories(path: str = "data/barrel_life_histories.csv") -> bool:
    print("\n=== barrel_life_histories.csv (Monte Carlo features + RUL) ===")
    if not os.path.isfile(path):
        print(f"  Missing: {path}  (run: python monte_carlo_generator.py)")
        return False
    df = pd.read_csv(path)
    n_barrels = int(df["barrel_id"].nunique()) if "barrel_id" in df.columns else 0
    print(f"  Rows: {len(df):,}  Barrels: {n_barrels}")
    for col in ["P_max_Pa", "T_max_K", "bore_diameter_mm", "crack_length_mm", "RUL"]:
        if col in df.columns:
            _describe_series(col, df[col])

    p = pd.to_numeric(df["P_max_Pa"], errors="coerce")
    print(f"  P_max unique values (approx): {p.nunique():,}")
    if p.nunique() <= 3 and len(p) > 100:
        print("  [!] P_max is almost constant — LSTM gets little pressure signal across shots.")

    # Correlation: features vs RUL (linear hint)
    sub = df[["P_max_Pa", "T_max_K", "bore_diameter_mm", "crack_length_mm", "RUL"]].dropna()
    if len(sub) > 50:
        corr = sub.corr()["RUL"].drop("RUL")
        print("  Pearson corr(feature, RUL):")
        for k, v in corr.items():
            print(f"    {k:22s} {v:+.4f}")

    # Per-barrel drift of bore (first vs last shot)
    if n_barrels > 0 and "shot_number" in df.columns:
        bid = int(df["barrel_id"].iloc[0])
        one = df[df["barrel_id"] == bid].sort_values("shot_number")
        if len(one) >= 2:
            d0 = float(one["bore_diameter_mm"].iloc[0])
            d1 = float(one["bore_diameter_mm"].iloc[-1])
            print(f"  Example barrel {bid}: bore_mm first={d0:.4f} last={d1:.4f} (delta={d1-d0:.4f})")

    print("\n  LSTM notes:")
    print("    - Training uses sliding 50-shot windows of [P_max,T_max,D,a] per timestep.")
    print("    - If P_max and geometry barely change, RUL ≈ countdown and R² stays poor.")
    return True


def main() -> int:
    root = os.path.dirname(os.path.abspath(__file__))
    os.chdir(root)
    ok1 = analyze_dummy_shots()
    ok2 = analyze_barrel_histories()
    return 0 if (ok1 or ok2) else 1


if __name__ == "__main__":
    sys.exit(main())
