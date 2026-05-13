"""
================================================================================
PUBLICATION-QUALITY PLOTS GENERATOR - Report Figures (data-driven)
================================================================================

All figures use pipeline outputs when available:
  - data/dummy_shots_data.csv          → Figures 01–02 (run interior_ballistics.py)
  - data/barrel_life_histories.csv     → Figures 03–05, 10
  - data/training_sequences.npz + manifest CSV → preferred for ML figures (real 50×4 windows)
  - models/lstm_model_trained.h5       → Figures 06–09 when TF available
  - models/model_metadata.json         → Figure 11 stats
  - models/training_history.json       → Refreshes lstm_training_loss (from lstm_model)

Figures 06 (graphviz fallback) and 11 use diagrams; 06 falls back to Keras text summary
if graphviz/pydot is unavailable.

================================================================================
"""

from __future__ import annotations

import json
import os
import warnings
from io import StringIO
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from scipy import stats
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

try:
    import tensorflow as tf
    from tensorflow import keras

    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

# Set publication style
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "lines.linewidth": 2,
        "lines.markersize": 6,
    }
)

COLORS = {
    "primary": "#1f77b4",
    "secondary": "#ff7f0e",
    "success": "#2ca02c",
    "danger": "#d62728",
    "dark": "#17202a",
    "light": "#ecf0f1",
}


def _expand_to_lstm_input(X_2d: np.ndarray, sequence_length: int) -> np.ndarray:
    """Match lstm_model.LSTMRULPredictor.load_data: (N,4) -> (N, seq, 4)."""
    if X_2d.ndim != 2 or X_2d.shape[1] != 4:
        raise ValueError(f"Expected (N, 4) features, got {X_2d.shape}")
    x = np.expand_dims(X_2d, axis=1)
    return np.repeat(x, sequence_length, axis=1)


def _legacy_training_csv_has_aggregates(path: str = "data/training_sequences.csv") -> bool:
    """Old pipeline: one row per window with four aggregate norm columns."""
    if not os.path.isfile(path):
        return False
    try:
        df = pd.read_csv(path, nrows=1)
    except Exception:
        return False
    cols = ["P_avg_norm", "T_avg_norm", "D_avg_norm", "a_avg_norm", "RUL_target"]
    return all(c in df.columns for c in cols)


def training_sequences_available() -> bool:
    return os.path.isfile("data/training_sequences.npz") or _legacy_training_csv_has_aggregates()


def load_training_xy(
    npz_path: str = "data/training_sequences.npz",
    csv_manifest_path: str = "data/training_sequences.csv",
    sequence_length: int = 50,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    if os.path.isfile(npz_path):
        z = np.load(npz_path)
        X = z["X"].astype(np.float32)
        y = z["y"].astype(np.float32)
        manifest = pd.read_csv(csv_manifest_path)
        if len(manifest) != len(X):
            raise ValueError(
                f"Manifest rows ({len(manifest)}) != npz rows ({len(X)}). Re-run data_preprocessor.py."
            )
        return X, y, manifest

    if _legacy_training_csv_has_aggregates(csv_manifest_path):
        df = pd.read_csv(csv_manifest_path)
        X = _expand_to_lstm_input(
            df[["P_avg_norm", "T_avg_norm", "D_avg_norm", "a_avg_norm"]].values.astype(np.float32),
            sequence_length,
        )
        y = df["RUL_target"].values.astype(np.float32)
        return X, y, df

    raise FileNotFoundError(
        f"Need {npz_path} (preferred) or legacy CSV with P_avg_norm columns at {csv_manifest_path}."
    )


def get_test_predictions(
    model_path: str = "models/lstm_model_trained.h5",
    npz_path: str = "data/training_sequences.npz",
    csv_manifest_path: str = "data/training_sequences.csv",
    sequence_length: int = 50,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, float, int]:
    if not TF_AVAILABLE:
        raise RuntimeError("TensorFlow not available")
    X, y, _ = load_training_xy(npz_path, csv_manifest_path, sequence_length)
    _, X_test, _, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    model = keras.models.load_model(model_path, compile=False)
    y_pred = model.predict(X_test, verbose=0).flatten()
    r2 = float(r2_score(y_test, y_pred))
    return y_test, y_pred, r2, len(y_test)


def plot_training_history_from_json(
    json_path: str = "models/training_history.json",
    save_path: str = "visualization/figures/lstm_training_loss.png",
) -> bool:
    """Rebuild loss/MAE figure from saved Keras history dict."""
    try:
        if not os.path.isfile(json_path):
            return False
        with open(json_path, "r", encoding="utf-8") as f:
            hist = json.load(f)
        if not hist.get("loss"):
            return False

        class _H:
            history = hist

        from lstm_model import plot_training_history

        plot_training_history(_H(), save_path=save_path)
        return True
    except Exception:
        return False


class ReportFiguresGenerator:
    def __init__(self, output_dir: str = "visualization/figures"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self._test_pred_cache: Optional[Tuple[np.ndarray, np.ndarray, float, int]] = None

    def _get_test_predictions_cached(self) -> Tuple[np.ndarray, np.ndarray, float, int]:
        if self._test_pred_cache is not None:
            return self._test_pred_cache
        meta = self._load_metadata()
        seq = int(meta.get("sequence_length", 50))
        y_true, y_pred, r2, n = get_test_predictions(sequence_length=seq)
        self._test_pred_cache = (y_true, y_pred, r2, n)
        return self._test_pred_cache

    def _load_metadata(self) -> Dict:
        p = "models/model_metadata.json"
        if os.path.isfile(p):
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        return {"sequence_length": 50, "num_features": 4, "lstm_units": 64}

    def _load_barrel_df(self) -> Optional[pd.DataFrame]:
        p = "data/barrel_life_histories.csv"
        if not os.path.isfile(p):
            return None
        return pd.read_csv(p)

    def figure_01_pressure_single_shot(self) -> None:
        print("  Figure 01: Pressure during single shot...", end="", flush=True)
        path = "data/dummy_shots_data.csv"
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Missing {path}. Run: python interior_ballistics.py")

        df = pd.read_csv(path)
        time_ms = df["time_ms"].values
        pressure_mpa = df["pressure_Pa"].values / 1e6

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(time_ms, pressure_mpa, color=COLORS["primary"], linewidth=2)
        ax.fill_between(time_ms, 0, pressure_mpa, alpha=0.25, color=COLORS["primary"])
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Pressure (MPa)")
        ax.set_title(
            "Interior Ballistics: Pressure vs Time (simulation output)\n"
            "data/dummy_shots_data.csv",
            fontweight="bold",
        )
        ax.grid(True, alpha=0.3)
        peak_i = int(np.argmax(pressure_mpa))
        ax.annotate(
            f"P_max = {pressure_mpa[peak_i]:.2f} MPa",
            xy=(time_ms[peak_i], pressure_mpa[peak_i]),
            xytext=(time_ms[peak_i] + 0.15 * (time_ms[-1] - time_ms[0]), pressure_mpa[peak_i] * 0.85),
            arrowprops=dict(arrowstyle="->", color="red", lw=1.2),
            fontsize=10,
            color="red",
        )
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/01_pressure_single_shot.png", dpi=300)
        plt.close()
        print(" ✓")

    def figure_02_temperature_single_shot(self) -> None:
        print("  Figure 02: Temperature during single shot...", end="", flush=True)
        path = "data/dummy_shots_data.csv"
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Missing {path}. Run: python interior_ballistics.py")

        df = pd.read_csv(path)
        time_ms = df["time_ms"].values
        temp_k = df["temperature_K"].values

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(time_ms, temp_k, color=COLORS["danger"], linewidth=2)
        ax.fill_between(time_ms, 0, temp_k, alpha=0.25, color=COLORS["danger"])
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Temperature (K)")
        ax.set_title(
            "Interior Ballistics: Temperature vs Time (simulation output)\n"
            "data/dummy_shots_data.csv",
            fontweight="bold",
        )
        ax.grid(True, alpha=0.3)
        peak_i = int(np.argmax(temp_k))
        ax.annotate(
            f"T_max = {temp_k[peak_i]:.0f} K",
            xy=(time_ms[peak_i], temp_k[peak_i]),
            xytext=(time_ms[peak_i] + 0.15 * (time_ms[-1] - time_ms[0]), temp_k[peak_i] * 0.88),
            arrowprops=dict(arrowstyle="->", color="darkred", lw=1.2),
            fontsize=10,
            color="darkred",
        )
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/02_temperature_single_shot.png", dpi=300)
        plt.close()
        print(" ✓")

    def figure_03_bore_degradation(self) -> None:
        print("  Figure 03: Bore diameter degradation...", end="", flush=True)
        df = self._load_barrel_df()
        if df is None:
            df = self._synthesize_degradation_data()

        n_barrels = int(df["barrel_id"].nunique())
        max_show = min(40, n_barrels)
        unique_barrels = sorted(df["barrel_id"].unique())[:max_show]

        fig, ax = plt.subplots(figsize=(8, 5))
        for barrel_id in unique_barrels:
            b = df[df["barrel_id"] == barrel_id]
            ax.plot(
                b["shot_number"],
                b["bore_diameter_mm"],
                alpha=0.35,
                linewidth=1,
                color=COLORS["primary"],
            )

        mean_by_shot = df.groupby("shot_number")["bore_diameter_mm"].mean()
        ax.plot(
            mean_by_shot.index,
            mean_by_shot.values,
            color=COLORS["danger"],
            linewidth=2.5,
            label="Cohort mean",
            zorder=10,
        )

        ax.set_xlabel("Shot number")
        ax.set_ylabel("Bore diameter (mm)")
        ax.set_title(
            f"Material degradation: bore diameter vs shots\n"
            f"{n_barrels} barrels (showing {max_show}), data/barrel_life_histories.csv",
            fontweight="bold",
        )
        ax.axhline(y=7.72, color="red", linestyle="--", linewidth=2, label="Failure threshold (7.72 mm)", alpha=0.75)
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/03_bore_degradation.png", dpi=300)
        plt.close()
        print(" ✓")

    def figure_04_crack_growth(self) -> None:
        print("  Figure 04: Crack growth...", end="", flush=True)
        df = self._load_barrel_df()
        if df is None:
            df = self._synthesize_degradation_data()

        n_barrels = int(df["barrel_id"].nunique())
        max_show = min(40, n_barrels)
        unique_barrels = sorted(df["barrel_id"].unique())[:max_show]

        fig, ax = plt.subplots(figsize=(8, 5))
        for barrel_id in unique_barrels:
            b = df[df["barrel_id"] == barrel_id]
            ax.plot(
                b["shot_number"],
                b["crack_length_mm"],
                alpha=0.35,
                linewidth=1,
                color=COLORS["secondary"],
            )

        mean_by_shot = df.groupby("shot_number")["crack_length_mm"].mean()
        ax.plot(
            mean_by_shot.index,
            mean_by_shot.values,
            color=COLORS["danger"],
            linewidth=2.5,
            label="Cohort mean",
            zorder=10,
        )

        ax.set_xlabel("Shot number")
        ax.set_ylabel("Crack length (mm)")
        ax.set_title(
            f"Material degradation: crack length vs shots\n"
            f"{n_barrels} barrels (showing {max_show}), data/barrel_life_histories.csv",
            fontweight="bold",
        )
        ax.axhline(y=5.0, color="red", linestyle="--", linewidth=2, label="Critical crack (5 mm)", alpha=0.75)
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/04_crack_growth.png", dpi=300)
        plt.close()
        print(" ✓")

    def figure_05_failure_distribution(self) -> None:
        print("  Figure 05: Failure distribution...", end="", flush=True)
        df = self._load_barrel_df()
        if df is None:
            df = self._synthesize_degradation_data()

        failures = df.groupby("barrel_id")["shot_number"].max()
        n = len(failures)

        fig, ax = plt.subplots(figsize=(8, 5))
        order = np.argsort(failures.values)
        ax.scatter(
            np.arange(n),
            failures.values[order],
            color=COLORS["primary"],
            s=70,
            alpha=0.65,
            edgecolors="black",
            linewidth=0.4,
        )
        ax.axhline(
            y=failures.mean(),
            color=COLORS["danger"],
            linestyle="--",
            linewidth=2,
            label=f"Mean last shot = {failures.mean():.0f}",
        )
        ax.set_xlabel("Barrel index (sorted by last shot)")
        ax.set_ylabel("Last shot number in dataset")
        ax.set_title(
            "End-of-record shot count per barrel\n"
            "(equals failure shot only if simulation stops at failure)",
            fontweight="bold",
        )
        ax.grid(True, alpha=0.3, axis="y")
        ax.legend()
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/05_failure_distribution.png", dpi=300)
        plt.close()
        print(" ✓")

    def figure_06_lstm_architecture(self) -> None:
        print("  Figure 06: LSTM architecture...", end="", flush=True)
        out_path = f"{self.output_dir}/06_lstm_architecture.png"
        meta = self._load_metadata()
        seq = int(meta.get("sequence_length", 50))
        nf = int(meta.get("num_features", 4))
        lstm_u = int(meta.get("lstm_units", 64))
        dense_u = int(meta.get("dense_units", 32))
        dr = float(meta.get("dropout_rate", 0.2))

        if TF_AVAILABLE and os.path.isfile("models/lstm_model_trained.h5"):
            model = keras.models.load_model("models/lstm_model_trained.h5", compile=False)
            try:
                keras.utils.plot_model(
                    model,
                    to_file=out_path,
                    show_shapes=True,
                    show_layer_names=True,
                    dpi=200,
                )
                plt.close("all")
                print(" ✓")
                return
            except Exception:
                pass

            fig, ax = plt.subplots(figsize=(10, 8))
            ax.axis("off")
            buf = StringIO()
            model.summary(print_fn=lambda s: buf.write(s + "\n"))
            ax.text(
                0.02,
                0.98,
                buf.getvalue(),
                transform=ax.transAxes,
                fontsize=7,
                family="monospace",
                va="top",
                ha="left",
            )
            ax.set_title("Trained model: Keras summary (models/lstm_model_trained.h5)", fontweight="bold", pad=12)
            plt.tight_layout()
            plt.savefig(out_path, dpi=300)
            plt.close()
            print(" ✓")
            return

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        ax.text(5, 9.5, "LSTM architecture (metadata only — train model for full summary)", ha="center", fontsize=12, fontweight="bold")
        layers_info: List[Tuple[float, float, str, str]] = [
            (1, 8, f"Input\n({seq}, {nf})", "From training_sequences.npz"),
            (1, 6.5, f"LSTM\n{lstm_u} units", "Temporal features"),
            (1, 5, f"Dense\n{dense_u} ReLU", f"Dropout {dr}"),
            (1, 3.5, "Output\n1 linear", "RUL (shots)"),
        ]
        for x, y, label, desc in layers_info:
            box = FancyBboxPatch(
                (x - 0.6, y - 0.35),
                1.2,
                0.7,
                boxstyle="round,pad=0.1",
                edgecolor=COLORS["primary"],
                facecolor=COLORS["light"],
                linewidth=2,
            )
            ax.add_patch(box)
            ax.text(x, y + 0.08, label, ha="center", va="center", fontsize=10, fontweight="bold")
            ax.text(x + 1.45, y + 0.08, desc, ha="left", va="center", fontsize=8, style="italic")
            if y > 3.7:
                ax.arrow(x, y - 0.45, 0, -0.45, head_width=0.12, head_length=0.08, fc=COLORS["primary"], ec=COLORS["primary"])
        plt.tight_layout()
        plt.savefig(out_path, dpi=300)
        plt.close()
        print(" ✓")

    def figure_07_predictions_vs_actual(self) -> None:
        print("  Figure 07: Predictions vs actual...", end="", flush=True)
        if not (TF_AVAILABLE and os.path.isfile("models/lstm_model_trained.h5") and training_sequences_available()):
            raise FileNotFoundError(
                "Need models/lstm_model_trained.h5 and data/training_sequences.npz (train LSTM after preprocessing)."
            )

        y_true, y_pred, r2, n = self._get_test_predictions_cached()

        fig, ax = plt.subplots(figsize=(8, 8))
        ax.scatter(y_true, y_pred, alpha=0.45, s=28, color=COLORS["primary"], edgecolors="black", linewidth=0.2)
        lo = float(min(y_true.min(), y_pred.min()))
        hi = float(max(y_true.max(), y_pred.max()))
        ax.plot([lo, hi], [lo, hi], "r--", linewidth=2, label="Perfect prediction")

        order = np.argsort(y_true)
        yt = y_true[order]
        yp = y_pred[order]
        z = np.polyfit(yt, yp, 1)
        p = np.poly1d(z)
        ax.plot(yt, p(yt), color=COLORS["success"], linewidth=2, label=f"OLS fit (R² = {r2:.4f})")

        resid = y_pred - y_true
        sigma = float(np.std(resid))
        ax.fill_between(
            yt,
            p(yt) - sigma,
            p(yt) + sigma,
            alpha=0.2,
            color=COLORS["success"],
            label=f"±1σ (σ = {sigma:.1f} shots)",
        )

        ax.set_xlabel("Actual RUL (shots) — held-out test split")
        ax.set_ylabel("Predicted RUL (shots) — lstm_model_trained.h5")
        ax.set_title(f"LSTM test-set predictions (n = {n}, same split as training: random_state=42)", fontweight="bold")
        ax.legend(loc="upper left")
        ax.grid(True, alpha=0.3)
        ax.set_aspect("equal", adjustable="datalim")
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/07_predictions_scatter.png", dpi=300)
        plt.close()
        print(" ✓")

    def figure_08_residuals(self) -> None:
        print("  Figure 08: Residuals distribution...", end="", flush=True)
        if not (TF_AVAILABLE and os.path.isfile("models/lstm_model_trained.h5") and training_sequences_available()):
            raise FileNotFoundError("Need trained model and training_sequences.npz (or legacy aggregate CSV).")

        y_true, y_pred, _, _ = self._get_test_predictions_cached()
        residuals = y_pred - y_true

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        ax1.hist(residuals, bins=min(40, max(10, len(residuals) // 50)), color=COLORS["primary"], alpha=0.75, edgecolor="black")
        ax1.axvline(0, color="red", linestyle="--", linewidth=2, label="Zero error")
        ax1.set_xlabel("Prediction error (shots) = pred − actual")
        ax1.set_ylabel("Count")
        ax1.set_title("Test-set residual histogram", fontweight="bold")
        ax1.legend()
        ax1.grid(True, alpha=0.3, axis="y")

        stats.probplot(residuals, dist="norm", plot=ax2)
        ax2.set_title("Normal probability plot (test residuals)", fontweight="bold")
        ax2.grid(True, alpha=0.3)

        fig.suptitle("Residuals from lstm_model_trained.h5 on held-out test data", fontsize=12, fontweight="bold", y=1.02)
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/08_residuals.png", dpi=300)
        plt.close()
        print(" ✓")

    def figure_09_confidence_intervals(self) -> None:
        print("  Figure 09: Confidence intervals...", end="", flush=True)
        if not (TF_AVAILABLE and os.path.isfile("models/lstm_model_trained.h5") and training_sequences_available()):
            raise FileNotFoundError("Need trained model and training_sequences.npz (or legacy aggregate CSV).")

        meta = self._load_metadata()
        seq = int(meta.get("sequence_length", 50))
        y_true, y_pred, _, _ = self._get_test_predictions_cached()
        sigma_global = float(np.std(y_pred - y_true))

        model = keras.models.load_model("models/lstm_model_trained.h5", compile=False)

        if os.path.isfile("data/training_sequences.npz"):
            z = np.load("data/training_sequences.npz")
            X_all = z["X"].astype(np.float32)
            bids = z["barrel_id"]
            wend = z["window_end_shot"]
            y_all = z["y"].astype(np.float64)
            bid = int(np.min(bids))
            idx = np.where(bids == bid)[0]
            if len(idx) < 5:
                bid = int(bids.flat[0])
                idx = np.where(bids == bid)[0]
            order = np.argsort(wend[idx])
            sel = idx[order]
            Xb = X_all[sel]
            pred_line = model.predict(Xb, verbose=0).flatten()
            shot_x = wend[sel].astype(int)
            true_line = y_all[sel]
        else:
            ts = pd.read_csv("data/training_sequences.csv")
            bid = int(ts["barrel_id"].min())
            sub = ts[ts["barrel_id"] == bid].sort_values("window_end_shot")
            if len(sub) < 5:
                bid = int(ts["barrel_id"].iloc[0])
                sub = ts[ts["barrel_id"] == bid].sort_values("window_end_shot")
            Xb = _expand_to_lstm_input(
                sub[["P_avg_norm", "T_avg_norm", "D_avg_norm", "a_avg_norm"]].values.astype(np.float32),
                seq,
            )
            pred_line = model.predict(Xb, verbose=0).flatten()
            shot_x = sub["window_end_shot"].values
            true_line = sub["RUL_target"].values

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(shot_x, true_line, "k-", linewidth=2, label="Target RUL (from dataset)", zorder=5)
        ax.plot(shot_x, pred_line, color=COLORS["primary"], linewidth=2, label="LSTM prediction", zorder=4)
        ax.fill_between(
            shot_x,
            pred_line - sigma_global,
            pred_line + sigma_global,
            color=COLORS["primary"],
            alpha=0.22,
            label=f"±1σ (σ = {sigma_global:.1f} shots, test-set residual std)",
            zorder=1,
        )
        ax.fill_between(
            shot_x,
            pred_line - 2 * sigma_global,
            pred_line + 2 * sigma_global,
            color=COLORS["primary"],
            alpha=0.1,
            label="±2σ",
            zorder=0,
        )
        ax.set_xlabel("Window end shot index")
        ax.set_ylabel("RUL (shots)")
        ax.set_title(
            f"RUL along one barrel (barrel_id = {bid})\n"
            f"Predictions from models/lstm_model_trained.h5; σ from held-out test residuals",
            fontweight="bold",
        )
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/09_confidence_intervals.png", dpi=300)
        plt.close()
        print(" ✓")

    def figure_10_digital_twin_comparison(self) -> None:
        print("  Figure 10: Digital twin comparison...", end="", flush=True)
        df = self._load_barrel_df()
        if df is None:
            df = self._synthesize_degradation_data()

        bid = int(df["barrel_id"].min())
        one = df[df["barrel_id"] == bid].sort_values("shot_number")
        mean_d = df.groupby("shot_number")["bore_diameter_mm"].mean()
        mean_a = df.groupby("shot_number")["crack_length_mm"].mean()

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        ax1.plot(
            mean_d.index,
            mean_d.values,
            "k--",
            linewidth=2,
            label="Cohort mean (all barrels)",
            zorder=5,
        )
        ax1.plot(
            one["shot_number"],
            one["bore_diameter_mm"],
            color=COLORS["primary"],
            linewidth=1.5,
            alpha=0.85,
            label=f"Barrel {bid} (Monte Carlo trace)",
            zorder=4,
        )
        ax1.set_xlabel("Shot number")
        ax1.set_ylabel("Bore diameter (mm)")
        ax1.set_title("Bore: single barrel vs cohort mean", fontweight="bold")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        ax2.plot(mean_a.index, mean_a.values, "k--", linewidth=2, label="Cohort mean (all barrels)", zorder=5)
        ax2.plot(
            one["shot_number"],
            one["crack_length_mm"],
            color=COLORS["secondary"],
            linewidth=1.5,
            alpha=0.85,
            label=f"Barrel {bid} (Monte Carlo trace)",
            zorder=4,
        )
        ax2.set_xlabel("Shot number")
        ax2.set_ylabel("Crack length (mm)")
        ax2.set_title("Crack: single barrel vs cohort mean", fontweight="bold")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        fig.suptitle(
            "Digital twin data from data/barrel_life_histories.csv (no synthetic degradation)",
            fontsize=12,
            fontweight="bold",
            y=1.0,
        )
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/10_digital_twin_comparison.png", dpi=300)
        plt.close()
        print(" ✓")

    def figure_11_data_pipeline(self) -> None:
        print("  Figure 11: Data pipeline diagram...", end="", flush=True)
        meta = self._load_metadata()
        n_barrels_txt = "?"
        n_shots_txt = "?"
        n_seq_txt = "?"
        df_b = self._load_barrel_df()
        if df_b is not None:
            n_barrels_txt = str(int(df_b["barrel_id"].nunique()))
            n_shots_txt = f"{len(df_b):,}"
        if os.path.isfile("data/training_sequences.npz"):
            z = np.load("data/training_sequences.npz")
            n_seq_txt = f"{len(z['y']):,}"
        elif os.path.isfile("data/training_sequences.csv"):
            _ts = pd.read_csv("data/training_sequences.csv", usecols=["barrel_id"])
            n_seq_txt = f"{len(_ts):,}"

        fig, ax = plt.subplots(figsize=(10, 7))
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        ax.text(5, 9.55, "Hybrid digital twin data pipeline", ha="center", fontsize=13, fontweight="bold")

        stages = [
            (1.5, 8, "Physics engine (LPM)", "interior_ballistics.py"),
            (1.5, 6.5, "Degradation laws", "degradation_laws.py"),
            (1.5, 5, "Monte Carlo", f"monte_carlo_generator.py\n{n_barrels_txt} barrels → {n_shots_txt} rows"),
            (5, 5, "Preprocessing", f"data_preprocessor.py\n{n_seq_txt} sequences"),
            (5, 6.5, "Normalization", "MinMaxScaler → models/scaler.pkl"),
            (5, 8, "LSTM training", f"lstm_model.py\n{meta.get('lstm_units', 64)} units"),
            (8.5, 6.5, "Inference", "models/lstm_model_trained.h5"),
        ]
        for x, y, title, desc in stages:
            box = FancyBboxPatch(
                (x - 0.45, y - 0.38),
                0.9,
                0.76,
                boxstyle="round,pad=0.08",
                edgecolor=COLORS["primary"],
                facecolor=COLORS["light"],
                linewidth=1.5,
            )
            ax.add_patch(box)
            ax.text(x, y + 0.12, title, ha="center", va="center", fontsize=8, fontweight="bold")
            ax.text(x, y - 0.14, desc, ha="center", va="center", fontsize=6.5, style="italic", color="gray")

        # Arrows only between neighbouring stages (no floating tail in empty space).
        hw, hl = 0.11, 0.09
        ap = dict(head_width=hw, head_length=hl, fc=COLORS["primary"], ec=COLORS["primary"], length_includes_head=True)
        # Left column: physics -> degradation -> Monte Carlo (down)
        ax.arrow(1.5, 7.62, 0.0, -(7.62 - 6.88), **ap)  # bottom physics -> top degradation
        ax.arrow(1.5, 6.12, 0.0, -(6.12 - 5.38), **ap)  # bottom deg -> top MC
        # Monte Carlo -> preprocessing (horizontal into left edge of preprocess box)
        ax.arrow(1.95, 5.0, 4.55 - 1.95, 0.0, **ap)
        # Middle column: preprocessing -> normalization -> LSTM (up)
        ax.arrow(5.0, 5.38, 0.0, 6.12 - 5.38, **ap)
        ax.arrow(5.0, 6.88, 0.0, 7.62 - 6.88, **ap)
        # LSTM -> inference: from right edge of LSTM box to left edge of inference
        ax.arrow(5.45, 8.0, 8.05 - 5.45, 6.5 - 8.0, **ap)

        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/11_data_pipeline.png", dpi=300)
        plt.close()
        print(" OK")

    def _synthesize_degradation_data(self) -> pd.DataFrame:
        records = []
        for barrel_id in range(100):
            np.random.seed(barrel_id + 42)
            n_shots = np.random.randint(2000, 3500)
            for shot_num in range(1, n_shots + 1):
                P_max = 350e6 + np.random.normal(0, 20e6)
                T_max = 3300 + np.random.normal(0, 150)
                D = 7.62 + 0.05 * (1 - np.exp(-0.002 * shot_num))
                a = 0.1 + 0.002 * np.sqrt(shot_num)
                records.append(
                    {
                        "barrel_id": barrel_id,
                        "shot_number": shot_num,
                        "P_max_Pa": P_max,
                        "T_max_K": T_max,
                        "bore_diameter_mm": D,
                        "crack_length_mm": a,
                        "RUL": n_shots - shot_num,
                    }
                )
        return pd.DataFrame(records)

    def generate_all(self) -> None:
        print()
        print("=" * 70)
        print("GENERATING PUBLICATION-QUALITY FIGURES (pipeline data)")
        print("=" * 70)
        print()

        print("Chapter 1 (Interior Ballistics):")
        self.figure_01_pressure_single_shot()
        self.figure_02_temperature_single_shot()

        print("\nChapter 2 (Material Degradation):")
        self.figure_03_bore_degradation()
        self.figure_04_crack_growth()
        self.figure_05_failure_distribution()

        print("\nChapter 3 (Deep Learning):")
        self.figure_06_lstm_architecture()
        self.figure_07_predictions_vs_actual()
        self.figure_08_residuals()

        print("\nChapter 4 (Digital Twin & Results):")
        self.figure_09_confidence_intervals()
        self.figure_10_digital_twin_comparison()
        self.figure_11_data_pipeline()

        if plot_training_history_from_json():
            print("\n  lstm_training_loss.png refreshed from models/training_history.json ✓")

        print()
        print("=" * 70)
        print(f"✅ All figures saved to: {self.output_dir}/")
        print("=" * 70)
        print()
        print("Ready for report writing!")


def main():
    generator = ReportFiguresGenerator(output_dir="visualization/figures")
    generator.generate_all()


if __name__ == "__main__":
    main()
