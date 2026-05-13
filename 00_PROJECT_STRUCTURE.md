# Gun Barrel Digital Twin - Remaining Useful Life Prediction
## Complete Project Structure & Execution Guide

---

## 📋 Project Overview

This project implements a **Hybrid Digital Twin** for predicting the Remaining Useful Life (RUL) of gun barrels using:
- **Phase 1 (Physics Engine)**: Lumped-Parameter Interior Ballistics Model
- **Phase 2 (Degradation)**: Archard's Wear & Paris' Fatigue Laws
- **Phase 3 (Data Generation)**: Monte Carlo Life-Cycle Simulation
- **Phase 4 (Prognostics)**: LSTM Deep Learning Network

**Total Expected Report Length**: 40 pages
- 10 pages: Interior Ballistics Physics
- 10 pages: Material Degradation Laws
- 10 pages: Deep Learning Architecture & LSTM
- 10 pages: Results, Digital Twin Analysis & Validation

---

## 📁 File Structure & Purposes

```
gun_barrel_digital_twin/
├── 00_PROJECT_STRUCTURE.md          (This file - Architecture guide)
├── 01_DEPENDENCIES.txt              (Python packages required)
│
├── physics/
│   ├── interior_ballistics.py       (LPM: Pressure & Temperature simulation)
│   ├── degradation_laws.py          (Archard's & Paris' Laws for wear/fatigue)
│   └── shell_database.py            (Shell specifications database)
│
├── simulation/
│   ├── digital_twin.py              (Main Digital Twin life-cycle loop)
│   ├── monte_carlo_generator.py     (Synthetic data generation with variability)
│   └── failure_detector.py          (Failure criteria logic)
│
├── ml/
│   ├── lstm_model.py                (LSTM architecture & training)
│   ├── data_preprocessor.py         (Sequence generation for LSTM input)
│   └── rul_predictor.py             (Inference on trained models)
│
├── visualization/
│   ├── plots_generator.py           (Matplotlib plots for report figures)
│   └── dashboard.py                 (Real-time monitoring dashboard)
│
├── data/
│   ├── dummy_shots_data.csv         (Synthetic ballistics data)
│   ├── barrel_life_histories.csv    (Complete run-to-failure trajectories)
│   └── training_sequences.csv       (Preprocessed LSTM input sequences)
│
├── models/
│   ├── lstm_model_trained.h5        (Trained LSTM weights)
│   └── model_metadata.json          (Hyperparameters & performance metrics)
│
├── logs/
│   ├── simulation_log.txt           (Execution traces & results)
│   └── training_log.txt             (LSTM training history)
│
└── EXECUTION_GUIDE.md               (Step-by-step run instructions)
```

---

## 🧬 Why Each File Exists

### **Physics Layer**
| File | Purpose | Why This Approach |
|------|---------|-------------------|
| `interior_ballistics.py` | Solves ODEs for P(t), T(t) per shot | LPM: Millisecond solve time vs. CFD hours. Enables large-scale simulation. |
| `degradation_laws.py` | Archard's wear + Paris' fatigue | Closed-form equations (no FEA needed). Industry-standard. Pure Python. |
| `shell_database.py` | Shell specs (propellant mass, bore, etc.) | Modular: swap shells without code changes. Realistic parameters. |

### **Simulation Layer**
| File | Purpose | Why This Approach |
|------|---------|-------------------|
| `digital_twin.py` | Orchestrates physics → degradation loop | Single-responsibility: manages barrel health state across shots. |
| `monte_carlo_generator.py` | Generates 100s of synthetic lifespans | Variability (±2% propellant jitter) ≈ real-world randomness. Creates training dataset. |
| `failure_detector.py` | Defines failure criteria | Separates concern: when barrel is "dead" (bore diameter or crack size). |

### **ML Layer**
| File | Purpose | Why This Approach |
|------|---------|-------------------|
| `lstm_model.py` | LSTM + Dense regression network | LSTM captures temporal degradation patterns (shot N depends on shot N-1). Non-linear, history-aware RUL prediction. |
| `data_preprocessor.py` | Converts raw shots → windowed sequences | LSTM requires fixed-length sequences. Sliding window of last 50 shots → RUL target. |
| `rul_predictor.py` | Load trained model + predict on new barrels | Inference layer for operational deployment. |

### **Data & Visualization**
| File | Purpose | Why This Approach |
|------|---------|-------------------|
| `dummy_shots_data.csv` | Raw ballistics output (1 row = 1 shot) | Seeds the ML pipeline. Realistic synthetic data from physics engine. |
| `barrel_life_histories.csv` | Run-to-failure trajectories (100 barrels, N shots each) | Used to train LSTM. Each row = a shot during a barrel's life. |
| `training_sequences.csv` | Preprocessed [P_avg, T_avg, D, a, RUL] sequences | Direct LSTM input. Each row = a 50-shot window. |
| `lstm_model_trained.h5` | Serialized trained model weights | Reproducible inference. Port to deployment. |
| `plots_generator.py` | Matplotlib figures (P/T curves, wear progression, loss curves) | Report visuals (10+ figures). Publication-quality. |

---

## 🔄 Data Flow (The "Big Picture")

```
Step 1: PHYSICS ENGINE (interior_ballistics.py)
        ├─ User selects shell type (7.62mm NATO rifle, etc.)
        ├─ LPM solves ODEs: dx/dt=v, dv/dt=(A*P)/m, dZ/dt=u1*P^n, dU/dt=...
        ├─ Output: P_max, T_max for that single shot
        └─ Time per shot: ~0.5 ms

Step 2: HEALTH UPDATE (degradation_laws.py)
        ├─ Archard's Law: ΔD = k * P_max * L_barrel
        ├─ Paris' Law: da/dN = C * (ΔK)^m
        └─ Update barrel state: [bore_diameter, crack_length]

Step 3: MONTE CARLO LOOP (monte_carlo_generator.py)
        ├─ Simulate 100 barrels
        ├─ Each barrel: repeat Steps 1-2 until failure (D > D_max or a > a_crit)
        ├─ Add shot-to-shot variability: propellant_mass *= (1 + random[-0.02, +0.02])
        ├─ Save: barrel_life_histories.csv (e.g., 100 barrels × 2500 shots = 250k rows)
        └─ Time for full dataset: ~30 seconds

Step 4: PREPROCESSING (data_preprocessor.py)
        ├─ Read barrel_life_histories.csv
        ├─ For each barrel, create sliding windows:
        │   └─ [Shot 1-50] → RUL = Total_Life - 50
        │   └─ [Shot 2-51] → RUL = Total_Life - 51
        │   └─ [Shot 3-52] → RUL = Total_Life - 52
        │   ... and so on
        ├─ Normalize features (P_avg, T_avg, D, a) to [0, 1]
        └─ Save: training_sequences.csv (~5000-10000 sequences)

Step 5: LSTM TRAINING (lstm_model.py)
        ├─ Load training_sequences.csv
        ├─ Input: 50-shot sequences (4 features each) → (50, 4) tensor
        ├─ LSTM layer (hidden=64) learns temporal patterns
        ├─ Dense layer outputs scalar RUL prediction
        ├─ Loss: Mean Absolute Error (MAE)
        ├─ Train: 100 epochs, batch_size=32, validation_split=0.2
        └─ Save: lstm_model_trained.h5 (~1-2 MB)

Step 6: PREDICTION (rul_predictor.py)
        ├─ Load trained model
        ├─ User provides: "My barrel has shot [P_1, T_1, D, a], [P_2, T_2, D, a], ... [P_50, T_50, D, a]"
        ├─ Model predicts: RUL = 142 shots remaining
        └─ Confidence interval available via Monte Carlo dropout

Step 7: VISUALIZATION (plots_generator.py)
        ├─ Interior Ballistics: P(t) & T(t) curves for each shot
        ├─ Degradation: bore diameter vs. cycle, crack length vs. cycle
        ├─ LSTM Loss: training vs. validation curves
        ├─ Predictions: scatter plot (predicted vs. actual RUL)
        ├─ Residuals: error distribution
        └─ Generates 12+ publication-quality figures for report
```

---

## ⚙️ System Requirements

- **Python**: 3.8+
- **OS**: Windows, macOS, Linux
- **RAM**: 4 GB minimum (8 GB recommended)
- **Disk Space**: ~500 MB (code + data + models)
- **No external software required** (CFD, FEA, MATLAB)

---

## 📦 Dependencies

All pure Python. Install via pip:

```bash
numpy             # Numerical computing
scipy             # ODE solvers (solve_ivp)
pandas            # Data frames
matplotlib        # Plotting
scikit-learn      # Preprocessing (scaling)
tensorflow/keras  # LSTM model (or PyTorch)
```

See `01_DEPENDENCIES.txt` for exact versions.

---

## 🚀 Quick Start (5 minutes)

```bash
# 1. Install dependencies
pip install -r 01_DEPENDENCIES.txt

# 2. Generate synthetic data (physics simulation)
python simulation/monte_carlo_generator.py

# 3. Preprocess for LSTM
python ml/data_preprocessor.py

# 4. Train LSTM model
python ml/lstm_model.py

# 5. Generate plots for report
python visualization/plots_generator.py

# 6. (Optional) Real-time dashboard
python visualization/dashboard.py
```

---

## 📊 Expected Results

- **Simulated Barrels**: 100
- **Shots per Barrel**: 2000–3500 (until failure)
- **Total Rows**: ~250,000 ballistics records
- **LSTM Training Sequences**: ~5,000–10,000
- **Model Accuracy (MAE)**: ~50–80 shots error
- **Inference Time**: <10 ms per prediction

---

## 📈 Report Mapping

Each file contributes directly to your 40-page report:

| Section | Files Used | Pages |
|---------|-----------|-------|
| **Ch 1: Interior Ballistics** | `interior_ballistics.py`, `plots_generator.py` | 10 |
| **Ch 2: Material Degradation** | `degradation_laws.py`, `plots_generator.py` | 10 |
| **Ch 3: Deep Learning** | `lstm_model.py`, `plots_generator.py` | 10 |
| **Ch 4: Digital Twin & Results** | All files, `plots_generator.py` | 10 |

---

## 🎯 Why This Architecture Works

1. **Modular**: Each layer (physics, simulation, ML) is independent.
2. **Scalable**: Add new shell types without rewriting physics.
3. **Pure Python**: No heavy software dependencies (no MATLAB, ABAQUS, CFD tools).
4. **Research-Grade**: Based on published models (Archard, Paris, LSTM).
5. **Reproducible**: All randomness seeded. Results are deterministic.
6. **Fast**: Physics engine runs in ~2-3 minutes for 100 barrel lifespans.

---

## 📝 Next Steps

1. Read `EXECUTION_GUIDE.md` for step-by-step instructions.
2. Review each `.py` file for detailed comments explaining physics & code.
3. Run scripts in order (Step 1 → Step 7 above).
4. Collect outputs (CSV, plots, model) for your 40-page report.

---

**Author**: Digital Twin Research Project  
**Date**: 2026  
**License**: Academic Use
