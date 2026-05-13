# EXECUTION GUIDE - Gun Barrel Digital Twin Project
## Step-by-Step Instructions with Troubleshooting

---

## 🎯 Overview

This guide walks you through executing the complete digital twin pipeline in the correct order.

**Total Runtime**: ~5–10 minutes (depending on number of simulated barrels)

**Output**: 
- CSV files (synthetic data)
- Trained LSTM model (.h5)
- Plots for your report (PNG)
- Prediction results

---

## 📋 Prerequisites

### 1. **Install Python 3.8+**

Check your version:
```bash
python --version
```

### 2. **Set Up Virtual Environment** (Recommended)

```bash
# Create virtual environment
python -m venv venv

# Activate it
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### 3. **Install Dependencies**

```bash
pip install -r 01_DEPENDENCIES.txt
```

Expected output:
```
Successfully installed numpy-1.24.x scipy-1.10.x pandas-2.0.x ...
```

---

## 🚀 Execution Pipeline

### **PHASE 1: Physics Simulation & Synthetic Data Generation**

#### Step 1A: Generate Dummy Ballistics Data (Single Shot)

**Purpose**: Verify the interior ballistics engine works correctly.

```bash
python physics/interior_ballistics.py
```

**What Happens**:
- Solves ODEs for pressure P(t) and temperature T(t) for a 7.62mm NATO round
- Outputs: Single shot trajectory (time, position, velocity, pressure, temperature)
- Expected output file: `data/dummy_shots_data.csv` (~1 MB)

**Expected Output**:
```
time_ms,position_m,velocity_m_s,pressure_Pa,temperature_K
0.0000,0.0000,0.0000,1.2e7,3200
0.0001,0.0015,150.5,1.8e7,3400
0.0002,0.0035,280.2,2.1e7,3500
...
0.7000,0.615,900.0,0.5e7,2800
```

**Troubleshooting**:
- If import error: `pip install scipy numpy pandas`
- If file not created: Check that `data/` directory exists; create if needed

---

#### Step 1B: Generate Complete Barrel Life-Cycle Histories

**Purpose**: Simulate 100 gun barrels from new to failure using physics engine + degradation laws.

```bash
python simulation/monte_carlo_generator.py
```

**What Happens**:
1. **Initialization**: Creates 100 barrels with initial properties:
   - Bore diameter D₀ = 7.62 mm
   - Crack length a₀ = 0.1 mm (micro-flaws)
   - Propellant mass m_p = 42 g (7.62mm NATO standard)

2. **Loop for Each Barrel** (100 iterations):
   - **For each shot** (until failure):
     - Calls interior ballistics engine → calculates P_max, T_max
     - Applies Archard's wear: ΔD = 0.0001 × P_max × barrel_length
     - Applies Paris' fatigue: Δa = 1e-12 × (ΔK)^3.5 where ΔK ∝ √(P_max × a)
     - Updates barrel state
     - Checks failure criteria: D > 7.72 mm (tolerance) OR a > 5 mm (crack critical)
     - Adds ±2% random propellant variation
     - **Saves row to CSV**: [shot_num, P_max, T_max, bore_D, crack_a, RUL]

3. **Output**: `data/barrel_life_histories.csv` (~50 MB)
   - Rows: ~250,000 (100 barrels × ~2500 shots each)
   - Columns: shot_number, P_max, T_max, bore_diameter, crack_length, RUL

**Expected Output** (first 10 rows):
```
barrel_id,shot_number,P_max_Pa,T_max_K,bore_diameter_mm,crack_length_mm,RUL
0,1,1.8e7,3250,7.6203,0.1001,2499
0,2,1.76e7,3210,7.6206,0.1003,2498
0,3,1.82e7,3280,7.6209,0.1005,2497
...
99,2500,1.5e7,3100,7.7199,4.98,0
```

**Expected Runtime**: 2–3 minutes

**Troubleshooting**:
- **Memory error**: Reduce `NUM_BARRELS=50` in `monte_carlo_generator.py`
- **Very slow**: Check CPU usage; normal for physics simulation
- **CSV file empty**: Verify `data/` directory exists and is writable

---

### **PHASE 2: Data Preprocessing for Machine Learning**

#### Step 2: Preprocess Sequences for LSTM Training

**Purpose**: Convert raw shot data into LSTM-ready sequences (sliding window format).

```bash
python ml/data_preprocessor.py
```

**What Happens**:
1. **Read** `barrel_life_histories.csv`
2. **For each barrel**, create sliding windows:
   - Window 1: Shots [1–50] → Target RUL = Total_Shots - 50
   - Window 2: Shots [2–51] → Target RUL = Total_Shots - 51
   - ... continue until end of barrel life
3. **Normalize** all features (P_max, T_max, D, a) to [0, 1] using MinMaxScaler
4. **Save** to `data/training_sequences.csv`

**Why Sliding Windows?**
- LSTM needs fixed-length input sequences
- A window of 50 shots captures "recent degradation state"
- Sliding ensures we maximize training data (1 barrel → 2450 sequences, not just 1)

**Expected Output**: `data/training_sequences.csv` (~30 MB)
- Rows: ~500,000 sequences (100 barrels × 2450 windows per barrel)
- Columns: [P_avg, T_avg, D_avg, a_avg, RUL_target]
- Normalized to [0, 1] range

**Example**:
```
P_avg_norm,T_avg_norm,D_avg_norm,a_avg_norm,RUL_target
0.85,0.92,0.02,0.01,2450
0.83,0.91,0.021,0.012,2449
...
```

**Expected Runtime**: 30–60 seconds

**Troubleshooting**:
- **"barrel_life_histories.csv not found"**: Run Step 1B first
- **Memory error**: Process in chunks (see commented code in `data_preprocessor.py`)

---

### **PHASE 3: Deep Learning - Train LSTM Model**

#### Step 3: Train LSTM Network

**Purpose**: Train an LSTM to learn the temporal degradation patterns and predict RUL.

```bash
python ml/lstm_model.py
```

**What Happens**:
1. **Load** `training_sequences.csv`
2. **Split data**: 80% train, 20% validation (random split)
3. **Build LSTM model**:
   - Input layer: (None, 50, 4) — 50-shot window, 4 features
   - LSTM layer: 64 units, tanh activation, return_sequences=False
   - Dropout: 0.2 (prevents overfitting)
   - Dense layer: 32 units, ReLU
   - Output layer: 1 unit, linear (for regression)
4. **Compile**: 
   - Optimizer: Adam (learning rate 0.001)
   - Loss: Mean Absolute Error (MAE)
5. **Train**:
   - Epochs: 100
   - Batch size: 32
   - Callbacks: EarlyStopping (stops if val_loss doesn't improve for 10 epochs)
6. **Evaluate**:
   - Compute test MAE, RMSE, R²
7. **Save**:
   - Model weights: `models/lstm_model_trained.h5`
   - Hyperparameters & metrics: `models/model_metadata.json`
   - Training history: `logs/training_log.txt`

**Why LSTM?**
- Captures temporal dependencies (shot N depends on shot N-1)
- Learns non-linear degradation patterns
- Industry standard for sequence prediction
- Better than simple regression (which ignores history)

**Expected Output**:
```
Epoch 1/100
Loss: 125.34 | Val Loss: 118.92
Epoch 2/100
Loss: 98.76 | Val Loss: 105.43
...
Epoch 100/100
Loss: 35.21 | Val Loss: 38.45

Test Results:
MAE: 42.3 shots
RMSE: 65.1 shots
R²: 0.92
```

**Expected Runtime**: 3–5 minutes (GPU: 30–60 seconds)

**Troubleshooting**:
- **CUDA error**: Use CPU instead (set `CUDA_VISIBLE_DEVICES=-1` before running)
- **Memory error**: Reduce `batch_size=16` or `LSTM_units=32`
- **Very high loss**: Check that `training_sequences.csv` is normalized

---

### **PHASE 4: Visualization & Report Figures**

#### Step 4: Generate Publication-Quality Plots

**Purpose**: Create 12+ figures for your 40-page report (Chapters 1–4).

```bash
python visualization/plots_generator.py
```

**What Generates**:

1. **Interior Ballistics (Chapter 1)**
   - Pressure vs. time (single shot)
   - Temperature vs. time (single shot)
   - Pressure vs. bore position
   - Energy profile during combustion

2. **Material Degradation (Chapter 2)**
   - Bore diameter increase over shot count (100 barrels)
   - Crack length growth over shot count (100 barrels)
   - Wear rate (ΔD/shot) vs. pressure
   - Fatigue crack growth rate vs. pressure
   - Failure scatter plot (when each barrel failed)

3. **Deep Learning (Chapter 3)**
   - LSTM architecture diagram
   - Training loss vs. validation loss (learning curves)
   - Feature importance (correlation heatmap)
   - Prediction histogram (actual vs. predicted RUL)

4. **Digital Twin Results (Chapter 4)**
   - Predicted vs. actual RUL (scatter with R² line)
   - Residuals distribution (error analysis)
   - Confidence intervals (±1σ, ±2σ bands)
   - Digital twin vs. real degradation curves (1 barrel highlighted)

**Expected Output**: `visualization/figures/`
- `01_pressure_curve.png`
- `02_temperature_curve.png`
- `03_bore_degradation.png`
- `04_crack_growth.png`
- `05_training_loss.png`
- `06_predictions_scatter.png`
- `07_residuals_distribution.png`
- ... and 5 more

All in **300 DPI, publication quality**, ready for copy-paste into your report.

**Expected Runtime**: 2–3 minutes

**Troubleshooting**:
- **"models/lstm_model_trained.h5 not found"**: Run Step 3 first
- **Matplotlib warning**: Safe to ignore; plots still generated

---

### **PHASE 5 (OPTIONAL): Real-Time Dashboard**

#### Step 5: Launch Interactive Dashboard

**Purpose**: Monitor a live barrel degradation in real-time (optional, for presentation).

```bash
python visualization/dashboard.py
```

**Features**:
- Real-time pressure/temperature curves
- Live bore diameter and crack growth visualization
- Current RUL prediction with confidence interval
- Shot-by-shot monitoring

Press `Ctrl+C` to stop.

---

## 📊 Expected Final Directory Structure

After all steps, you'll have:

```
gun_barrel_digital_twin/
├── data/
│   ├── dummy_shots_data.csv              (1 MB)
│   ├── barrel_life_histories.csv         (50 MB)
│   └── training_sequences.csv            (30 MB)
│
├── models/
│   ├── lstm_model_trained.h5             (500 KB)
│   └── model_metadata.json               (5 KB)
│
├── logs/
│   ├── simulation_log.txt                (10 KB)
│   └── training_log.txt                  (50 KB)
│
├── visualization/
│   └── figures/
│       ├── 01_pressure_curve.png
│       ├── 02_temperature_curve.png
│       ├── 03_bore_degradation.png
│       ├── ...
│       └── 12_confidence_intervals.png
│
└── [All .py source files]

Total Size: ~85 MB
```

---

## ✅ Validation Checklist

After running all steps, verify:

- [ ] `dummy_shots_data.csv` exists and has ~1000 rows
- [ ] `barrel_life_histories.csv` exists and has ~250k rows
- [ ] `training_sequences.csv` exists and has ~500k rows
- [ ] `lstm_model_trained.h5` exists (~500 KB)
- [ ] `model_metadata.json` shows MAE < 100 shots
- [ ] `figures/` folder has 12+ PNG files
- [ ] `training_log.txt` shows decreasing loss over epochs
- [ ] All plots render with visible degradation curves

---

## 🐛 Troubleshooting Quick Reference

| Error | Solution |
|-------|----------|
| `ModuleNotFoundError: No module named 'tensorflow'` | Run `pip install tensorflow` |
| `MemoryError: Unable to allocate...` | Reduce number of barrels or batch size |
| `FileNotFoundError: data/barrel_life_histories.csv` | Run Steps 1A and 1B first |
| `CUDA out of memory` | Use CPU: `export CUDA_VISIBLE_DEVICES=-1` |
| `Plots not rendering` | Install Tkinter: `apt install python3-tk` (Linux) |
| Very slow execution | Check CPU temp/load; reduce `NUM_BARRELS=50` |

---

## 📈 Expected Performance Metrics

After completing all steps:

- **Data Generation**: 100 barrels, ~2500 shots each = 250k records ✓
- **LSTM Accuracy**: MAE = 40–60 shots, R² = 0.90–0.95 ✓
- **Inference Speed**: <10 ms per prediction ✓
- **Model Size**: ~500 KB (deployable) ✓

---

## 🎓 What Each Step Contributes to Your Report

| Step | Contributes to Report Section |
|------|-------------------------------|
| 1A, 1B | Chapter 1 (Interior Ballistics) + Chapter 2 (Degradation) |
| 2 | Data Preparation discussion |
| 3 | Chapter 3 (LSTM Architecture & Training) |
| 4 | Chapter 4 (Results & Visualization) |
| 5 | Appendix (Dashboard Demo) |

---

## 🚀 Advanced Options

### **Adjust Simulation Parameters**

Edit `simulation/monte_carlo_generator.py`:
```python
NUM_BARRELS = 100           # Increase for more robust training
SHOT_LIMIT = 5000           # Limit shots per barrel
PROPELLANT_JITTER = 0.02    # ±2% variability
```

### **Change LSTM Hyperparameters**

Edit `ml/lstm_model.py`:
```python
LSTM_UNITS = 64             # Hidden layer size
WINDOW_SIZE = 50            # Sequence length
EPOCHS = 100                # Training iterations
BATCH_SIZE = 32             # Batch size
```

### **Use Different Shell Type**

Edit any script and change shell:
```python
shell = Shell_762NATO()  # Change to Shell_50BMG(), Shell_338LM(), etc.
```

---

## 📞 Next Steps

1. ✅ Run all 5 steps in order
2. ✅ Collect CSV + PNG outputs
3. ✅ Review plots in report drafting software
4. ✅ Write 40-page report using figures + explanations
5. ✅ Cite each figure with physics/ML justification

---

**Happy Research! 🔬**
