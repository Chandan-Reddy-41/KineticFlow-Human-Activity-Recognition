# KineticFlow: Human Activity Recognition Pipeline

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![TensorFlow 2.16](https://img.shields.io/badge/TensorFlow-2.16-orange.svg)](https://tensorflow.org)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.5.0-green.svg)](https://scikit-learn.org/)
[![Pytest Certified](https://img.shields.io/badge/tests-pytest--passed-brightgreen.svg)](https://docs.pytest.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)

An end-to-end, highly decoupled Deep Learning production pipeline that classifies human physical activities (**Walking 🚶 vs. Running 🏃**) using tri-axial wearable inertial sensor telemetry. Built with enterprise-grade software engineering constraints, this architecture features strict structural allowlists, data leakage guardrails, and an automated pipeline validation suite.

---

## 🎯 Project Overview

This system trains an optimized **Multi-Layer Neural Network (MLNN)** wrapped via `SciKeras` that processes streamable wrist-mounted accelerometer and gyroscope readings to classify physical exertion patterns in real time.

### Core Specifications
* **Dataset Size:** ~88,000 sensor telemetry footprints balanced symmetrically (~50% Walk / 50% Run).
* **Data Split:** 80% / 20% stratified partition to preserve class distributions across evaluations.
* **Production Integrity:** Custom classes inherit cleanly from Scikit-Learn mixins to freeze engineering parameters during fitting, preventing validation data from leaking into the training cycles.

---

## 🏗️ System Architecture & Modular Design

The codebase strictly adheres to the **Single Responsibility Principle (SRP)**, completely decoupling ingestion, feature engineering, network graph configuration, optimization, and automated verification loops:

```text
KineticFlow-Human-Activity-Recognition/
│
├── data/                             # Adaptive local storage caching target directory
│   └── historical_sensor_data.csv    
│
├── models/                           # Production serialization output home (Ignored by Git)
│   ├── best_model.keras              # Frozen trained ANN model graph weights
│   └── preprocessor.pkl              # Serialized production preprocessor instance object
│
├── reports/                          # Automatically compiled performance analytics
│   ├── classification_report.txt     # Precision, recall, and F1-score matrices
│   ├── confusion_matrix.png          # Visual breakdown of true vs. predicted classes
│   ├── training_history_curves.png   # Optimization convergence curves (Loss/Accuracy)
│   └── auc_roc_curve.png             # Threshold classification discrimination boundary
│
├── src/                              # Decoupled core logical engineering modules
│   ├── __init__.py                   # Package identifier for explicit module tracking
│   ├── data_loader.py                # Multi-priority file caching ingestion controller
│   ├── preprocessor.py               # Case-insensitive schema-enforcing feature engine
│   ├── model.py                      # Multi-Layer Artificial Neural Network architecture
│   ├── trainer.py                    # Optimization orchestrator & adaptive callback hooks
│   └── evaluator.py                  # Analytical tracking artifact generation engine
│
├── tests/                            # Automated unit & system verification suite
│   ├── test_final_model.py           # Layer dimension boundary test assertions
│   ├── test_model.py                 # Neural output behavioral test assertions
│   └── test_preprocessor.py          # State tracking and metadata transform assertions
│
├── config.py                         # Centralized configuration variable settings hub
├── main.py                           # Application execution orchestrator script
├── pytest.ini                        # Automated testing configuration manifest
└── requirements.txt                  # Strict environment dependency package manifest

```

---

## 🧠 Core Engineering Wins

* **Strict Feature Schema Guards:** The `SensorPreprocessor` handles incoming raw data case-insensitively, automatically strips formatting whitespaces, and enforces a strict structural column order. Unexpected columns passed during inference are discarded, ensuring model matrix shapes match perfectly.
* **Adaptive Multi-Priority Data Ingestion Layer:** The `DataLoader` searches paths recursively using file-system patterns. It searches for local configurations first, scans cache locations next, and falls back to dynamic web archive fetching loops if local tables are missing.
* **Dynamic Network Architecture Adaptation:** Rather than relying on rigid dimensional hard-coding, the layer computes the input vector depth directly from the centralized configuration state parameters using `meta["n_features_in_"]`, ensuring automated verification loops adjust seamlessly to feature modifications.
* **Callback-Driven Graph Stabilization:** Integrates active monitoring parameters using `EarlyStopping` alongside `ReduceLROnPlateau` to monitor validation loss trends, adapt training step sizes during plateaus, and roll back weights to prevent overfitting.

---

## 🔬 Model Architecture & Inputs

### Feature Space Layout

The model processes a 10-dimensional input space consisting of raw telemetry augmented by computed kinetics:

1. `wrist`: Hand tracking position designation (0 = Left, 1 = Right).
2. `acceleration_x / y / z`: Raw 3-axis accelerometer forces.
3. `gyro_x / y / z`: Raw 3-axis gyroscope angular velocities.
4. `accel_magnitude` *(Engineered)*: $\sqrt{a_x^2 + a_y^2 + a_z^2}$ — absolute movement intensity.
5. `gyro_magnitude` *(Engineered)*: $\sqrt{g_x^2 + g_y^2 + g_z^2}$ — absolute rotation velocity.
6. `accel_jerk` *(Engineered)*: Row-by-row change in `accel_magnitude` — rate of sudden kinetic acceleration changes.

### Network Graph Geometry

```text
Input (10) ➔ Dense (128, ReLU) ➔ BatchNorm ➔ Dropout (0.30)
           ➔ Dense (64,  ReLU) ➔ BatchNorm ➔ Dropout (0.30)
           ➔ Dense (32,  ReLU) ➔ Dropout (0.20)
           ➔ Dense (1, Sigmoid)

```

---

## ⚡ Setup, Installation & Execution

Follow these steps to deploy and run this project locally within an isolated virtual environment:

### 1. Project Installation

```powershell
# Clone the repository structure
git clone [https://github.com/Chandan-Reddy-41/KineticFlow-Human-Activity-Recognition.git](https://github.com/Chandan-Reddy-41/KineticFlow-Human-Activity-Recognition.git)
cd KineticFlow-Human-Activity-Recognition

# Establish an isolated virtual environment
python -m venv venv

# Activate the virtual environment (Windows PowerShell)
.\venv\Scripts\Activate.ps1

# Install the exact dependency package manifest
pip install -r requirements.txt

```

### 2. Data Setup & Ingestion

The pipeline adapts dynamically to your local storage. To configure data manually:

1. Create a folder named `data/` in the root directory.
2. Place your extracted source data file named `historical_sensor_data.csv` inside it.
3. When you execute the pipeline, it will automatically detect the local file, skip network operations, and print: `📦 Local data cache detected. Skipping download step.`

### 3. Run Automated Validation Test Verification

Verify data processing equations, shape boundaries, and neural network output layers before executing training:

```powershell
python -m pytest -v

```

### 4. Run the Ingestion & Optimization Pipeline

To execute data ingestion, run feature engineering transformers, train the network graphs, and output reports, run the central pipeline controller:

```powershell
python main.py

```

---

## 📊 Evaluation & Production Metrics Output

Upon a successful pipeline execution run, comprehensive performance tracking graphs and summaries compile dynamically into the `/reports` directory.

### Production Performance Summary

```text
=============================================
         MODEL EVALUATION RESULTS
=============================================
   Accuracy  : 99.31%
   F1-Score  : 0.9931
   AUC-ROC   : 0.9996
   MCC       : 0.9862
   Loss      : 0.0209
=============================================

```

* **Matthews Correlation Coefficient (MCC = 0.9862):** Demonstrates exceptional prediction reliability independent of underlying class distribution balances.
* **AUC-ROC (0.9996):** Proves near-flawless discrimination accuracy between Walking and Running activity signatures across all validation thresholds under variable kinetic conditions.
* **Automated Early Stopping Control:** Optimization safely halts once validation loss stabilizes, automatically rolling back and restoring model weights from the end of the best epoch (Epoch 42) to guarantee peak convergence without overfitting.

```