# TubeHealth-AI: Predictive Maintenance & Anomaly Detection for Rotating Machinery

[![Python](https://img.shields.io/badge/Python-3.9%20%7C%203.10%20%7C%203.11-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16+-orange.svg)](https://tensorflow.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end industrial predictive maintenance pipeline for rotating machinery (bearing health monitoring) using **Order-Tracking Analysis** and a **1D Convolutional Autoencoder (1D-CAE)** for semi-supervised anomaly detection.

---

## 📌 Project Highlights

- **Semi-Supervised Anomaly Detection**: Trained exclusively on healthy baseline vibration data (CWRU `98.mat`). The network learns the harmonic profile of healthy rotation, generating large reconstruction errors (MSE) when unseen bearing defects occur.
- **Transfer Learning & Speed Invariance via Order-Tracking**: Frequency spectra are normalized by shaft rotational frequency ($O = f / f_r$). This decouples rotational speed variations (e.g. CWRU 1772 RPM vs NASA IMS 2000 RPM) and aligns characteristic bearing fault frequencies (BPFO, BPFI, BSF) onto identical order bins.
- **Calibrated Statistical Anomaly Threshold**: Implements a calibrated **3-Sigma Rule** on reconstruction errors:
  $$\text{Threshold} = \mu_{\text{MSE}} + 3\sigma_{\text{MSE}} = 1.085664$$
- **Health Index Mapping**: Provides an operational Health Index percentage ($0\%$ to $100\%$):
  $$\text{Health\_Index} = \max\left(0,\, 100 \times \left(1 - \frac{\text{MSE}}{2 \times \text{Threshold}}\right)\right)$$

---

## 🏗️ 1D Convolutional Autoencoder Architecture

```
Input: (batch_size, 256, 1)  [Order-Spectrum: 0.5x to 20.0x running speed]
│
├── ENCODER (Hierarchical Spatial Compression)
│   Conv1D(filters=32, kernel_size=7, ReLU, same) -> MaxPool1D(2)  [256 -> 128]
│   Conv1D(filters=16, kernel_size=5, ReLU, same) -> MaxPool1D(2)  [128 -> 64]
│   Conv1D(filters=8,  kernel_size=3, ReLU, same) -> MaxPool1D(2)  [64  -> 32]
│   Conv1D(filters=4,  kernel_size=3, ReLU, same) -> MaxPool1D(2)  [32  -> 16] (Bottleneck)
│
├── LATENT SPACE (Core Operational Signature)
│   Bottleneck: 16 steps × 4 channels = 64 compressed latent values (16× spatial reduction)
│
├── DECODER (Symmetric Progressive Reconstruction)
│   Conv1D(filters=4,  kernel_size=3, ReLU, same) -> UpSampling1D(2)  [16  -> 32]
│   Conv1D(filters=8,  kernel_size=3, ReLU, same) -> UpSampling1D(2)  [32  -> 64]
│   Conv1D(filters=16, kernel_size=5, ReLU, same) -> UpSampling1D(2)  [64  -> 128]
│   Conv1D(filters=32, kernel_size=7, ReLU, same) -> UpSampling1D(2)  [128 -> 256]
│
└── OUTPUT LAYER
    Conv1D(filters=1, kernel_size=3, same, Linear) -> (batch_size, 256, 1)
```

**Total Trainable Parameters**: `7,849` (~30.6 KB) — ultra-lightweight for embedded industrial edge deployment.

---

## 📊 Diagnostic Visualizations

### 1. Model Training & Anomaly Threshold Calibration
![1D-CAE Diagnostics](figures/1d_cae_diagnostics.png)

### 2. Order Spectrum Transformation & Bearing Fault Mapping
![Order Spectrum](figures/path2_order_spectrum.png)

### 3. Run-to-Failure Degradation Tracking (NASA IMS Test 2)
![NASA IMS Analysis](figures/nasa_ims_analysis.png)

---

## 📈 Measured Baseline Results (CWRU 98.mat)

| Metric | Measured Value | Standard Reference | Interpretation |
| :--- | :--- | :--- | :--- |
| **Total Samples ($N$)** | `483,903` | N/A | 40.33 seconds of continuous vibration data recorded |
| **Sampling Frequency ($f_s$)** | `12,000 Hz` | 12 kHz | Nyquist limit = 6,000 Hz |
| **Motor Speed** | `1772 RPM` | 1 HP Load | Fundamental shaft frequency $f_r = 29.53\text{ Hz}$ |
| **Mean Vibration** | `0.012564 g` | $\approx 0.0\text{ g}$ | DC offset removed in preprocessing |
| **RMS Energy** | `0.066352 g` | $< 0.1\text{ g}$ | Pristine baseline vibration energy |
| **Kurtosis ($K$)** | `2.9306` | $\approx 3.0$ (Gaussian) | Ideal stationary Gaussian vibration (no defect impacts) |
| **Anomaly Threshold** | `1.085664` | 3-Sigma Rule | $\mu_{\text{MSE}} = 0.714033,\, \sigma_{\text{MSE}} = 0.123877$ |
| **Baseline Health Index** | `67.12% ± 5.71%` | Operational Normal | False positive rate: $\le 0.5\%$ |

---

## 📁 Repository Structure

```
TubeHealth-AI/
├── figures/                       # Diagnostic visual plots
│   ├── 1d_cae_diagnostics.png
│   ├── path2_order_spectrum.png
│   ├── phase1_sanity_check.png
│   ├── phase2_step5.png
│   ├── phase2_windowing.png
│   ├── phase4_splitting_scaling.png
│   ├── nasa_ims_analysis.png
│   └── baseline_analysis_98.png
├── models/                        # Pre-trained models and scalers
│   ├── cwru_1d_cae_baseline.keras # Trained Keras Model
│   ├── anomaly_threshold.npy      # Calibrated 3-Sigma threshold array
│   ├── scaler_order_256_baseline.pkl # Frozen Order StandardScaler
│   ├── X_train_order_256.npy      # Preprocessed training dataset
│   ├── X_val_order_256.npy        # Preprocessed validation dataset
│   └── training_history.npy       # Loss trajectories & MSE metrics
├── src/                           # Complete Python source pipeline
│   ├── phase1_sanity_check.py     # Channel extraction & DC bias removal
│   ├── phase2_windowing.py        # 2048-sample windowing & 50% overlap
│   ├── phase2_step5.py            # Local mean subtraction per window
│   ├── phase4_splitting_scaling.py# 80/20 train/val split & time-domain scaling
│   ├── path2_order_spectrum.py    # FFT to Order-Spectrum interpolation
│   ├── train_1d_cae.py            # Model training & threshold calibration
│   └── nasa_ims_analyze.py        # NASA IMS run-to-failure comparative analysis
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start Guide

### 1. Installation

```bash
git clone https://github.com/mennah29/TubeHealth-AI.git
cd TubeHealth-AI
pip install -r requirements.txt
```

### 2. Inference & Anomaly Detection

```python
import numpy as np
import tensorflow as tf
import joblib

# 1. Load trained 1D-CAE and threshold
model = tf.keras.models.load_model("models/cwru_1d_cae_baseline.keras")
threshold = np.load("models/anomaly_threshold.npy")[0]  # 1.085664
scaler = joblib.load("models/scaler_order_256_baseline.pkl")

# 2. Load and evaluate validation samples
X_val = np.load("models/X_val_order_256.npy")
X_recon = model.predict(X_val)

# 3. Calculate reconstruction error & health index
mse = np.mean((X_val - X_recon) ** 2, axis=(1, 2))
health_index = np.maximum(0.0, 100.0 * (1.0 - mse / (threshold * 2.0)))

# 4. Anomaly decision
anomalies = mse > threshold
print(f"Evaluated {len(mse)} samples.")
print(f"Average Health Index: {health_index.mean():.2f}%")
print(f"Anomalies Detected: {np.sum(anomalies)} / {len(mse)}")
```

---

## 📜 References
- **Case Western Reserve University (CWRU) Bearing Data Center**
- **NASA IMS Bearing Dataset**, Center for Intelligent Maintenance Systems (IMS), University of Cincinnati
- **Order-Tracking Vibration Analysis for Machinery Condition Monitoring**
