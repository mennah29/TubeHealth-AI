# TubeHealth-AI: Predictive Maintenance & Anomaly Detection for Rotating Machinery

[![Python](https://img.shields.io/badge/Python-3.9%20%7C%203.10%20%7C%203.11-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16+-FF6F00.svg?logo=tensorflow&logoColor=white)](https://tensorflow.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.2+-F7931E.svg?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An industrial-grade predictive maintenance and condition monitoring framework for rotating machinery. The system integrates **Order-Tracking Vibration Analysis** with a lightweight **1D Convolutional Autoencoder (1D-CAE)** for semi-supervised anomaly detection, speed-invariant transfer learning, and real-time bearing Health Index scoring.

---

## 📑 Table of Contents
1. [Engineering Rationale & Objective](#-engineering-rationale--objective)
2. [End-to-End Diagnostic Pipeline](#-end-to-end-diagnostic-pipeline)
3. [Order-Tracking & Speed Invariance](#-order-tracking--speed-invariance)
4. [1D-CAE Model Architecture](#-1d-cae-model-architecture)
5. [Statistical Anomaly Detection & Health Index](#-statistical-anomaly-detection--health-index)
6. [Pipeline Visualizations Gallery](#-pipeline-visualizations-gallery)
7. [Repository Structure](#-repository-structure)
8. [Quick Start & Inference Guide](#-quick-start--inference-guide)
9. [Experimental Datasets](#-experimental-datasets)

---

## 🎯 Engineering Rationale & Objective

In modern industrial plants, rotating bearings are critical failure points. Traditional supervised classifiers fail because industrial fault data is scarce, hazardous to generate, and dependent on motor RPM.

**TubeHealth-AI addresses this through three core principles:**
1. **Semi-Supervised Learning**: The 1D-CAE trains **strictly on normal baseline data** (CWRU `98.mat`). It learns the natural harmonic signature of smooth rotation. When an incipient mechanical defect (inner race spall, outer race impact, roller flaking) occurs, the reconstructed signal diverges significantly, resulting in elevated **Mean Squared Error (MSE)**.
2. **Order-Tracking Normalization ($O = f / f_r$)**: Rather than training directly on frequency (Hz), vibration spectra are resampled into multiples of shaft rotational speed. This ensures speed invariance: a fault frequency located at $3.58\times f_r$ (BPFO) will map to the exact same order bin regardless of whether the shaft rotates at 1772 RPM or 2000 RPM.
3. **Deterministic 3-Sigma Thresholding**: Establishes a calibrated statistical anomaly threshold with an expected false alarm rate under $0.5\%$.

---

## 🔄 End-to-End Diagnostic Pipeline

```
Raw Accelerometer Signal (Drive End, fs = 12 kHz)
       │
       ▼
[Phase 1] Sanity Check & Global DC Bias Removal (x - μ)
       │
       ▼
[Phase 2] Windowing (N_win = 2048, 50% Overlap, Step = 1024)
       │  Duration per window = 170.7 ms (> 5 shaft revolutions)
       ▼
[Step 5]  Matrix Assembly (471 × 2048) & Local Mean Subtraction (w_i - μ_i)
       │
       ▼
[Phase 4] Temporal Train/Val Split (80% / 20%, No Shuffle)
       │  X_train_raw: (376, 2048) | X_val_raw: (95, 2048)
       ▼
[Path 2]  Order-Spectrum Transformation
       │  FFT -> Frequency / fr -> Linear Interpolation onto 256 Order Bins [0.5x to 20.0x]
       │  Resolution: 0.0765x/bin (2.26 Hz/bin)
       ▼
[Scaling] StandardScaler Fit Strictly on Train -> Applied to Validation
       │
       ▼
[Model]   1D Convolutional Autoencoder (1D-CAE)
       │  Input: (batch_size, 256, 1) -> Latent Bottleneck: (batch_size, 16, 4)
       ▼
[Metrics] Reconstruction MSE -> 3-Sigma Anomaly Threshold -> Health Index (0% to 100%)
```

---

## ⚙️ Order-Tracking & Speed Invariance

### Mathematical Formulation
$$\text{Order } (O) = \frac{f \text{ (Hz)}}{f_r \text{ (Hz)}} = \frac{f \times 60}{\text{RPM}}$$

For the SKF 6205 drive-end bearing at 1772 RPM ($f_r = 29.53\text{ Hz}$):
- **BPFO (Ball Pass Frequency Outer Race)**: $105.87\text{ Hz} \rightarrow \mathbf{3.58x}$ (Order Bin #40)
- **BPFI (Ball Pass Frequency Inner Race)**: $156.13\text{ Hz} \rightarrow \mathbf{5.29x}$ (Order Bin #62)
- **BSF (Ball Spin Frequency)**: $68.97\text{ Hz} \rightarrow \mathbf{2.34x}$ (Order Bin #24)

Because these locations are normalized by shaft speed, the model can readily be transferred across operating conditions and machines.

---

## 🧠 1D-CAE Model Architecture

The autoencoder has a fully symmetric hourglass architecture:

```
Layer (Type)                      Output Shape         Param #    Details
=================================================================================
order_spectrum_input (InputLayer) (None, 256, 1)             0    256 Order Bins
enc_conv1 (Conv1D)                (None, 256, 32)          256    k=7, ReLU, same
enc_pool1 (MaxPooling1D)          (None, 128, 32)            0    pool_size=2
enc_conv2 (Conv1D)                (None, 128, 16)        2,576    k=5, ReLU, same
enc_pool2 (MaxPooling1D)          (None, 64, 16)             0    pool_size=2
enc_conv3 (Conv1D)                (None, 64, 8)            392    k=3, ReLU, same
enc_pool3 (MaxPooling1D)          (None, 32, 8)              0    pool_size=2
enc_conv4 (Conv1D)                (None, 32, 4)            100    k=3, ReLU, same
bottleneck (MaxPooling1D)         (None, 16, 4)              0    16x spatial reduction
dec_conv1 (Conv1D)                (None, 16, 4)             52    k=3, ReLU, same
dec_up1 (UpSampling1D)            (None, 32, 4)              0    size=2
dec_conv2 (Conv1D)                (None, 32, 8)            104    k=3, ReLU, same
dec_up2 (UpSampling1D)            (None, 64, 8)              0    size=2
dec_conv3 (Conv1D)                (None, 64, 16)           656    k=5, ReLU, same
dec_up3 (UpSampling1D)            (None, 128, 16)            0    size=2
dec_conv4 (Conv1D)                (None, 128, 32)        3,616    k=7, ReLU, same
dec_up4 (UpSampling1D)            (None, 256, 32)            0    size=2
reconstruction_output (Conv1D)    (None, 256, 1)            97    k=3, Linear, same
=================================================================================
Total Trainable Parameters: 7,849 (~30.6 KB)
```

- **Compression Ratio**: 256 input bins compressed to $16 \times 4 = 64$ latent parameters (**16× spatial reduction**).
- **Linear Output**: Preserves continuous Z-score amplitude values without saturation.

---

## 📊 Statistical Anomaly Detection & Health Index

### 1. 3-Sigma Anomaly Threshold
Calculated strictly from healthy training reconstruction errors:
$$\text{Threshold} = \mu_{\text{MSE}} + 3\sigma_{\text{MSE}} = 0.714033 + 3 \times 0.123877 = \mathbf{1.085664}$$

- **Healthy Training Exceedance**: $2 / 376$ samples ($0.5\%$, nominal for $3\sigma$)
- **Healthy Validation Exceedance**: $1 / 95$ samples ($1.1\%$)

### 2. Machine Health Index Percentage
Maps raw reconstruction MSE into an operator-friendly scale ($0\%$ to $100\%$):
$$\text{Health\_Index} = \max\left(0,\, 100 \times \left(1 - \frac{\text{MSE}}{2 \times \text{Threshold}}\right)\right)$$

| Health Index | Operational State | Recommended Action |
| :--- | :--- | :--- |
| **$80\% - 100\%$** | Excellent Condition | Normal operation |
| **$50\% - 80\%$** | Normal Healthy Operation | Routine monitoring |
| **$30\% - 50\%$** | Incipient Defect Warning | Schedule inspection |
| **$0\% - 30\%$** | Critical Fault Detected | Immediate maintenance shutdown |

---

## 🖼️ Pipeline Visualizations Gallery

### 1. Model Training, Convergence & Anomaly Threshold
![1D-CAE Diagnostics](figures/1d_cae_diagnostics.png)

### 2. Order-Spectrum Transformation & Bearing Defect Harmonic Mapping
![Order Spectrum](figures/path2_order_spectrum.png)

### 3. Raw Data Extraction & Sanity Verification (Phase 1)
![Phase 1 Sanity Check](figures/phase1_sanity_check.png)

### 4. Overlapping Segmentation & Windowing Dynamics (Phase 2)
![Phase 2 Windowing](figures/phase2_windowing.png)

### 5. Local Mean Subtraction & Matrix Assembly (Step 5)
![Step 5 Centering](figures/phase2_step5.png)

### 6. Data Splitting (80/20) & Z-Score Normalization (Phase 4)
![Phase 4 Normalization](figures/phase4_splitting_scaling.png)

### 7. Run-to-Failure Degradation Tracking (NASA IMS Test 2)
![NASA IMS Analysis](figures/nasa_ims_analysis.png)

---

## 📁 Repository Structure

```
TubeHealth-AI/
├── figures/                          # Clean high-resolution diagnostic visual plots
│   ├── 1d_cae_diagnostics.png        # Training curve, 3-sigma threshold, and sample reconstructions
│   ├── path2_order_spectrum.png      # Order-spectrum transformation and fault bin mapping
│   ├── phase1_sanity_check.png       # Raw time-domain signal and PDF distribution check
│   ├── phase2_windowing.png          # 50% overlapping windowing and RMS stability
│   ├── phase2_step5.png              # Windowed frame matrix and local mean removal
│   ├── phase4_splitting_scaling.png  # Anti-leakage train/val split & Z-score scaling
│   ├── nasa_ims_analysis.png         # NASA IMS run-to-failure comparison
│   └── baseline_analysis_98.png      # Initial raw FFT baseline analysis
├── models/                           # Pre-trained models and calibration arrays
│   ├── cwru_1d_cae_baseline.keras    # Trained 1D-CAE model (best epoch weights)
│   ├── anomaly_threshold.npy         # Calibrated [Threshold, Mean, Std] array
│   ├── scaler_order_256_baseline.pkl # Frozen Order StandardScaler object
│   ├── X_train_order_256.npy         # Preprocessed training dataset (376, 256, 1)
│   ├── X_val_order_256.npy           # Preprocessed validation dataset (95, 256, 1)
│   └── training_history.npy          # Loss trajectories and validation metrics
├── src/                              # Modular Python pipeline scripts
│   ├── phase1_sanity_check.py        # Channel extraction & DC bias removal
│   ├── phase2_windowing.py           # 2048-sample windowing & 50% overlap
│   ├── phase2_step5.py               # Local mean subtraction per window
│   ├── phase4_splitting_scaling.py   # 80/20 train/val split & time-domain scaling
│   ├── path2_order_spectrum.py       # FFT to Order-Spectrum interpolation
│   ├── train_1d_cae.py               # Model training & threshold calibration
│   ├── nasa_ims_analyze.py           # NASA IMS run-to-failure comparative analysis
│   └── analyze.py                    # Fast raw signal inspection
├── .gitignore                        # Git ignore specifications
├── requirements.txt                  # Python dependencies
└── README.md                         # Comprehensive documentation
```

---

## 🚀 Quick Start & Inference Guide

### 1. Installation

```bash
git clone https://github.com/mennah29/TubeHealth-AI.git
cd TubeHealth-AI
pip install -r requirements.txt
```

### 2. Evaluating a New Vibration Signal

```python
import numpy as np
import tensorflow as tf
import joblib

# 1. Load trained 1D-CAE model, threshold, and order scaler
model = tf.keras.models.load_model("models/cwru_1d_cae_baseline.keras")
threshold_data = np.load("models/anomaly_threshold.npy")
threshold = threshold_data[0]  # 1.085664
scaler = joblib.load("models/scaler_order_256_baseline.pkl")

# 2. Load preprocessed order-spectrum validation samples
X_val = np.load("models/X_val_order_256.npy")  # Shape: (95, 256, 1)

# 3. Predict reconstruction
X_recon = model.predict(X_val, batch_size=16)

# 4. Calculate Reconstruction Error (MSE)
sample_mse = np.mean((X_val - X_recon) ** 2, axis=(1, 2))

# 5. Compute Machine Health Index
health_index = np.maximum(0.0, 100.0 * (1.0 - sample_mse / (threshold * 2.0)))

# 6. Anomaly Decision
is_anomaly = sample_mse > threshold

print(f"Evaluated {len(sample_mse)} windows:")
print(f"  Average Health Index : {health_index.mean():.2f}%")
print(f"  Anomalies Detected   : {np.sum(is_anomaly)} / {len(sample_mse)}")
```

---

## 📚 Experimental Datasets

- **CWRU Bearing Data Center**: Case Western Reserve University standard normal baseline dataset (`98.mat`, 12 kHz, 1772 RPM, 1 HP load).
- **NASA IMS Bearing Dataset**: Center for Intelligent Maintenance Systems (IMS), University of Cincinnati run-to-failure test (Rexnord ZA-2115, 20 kHz, 2000 RPM, outer race spall on Bearing 1).

---

## 📄 License
This project is open-source under the [MIT License](LICENSE).
