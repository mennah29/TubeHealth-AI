# TubeHealth-AI

A research prototype for bearing-condition monitoring from vibration signals. It combines order-domain spectral features with a one-dimensional convolutional autoencoder trained on a healthy CWRU baseline.

## What is included

- A staged CWRU preprocessing pipeline: signal inspection, windowing, local-mean removal, temporal train/validation split, order-spectrum conversion, and scaling.
- A 1D convolutional autoencoder trained on healthy baseline windows.
- A reconstruction-error threshold based on the healthy training set, plus a heuristic 0–100 health-index score.
- Saved model and preprocessing artifacts, diagnostic figures, and a separate exploratory NASA IMS signal-analysis script.

Order tracking represents frequency relative to shaft rotational frequency. This is intended to reduce sensitivity to changes in RPM; transfer across speeds, bearing types, or machines has not been established by the included experiments.

## Repository layout

- `src/` — preprocessing, training, and signal-analysis scripts.
- `models/` — trained model, scaler, threshold, preprocessed windows, and training history.
- `figures/` — plots from the documented experiments.
- `requirements.txt` — Python package requirements.

## Score the included validation windows

The following example scores the **preprocessed validation windows included in the repository**. It does not accept or preprocess a new raw vibration recording.

```python
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model("models/cwru_1d_cae_baseline.keras")
threshold = float(np.load("models/anomaly_threshold.npy")[0])
x_val = np.load("models/X_val_order_256.npy")

reconstruction = model.predict(x_val, batch_size=16, verbose=0)
mse = np.mean((x_val - reconstruction) ** 2, axis=(1, 2))
health_index = np.maximum(0.0, 100.0 * (1.0 - mse / (2.0 * threshold)))
is_anomaly = mse > threshold

print(f"Windows scored: {len(mse)}")
print(f"Above threshold: {int(is_anomaly.sum())}")
print(f"Mean heuristic index: {health_index.mean():.1f}/100")
```

Install the packages listed in `requirements.txt` before running the example. The raw CWRU `98.mat` file and earlier-stage intermediate arrays are not included; the final preprocessed training and validation windows are included under `models/`.

## Interpreting the baseline

The README records one baseline run with 2 of 376 training windows and 1 of 95 validation windows above the threshold. The validation exceedance rate for that run is about 1.1%. These counts describe one healthy-data split; they are not a measured fault-detection rate or a guaranteed false-alarm rate.

The health-index formula is a convenient transformation of reconstruction MSE, not a calibrated probability of machine health. Its suggested maintenance bands should be treated as illustrative until they are validated against labeled fault data and operational outcomes.

## Reproduction notes

The preprocessing and training scripts currently contain machine-specific Windows paths. Update those paths for your environment and provide the expected source and intermediate files before running the full pipeline. A fresh clone plus `pip install -r requirements.txt` is not sufficient to reproduce training.

The NASA IMS script is a separate signal-level analysis. The repository does not show evaluation of the trained autoencoder on NASA IMS data.

## Limitations

- Evaluation is centered on one healthy CWRU baseline and a temporal validation split.
- The included results do not establish fault-detection sensitivity, calibration, cross-speed transfer, or performance on other machines.
- The repository does not contain a `LICENSE` file, so its code is not explicitly licensed for reuse.
- This is an experimental monitoring prototype, not a certified safety or maintenance decision system.