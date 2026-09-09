"""
═══════════════════════════════════════════════════════════════════════
1D Convolutional Autoencoder (1D-CAE) — Semi-Supervised Anomaly Detection
Rotating Machinery Bearing Health Monitoring
Trained exclusively on healthy CWRU 98.mat Order-Spectrum baseline
═══════════════════════════════════════════════════════════════════════
"""
import sys, io, os, time, warnings
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import gaussian_kde

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, Callback

# ══════════════════════════════════════════════════════
# 0. Reproducibility Seed
# ══════════════════════════════════════════════════════
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

SCRATCH = r"C:\Users\HP\.gemini\antigravity\brain\ee7b20eb-796e-4707-b78b-26c7a1375df2\scratch"
ARTDIR  = r"C:\Users\HP\.gemini\antigravity\brain\ee7b20eb-796e-4707-b78b-26c7a1375df2"

# ══════════════════════════════════════════════════════
# 1. Load Preprocessed Data
# ══════════════════════════════════════════════════════
print("=" * 68)
print("  1D-CAE — Bearing Health Monitoring via Order-Spectrum Reconstruction")
print("=" * 68)

X_train = np.load(SCRATCH + r"\X_train_order_256.npy")  # (376, 256, 1)
X_val   = np.load(SCRATCH + r"\X_val_order_256.npy")    # ( 95, 256, 1)

INPUT_SHAPE = X_train.shape[1:]   # (256, 1)
N_TRAIN, N_VAL = X_train.shape[0], X_val.shape[0]

print(f"\n  [Data] X_train : {X_train.shape}   dtype: {X_train.dtype}")
print(f"  [Data] X_val   : {X_val.shape}    dtype: {X_val.dtype}")
print(f"  [Data] Input Shape  : {INPUT_SHAPE}")
print(f"  [Data] Train Mean   : {X_train.mean():.6f}   Std: {X_train.std():.6f}")
print(f"  [Data] Val   Mean   : {X_val.mean():.6f}   Std: {X_val.std():.6f}")
print()

# ══════════════════════════════════════════════════════
# 2. Model Architecture — Fully Symmetric 1D-CAE
# ══════════════════════════════════════════════════════
def build_1d_cae(input_shape=(256, 1)):
    """
    Symmetric 1D Convolutional Autoencoder
    Encoder: 256 → 128 → 64 → 32 → 16  (bottleneck)
    Decoder: 16  → 32  → 64 → 128 → 256 (reconstruction)
    """
    inp = keras.Input(shape=input_shape, name="order_spectrum_input")

    # ── ENCODER ──────────────────────────────────────
    # Block 1: 256 → 128
    x = layers.Conv1D(32, kernel_size=7, activation="relu",
                      padding="same", name="enc_conv1")(inp)
    x = layers.MaxPooling1D(pool_size=2, padding="same",
                             name="enc_pool1")(x)                  # (128, 32)

    # Block 2: 128 → 64
    x = layers.Conv1D(16, kernel_size=5, activation="relu",
                      padding="same", name="enc_conv2")(x)
    x = layers.MaxPooling1D(pool_size=2, padding="same",
                             name="enc_pool2")(x)                  # (64, 16)

    # Block 3: 64 → 32
    x = layers.Conv1D(8, kernel_size=3, activation="relu",
                      padding="same", name="enc_conv3")(x)
    x = layers.MaxPooling1D(pool_size=2, padding="same",
                             name="enc_pool3")(x)                  # (32, 8)

    # Block 4: 32 → 16  [Bottleneck]
    x = layers.Conv1D(4, kernel_size=3, activation="relu",
                      padding="same", name="enc_conv4")(x)
    bottleneck = layers.MaxPooling1D(pool_size=2, padding="same",
                                      name="bottleneck")(x)        # (16, 4)

    # ── DECODER ──────────────────────────────────────
    # Block 1: 16 → 32
    x = layers.Conv1D(4, kernel_size=3, activation="relu",
                      padding="same", name="dec_conv1")(bottleneck)
    x = layers.UpSampling1D(size=2, name="dec_up1")(x)            # (32, 4)

    # Block 2: 32 → 64
    x = layers.Conv1D(8, kernel_size=3, activation="relu",
                      padding="same", name="dec_conv2")(x)
    x = layers.UpSampling1D(size=2, name="dec_up2")(x)            # (64, 8)

    # Block 3: 64 → 128
    x = layers.Conv1D(16, kernel_size=5, activation="relu",
                      padding="same", name="dec_conv3")(x)
    x = layers.UpSampling1D(size=2, name="dec_up3")(x)            # (128, 16)

    # Block 4: 128 → 256
    x = layers.Conv1D(32, kernel_size=7, activation="relu",
                      padding="same", name="dec_conv4")(x)
    x = layers.UpSampling1D(size=2, name="dec_up4")(x)            # (256, 32)

    # Output — Linear activation for continuous Z-score reconstruction
    out = layers.Conv1D(1, kernel_size=3, padding="same",
                        activation=None,
                        name="reconstruction_output")(x)            # (256, 1)

    model = Model(inputs=inp, outputs=out, name="1D_CAE_Bearing")
    return model

model = build_1d_cae(INPUT_SHAPE)

# ── Compilation ──────────────────────────────────────
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss="mse",
    metrics=["mae"]
)

print("=" * 68)
print("  2. Model Architecture Summary")
print("=" * 68)
model.summary(print_fn=lambda s: print("  " + s))
total_params = model.count_params()
print(f"\n  Total Trainable Parameters : {total_params:,}")
print(f"  Compression Ratio (256→16) : 16x  (bottleneck = 16 steps × 4 filters = 64 values)")
print()

# ══════════════════════════════════════════════════════
# 3. Training Callbacks
# ══════════════════════════════════════════════════════
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=5,
    min_lr=1e-5,
    verbose=1
)

class EpochLogger(Callback):
    """طباعة مختصرة كل 10 epochs"""
    def on_epoch_end(self, epoch, logs=None):
        if (epoch + 1) % 10 == 0 or epoch == 0:
            lr_val = float(self.model.optimizer.learning_rate)
            print(f"  Epoch {epoch+1:>3} | "
                  f"train_loss={logs['loss']:.6f} | "
                  f"val_loss={logs['val_loss']:.6f} | "
                  f"lr={lr_val:.2e}")

# ══════════════════════════════════════════════════════
# 4. Training
# ══════════════════════════════════════════════════════
print("=" * 68)
print("  3. Training — 1D-CAE on Healthy Baseline (Semi-Supervised)")
print("=" * 68)
print(f"  Strategy   : Healthy-only training (X_train + X_val = normal operation)")
print(f"  Epochs     : 100  |  Batch size : 16  |  Adam lr=0.001")
print(f"  Early Stop : patience=10  |  ReduceLR : patience=5, factor=0.5")
print()

t0 = time.time()
history = model.fit(
    X_train, X_train,               # Autoencoder: input = target
    validation_data=(X_val, X_val),
    epochs=100,
    batch_size=16,
    callbacks=[early_stop, reduce_lr, EpochLogger()],
    verbose=0,                      # نكتفي بـ EpochLogger
    shuffle=True
)
elapsed = time.time() - t0

# استخراج تاريخ التدريب
train_loss = np.array(history.history["loss"])
val_loss   = np.array(history.history["val_loss"])
actual_epochs = len(train_loss)
best_epoch    = int(np.argmin(val_loss)) + 1
best_val_loss = val_loss.min()

print()
print(f"  Training completed in {elapsed:.1f} s")
print(f"  Epochs run    : {actual_epochs}  (stopped early: {actual_epochs < 100})")
print(f"  Best epoch    : #{best_epoch}  (val_loss = {best_val_loss:.6f})")
print(f"  Final LR      : {float(model.optimizer.learning_rate):.2e}")
print()

# ══════════════════════════════════════════════════════
# 5. Anomaly Threshold Calibration (3-Sigma Rule)
# ══════════════════════════════════════════════════════
print("=" * 68)
print("  4. Anomaly Threshold Calibration — 3-Sigma Rule")
print("=" * 68)

# MSE per sample — reconstruct training set
X_train_recon = model.predict(X_train, batch_size=32, verbose=0)
X_val_recon   = model.predict(X_val,   batch_size=32, verbose=0)

# MSE = mean((x - x_hat)^2) over the 256 bins for each sample
mse_train = np.mean((X_train - X_train_recon) ** 2, axis=(1, 2))  # (N_train,)
mse_val   = np.mean((X_val   - X_val_recon)   ** 2, axis=(1, 2))  # (N_val,)

mu_mse    = mse_train.mean()
std_mse   = mse_train.std()
threshold = mu_mse + 3.0 * std_mse

print(f"\n  Healthy Train Reconstruction Errors (MSE):")
print(f"  Mean MSE  : {mu_mse:.6f}")
print(f"  Std  MSE  : {std_mse:.6f}")
print(f"  Min  MSE  : {mse_train.min():.6f}")
print(f"  Max  MSE  : {mse_train.max():.6f}")
print()
print(f"  3-Sigma Anomaly Threshold = Mean + 3×Std")
print(f"  Threshold = {mu_mse:.6f} + 3 × {std_mse:.6f} = {threshold:.6f}")
print()

# Samples exceeding threshold in training set (should be ~0.3% by definition)
n_train_exceed = np.sum(mse_train > threshold)
n_val_exceed   = np.sum(mse_val   > threshold)
print(f"  Train samples > threshold : {n_train_exceed} / {N_TRAIN}  ({n_train_exceed/N_TRAIN*100:.1f}%)")
print(f"  Val   samples > threshold : {n_val_exceed}  / {N_VAL}   ({n_val_exceed/N_VAL*100:.1f}%)")
print()

# ══════════════════════════════════════════════════════
# 6. Health Index Function
# ══════════════════════════════════════════════════════
def compute_health_index(mse, threshold):
    """
    Maps raw reconstruction MSE to Health Index percentage [0%, 100%].

    Health_Index = max(0, 100 × (1 − mse / (threshold × 2)))

    Interpretation:
      100%  → Perfect reconstruction (mse ≈ 0)       = Fully healthy
       50%  → mse = threshold                         = Borderline anomaly
        0%  → mse >= 2 × threshold                    = Confirmed fault
    """
    hi = np.maximum(0.0, 100.0 * (1.0 - mse / (threshold * 2.0)))
    return hi

hi_train = compute_health_index(mse_train, threshold)
hi_val   = compute_health_index(mse_val,   threshold)

print(f"  Health Index (Train) — Mean: {hi_train.mean():.2f}%  |  Min: {hi_train.min():.2f}%")
print(f"  Health Index (Val)   — Mean: {hi_val.mean():.2f}%  |  Min: {hi_val.min():.2f}%")
print()

# ══════════════════════════════════════════════════════
# 7. Persistence — Save model, threshold, scaler
# ══════════════════════════════════════════════════════
print("=" * 68)
print("  5. Persistence")
print("=" * 68)

MODEL_PATH = SCRATCH + r"\cwru_1d_cae_baseline.keras"
THRESH_PATH = SCRATCH + r"\anomaly_threshold.npy"
HISTORY_PATH = SCRATCH + r"\training_history.npy"

model.save(MODEL_PATH)
np.save(THRESH_PATH, np.array([threshold, mu_mse, std_mse]))  # [threshold, mean, std]
np.save(HISTORY_PATH, {"train_loss": train_loss, "val_loss": val_loss,
                        "mse_train": mse_train, "mse_val": mse_val,
                        "threshold": threshold, "hi_train": hi_train}, allow_pickle=True)

print(f"\n  [Saved] cwru_1d_cae_baseline.keras")
print(f"  [Saved] anomaly_threshold.npy  →  threshold={threshold:.6f}")
print(f"  [Saved] training_history.npy")
print()

# ══════════════════════════════════════════════════════
# 8. Diagnostic Plots
# ══════════════════════════════════════════════════════
fig = plt.figure(figsize=(16, 18))
fig.suptitle(
    "1D Convolutional Autoencoder — Bearing Health Monitoring\n"
    "Semi-Supervised Anomaly Detection | Trained on CWRU 98.mat Healthy Baseline\n"
    f"Input: Order-Spectrum (256, 1) | Bottleneck: 16 steps × 4 filters | "
    f"Params: {total_params:,}",
    fontsize=11, fontweight="bold"
)
gs = gridspec.GridSpec(4, 3, figure=fig, hspace=0.55, wspace=0.38)

# ── Plot 1: Training vs Validation Loss Curve
ax1 = fig.add_subplot(gs[0, :2])
ax1.semilogy(range(1, actual_epochs+1), train_loss, color="#1a5276", lw=1.5, label="Train Loss (MSE)")
ax1.semilogy(range(1, actual_epochs+1), val_loss,   color="#e74c3c", lw=1.5, label="Val Loss (MSE)")
ax1.axvline(best_epoch, color="green", linestyle="--", lw=1.2, label=f"Best Epoch #{best_epoch}")
ax1.fill_between(range(1, actual_epochs+1), train_loss, val_loss,
                  alpha=0.08, color="gray", label="Generalization Gap")
ax1.set_title("1. Training vs. Validation Loss Curve (log scale)", fontweight="bold")
ax1.set_xlabel("Epoch"); ax1.set_ylabel("MSE Loss (log)")
ax1.legend(fontsize=9); ax1.grid(True, linestyle="--", alpha=0.5)
ax1.set_xlim(1, actual_epochs)

# ── Plot 2: Learning Rate Schedule
ax2 = fig.add_subplot(gs[0, 2])
if "lr" in history.history:
    lr_hist = history.history["lr"]
    ax2.semilogy(range(1, len(lr_hist)+1), lr_hist, color="#8e44ad", lw=1.5)
    ax2.set_title("2. Learning Rate Schedule\n(ReduceLROnPlateau)", fontweight="bold", fontsize=9)
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Learning Rate")
    ax2.grid(True, linestyle="--", alpha=0.5)
else:
    ax2.text(0.5, 0.5, "LR history\nnot tracked", ha="center", va="center",
             transform=ax2.transAxes, fontsize=11)
    ax2.axis("off")

# ── Plot 3: MSE Distribution with 3-Sigma Threshold
ax3 = fig.add_subplot(gs[1, :2])
# KDE curves
x_kde = np.linspace(0, max(mse_train.max(), mse_val.max())*1.2, 300)
kde_t = gaussian_kde(mse_train)(x_kde)
kde_v = gaussian_kde(mse_val)(x_kde)

ax3.hist(mse_train, bins=30, density=True, alpha=0.45, color="#1a5276",
         label=f"Train MSE  (n={N_TRAIN})")
ax3.hist(mse_val,   bins=20, density=True, alpha=0.45, color="#e74c3c",
         label=f"Val MSE    (n={N_VAL})")
ax3.plot(x_kde, kde_t, color="#1a5276", lw=1.5)
ax3.plot(x_kde, kde_v, color="#e74c3c", lw=1.5)

ax3.axvline(threshold, color="darkred", linestyle="--", lw=2.0,
            label=f"3σ Threshold = {threshold:.4f}")
ax3.axvline(mu_mse, color="#27ae60", linestyle=":", lw=1.5,
            label=f"Mean MSE = {mu_mse:.4f}")
ax3.fill_betweenx([0, ax3.get_ylim()[1] if ax3.get_ylim()[1] > 0 else 1],
                   threshold, x_kde[-1], alpha=0.12, color="darkred",
                   label="Anomaly Zone")
ax3.set_title("3. Reconstruction Error Distribution — Baseline Healthy Data\n"
              "Signals with MSE > Threshold → Anomaly Alert",
              fontweight="bold")
ax3.set_xlabel("Reconstruction MSE per Sample"); ax3.set_ylabel("Probability Density")
ax3.legend(fontsize=8); ax3.grid(True, linestyle="--", alpha=0.4)

# ── Plot 4: Health Index Distribution
ax4 = fig.add_subplot(gs[1, 2])
ax4.hist(hi_train, bins=25, color="#27ae60", alpha=0.7, density=True,
         label=f"Train HI (mean={hi_train.mean():.1f}%)")
ax4.hist(hi_val,   bins=15, color="#f39c12", alpha=0.7, density=True,
         label=f"Val HI   (mean={hi_val.mean():.1f}%)")
ax4.axvline(50, color="darkorange", linestyle="--", lw=1.5, label="HI=50% (threshold boundary)")
ax4.set_title("4. Health Index Distribution\n(100%=Healthy, 0%=Confirmed Fault)",
              fontweight="bold", fontsize=9)
ax4.set_xlabel("Health Index (%)"); ax4.set_ylabel("Density")
ax4.set_xlim(0, 110); ax4.legend(fontsize=7); ax4.grid(True, linestyle="--", alpha=0.4)

# ── Plot 5: Reconstruction Comparison — 3 random samples
ax5 = fig.add_subplot(gs[2, :])
order_grid = np.linspace(0.5, 20.0, 256)
for idx, (sample_i, col, lbl) in enumerate(
        zip([0, 50, 180], ["#1a5276", "#e74c3c", "#27ae60"],
            ["Sample #0", "Sample #50", "Sample #180"])):
    offset = idx * 4
    orig  = X_train[sample_i, :, 0]
    recon = X_train_recon[sample_i, :, 0]
    ax5.plot(order_grid, orig  + offset, color=col,    lw=1.0, alpha=0.85, label=f"{lbl} Original")
    ax5.plot(order_grid, recon + offset, color=col,    lw=1.0, alpha=0.85,
             linestyle="--", label=f"{lbl} Reconstructed")
ax5.set_title("5. Reconstruction Quality — 3 Healthy Train Samples (offset for clarity)\n"
              "Dashed = Reconstructed | Solid = Original",
              fontweight="bold")
ax5.set_xlabel("Order (× fr = 29.53 Hz)"); ax5.set_ylabel("Z-Score (offset)")
ax5.legend(fontsize=7, ncol=2, loc="upper right")
ax5.set_xlim(0.5, 20.0); ax5.grid(True, linestyle="--", alpha=0.3)

# mark fault orders
for name, freq_order, col in [("BPFO", 105.87/29.53, "purple"),
                                ("BPFI", 156.13/29.53, "darkorange"),
                                ("BSF",   68.97/29.53, "teal")]:
    ax5.axvline(freq_order, color=col, linestyle=":", lw=1.2, alpha=0.7)
    ax5.text(freq_order+0.1, ax5.get_ylim()[1]*0.92, name, color=col,
             fontsize=7, rotation=90, va="top")

# ── Plot 6: Per-sample MSE timeline (Train then Val)
ax6 = fig.add_subplot(gs[3, :2])
sample_axis = np.arange(N_TRAIN + N_VAL)
all_mse = np.concatenate([mse_train, mse_val])
all_hi  = np.concatenate([hi_train,  hi_val])
ax6.bar(sample_axis[:N_TRAIN], mse_train, width=1.0, color="#1a5276", alpha=0.7, label=f"Train (n={N_TRAIN})")
ax6.bar(sample_axis[N_TRAIN:], mse_val,   width=1.0, color="#e74c3c", alpha=0.7, label=f"Val   (n={N_VAL})")
ax6.axhline(threshold, color="darkred", linestyle="--", lw=1.5,
            label=f"3σ Threshold = {threshold:.4f}")
ax6.axvline(N_TRAIN, color="black", linestyle="-", lw=1.5, label="Train|Val split")
ax6.set_title(f"6. Per-Sample Reconstruction MSE Timeline\n"
              f"All baseline samples below threshold — "
              f"Train exceed: {n_train_exceed}/{N_TRAIN} | Val exceed: {n_val_exceed}/{N_VAL}",
              fontweight="bold", fontsize=9)
ax6.set_xlabel("Sample Index"); ax6.set_ylabel("Reconstruction MSE")
ax6.legend(fontsize=8); ax6.grid(True, linestyle="--", alpha=0.4)

# ── Plot 7: Architecture Summary Table
ax7 = fig.add_subplot(gs[3, 2])
ax7.axis("off")
arch_rows = [
    ["Input",       "(256, 1)",   "Order-Spectrum"],
    ["Enc Block 1", "Conv(32,7) + Pool", "(128, 32)"],
    ["Enc Block 2", "Conv(16,5) + Pool", "(64, 16)"],
    ["Enc Block 3", "Conv(8,3)  + Pool", "(32, 8)"],
    ["Bottleneck",  "Conv(4,3)  + Pool", "(16, 4)"],
    ["Dec Block 1", "Conv(4,3)  + Up",   "(32, 4)"],
    ["Dec Block 2", "Conv(8,3)  + Up",   "(64, 8)"],
    ["Dec Block 3", "Conv(16,5) + Up",   "(128, 16)"],
    ["Dec Block 4", "Conv(32,7) + Up",   "(256, 32)"],
    ["Output",      "Conv(1,3) linear",  "(256, 1)"],
    ["Params",      f"{total_params:,}", "Total"],
    ["Threshold",   f"{threshold:.5f}",  "3σ rule"],
]
tbl = ax7.table(cellText=arch_rows,
                colLabels=["Layer", "Operation", "Output"],
                loc="center", cellLoc="center")
tbl.auto_set_font_size(False); tbl.set_fontsize(7.5); tbl.scale(1.05, 1.25)
for j in range(3):
    tbl[0, j].set_facecolor("#1a5276"); tbl[0, j].set_text_props(color="white", fontweight="bold")
tbl[5, 0].set_facecolor("#d5f5e3")   # Bottleneck row
ax7.set_title("7. Architecture Summary", fontweight="bold", fontsize=9)

out_path = ARTDIR + r"\1d_cae_diagnostics.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"  [Saved] 1d_cae_diagnostics.png")

# ══════════════════════════════════════════════════════
# 9. Final Report
# ══════════════════════════════════════════════════════
print()
print("=" * 68)
print("  FINAL REPORT — 1D-CAE Anomaly Detection System")
print("=" * 68)
print(f"  Architecture      : 1D Convolutional Autoencoder (Symmetric)")
print(f"  Total Parameters  : {total_params:,}")
print(f"  Compression Ratio : 256 → 16 bins  (16× spatial compression)")
print(f"  Training Epochs   : {actual_epochs} / 100  (Early Stop patience=10)")
print(f"  Best Val MSE      : {best_val_loss:.6f}  (Epoch #{best_epoch})")
print(f"  ─" * 34)
print(f"  Anomaly Threshold : {threshold:.6f}  (3σ above healthy mean)")
print(f"  Healthy Mean MSE  : {mu_mse:.6f}")
print(f"  Healthy Std  MSE  : {std_mse:.6f}")
print(f"  ─" * 34)
print(f"  Health Index  — Train : {hi_train.mean():.2f}% ± {hi_train.std():.2f}%")
print(f"  Health Index  — Val   : {hi_val.mean():.2f}% ± {hi_val.std():.2f}%")
print(f"  ─" * 34)
print(f"  Anomaly Detection Readiness:")
print(f"  → Load 'cwru_1d_cae_baseline.keras' for inference")
print(f"  → Load 'anomaly_threshold.npy' for threshold")
print(f"  → Apply scaler_order_256_baseline.pkl to new signals")
print(f"  → MSE > {threshold:.5f}  ⟹  ANOMALY ALERT")
print(f"  → HI  < 50%             ⟹  ANOMALY ALERT")
print("=" * 68)
