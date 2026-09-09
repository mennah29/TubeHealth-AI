import numpy as np
import scipy.io
import matplotlib.pyplot as plt

file_path = r"d:\Downloads\New folder (5)\98.mat"
mat_contents = scipy.io.loadmat(file_path)

de_key = [k for k in mat_contents.keys() if "DE_time" in k][0]
signal = mat_contents[de_key].flatten()

fs = 12000.0          # Sampling frequency (12 kHz)
rpm = 1772.0          # Stated motor speed (1 HP load)
fr = rpm / 60.0       # Shaft rotational frequency (~29.53 Hz)
N = len(signal)
time = np.arange(N) / fs

mean_val = np.mean(signal)
std_val = np.std(signal)
rms_val = np.sqrt(np.mean(signal**2))
peak_val = np.max(np.abs(signal))
kurtosis_val = np.mean(((signal - mean_val) / std_val) ** 4)
crest_factor = peak_val / rms_val if rms_val > 0 else 0

print("-" * 45)
print("  FULL BASELINE ANALYSIS REPORT: 98.mat")
print("-" * 45)
print(f"Total Samples Recorded : {N:,}")
print(f"Signal Duration        : {N/fs:.2f} seconds")
print(f"Sampling Frequency     : {fs} Hz")
print(f"Motor Speed (RPM)      : {rpm} RPM (Shaft fr = {fr:.2f} Hz)")
print("-" * 45)
print(f"Mean Amplitude         : {mean_val:.6f} g")
print(f"Standard Deviation     : {std_val:.6f} g")
print(f"RMS (Vibration Energy) : {rms_val:.6f} g")
print(f"Peak Amplitude         : {peak_val:.6f} g")
print(f"Kurtosis               : {kurtosis_val:.4f}  (Nominal ~3.0 for Gaussian noise)")
print(f"Crest Factor           : {crest_factor:.4f}")
print("-" * 45)

# FE (Fan End) check as well for completeness
if any("FE_time" in k for k in mat_contents.keys()):
    fe_key = [k for k in mat_contents.keys() if "FE_time" in k][0]
    fe_signal = mat_contents[fe_key].flatten()
    fe_rms = np.sqrt(np.mean(fe_signal**2))
    fe_kurt = np.mean(((fe_signal - np.mean(fe_signal)) / np.std(fe_signal)) ** 4)
    print(f"FE RMS: {fe_rms:.6f} g, FE Kurtosis: {fe_kurt:.4f}")

# Frequency & Order Domain Analysis
fft_vals = np.fft.rfft(signal)
fft_magnitudes = (2.0 / N) * np.abs(fft_vals)
freqs_hz = np.fft.rfftfreq(N, d=1.0 / fs)

orders = freqs_hz / fr
uniform_orders = np.linspace(0.5, 25.0, 512)
resampled_order_spectrum = np.interp(uniform_orders, orders, fft_magnitudes)

# Peak order frequencies
top_fft_idx = np.argsort(fft_magnitudes)[::-1][:10]
print("\nTop 5 Frequency Peaks:")
for idx in top_fft_idx[:5]:
    print(f"  Freq: {freqs_hz[idx]:.2f} Hz | Order: {orders[idx]:.2f}x | Amp: {fft_magnitudes[idx]:.6f} g")

fig, axes = plt.subplots(3, 1, figsize=(12, 10))

samples_to_plot = int(fs * 0.25)
axes[0].plot(time[:samples_to_plot], signal[:samples_to_plot], color="#004b87", lw=0.8)
axes[0].set_title("1. Raw Time-Domain Vibration Signal (First 0.25 s Window)", fontweight="bold")
axes[0].set_xlabel("Time (seconds)")
axes[0].set_ylabel("Acceleration (g)")
axes[0].grid(True, linestyle="--", alpha=0.6)

axes[1].plot(freqs_hz, fft_magnitudes, color="#c0392b", lw=0.9)
axes[1].set_title("2. Frequency Spectrum (FFT)", fontweight="bold")
axes[1].set_xlabel("Frequency (Hz)")
axes[1].set_ylabel("Amplitude (g)")
axes[1].set_xlim(0, 2000)
axes[1].grid(True, linestyle="--", alpha=0.6)

axes[2].plot(uniform_orders, resampled_order_spectrum, color="#27ae60", lw=1.2)
axes[2].set_title("3. Order-Tracked Spectrum (Normalized to Shaft Speed fr)", fontweight="bold")
axes[2].set_xlabel("Order (x Shaft Speed fr = 29.53 Hz)")
axes[2].set_ylabel("Magnitude (g)")
axes[2].set_xlim(0.5, 20.0)
axes[2].axvline(1.0, color="gray", linestyle=":", label="1x Shaft Speed")
axes[2].axvline(2.0, color="gray", linestyle=":", label="2x Shaft Speed")
axes[2].legend(loc="upper right")
axes[2].grid(True, linestyle="--", alpha=0.6)

plt.tight_layout()
output_img = r"C:\Users\HP\.gemini\antigravity\brain\ee7b20eb-796e-4707-b78b-26c7a1375df2\baseline_analysis_98.png"
plt.savefig(output_img, dpi=150)
print(f"\nPlot saved to {output_img}")
