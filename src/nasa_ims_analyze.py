import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. Configuration & Helper Functions
# ==========================================
fs = 20000.0           # NASA sampling rate (20 kHz)
rpm = 2000.0           # Constant shaft speed
fr = rpm / 60.0        # Shaft rotational frequency (33.33 Hz)

SCRATCH = r"C:\Users\HP\.gemini\antigravity\brain\ee7b20eb-796e-4707-b78b-26c7a1375df2\scratch\2nd_test"
HEALTHY_FILE = SCRATCH + r"\2004.02.12.10.32.39"   # Day 1 — very first snapshot
FAULTY_FILE  = SCRATCH + r"\2004.02.19.05.02.39"   # Feb 19 05:02 — peak RMS failure zone

# SKF 6203 bearing fault frequencies at 2000 RPM (33.33 Hz)
# From NASA IMS documentation
BPFO = 236.4   # Ball Pass Frequency Outer race (Hz) ~ 7.09x
BPFI = 296.9   # Ball Pass Frequency Inner race (Hz) ~ 8.91x
BSF  = 139.9   # Ball Spin Frequency (Hz)            ~ 4.20x

def compute_metrics(signal):
    mean_val = np.mean(signal)
    std_val  = np.std(signal)
    rms_val  = np.sqrt(np.mean(signal**2))
    peak_val = np.max(np.abs(signal))
    kurtosis_val = np.mean(((signal - mean_val) / std_val) ** 4)
    crest_factor = peak_val / rms_val if rms_val > 0 else 0
    return dict(mean=mean_val, std=std_val, rms=rms_val, peak=peak_val,
                kurtosis=kurtosis_val, crest_factor=crest_factor)

def get_fft(signal, fs):
    N = len(signal)
    fft_mag = (2.0 / N) * np.abs(np.fft.rfft(signal))
    freqs   = np.fft.rfftfreq(N, d=1.0/fs)
    return freqs, fft_mag

def get_order_spectrum(signal, fs, fr, num_bins=1024, max_order=25.0):
    freqs, fft_mag = get_fft(signal, fs)
    orders = freqs / fr
    grid   = np.linspace(0.01, max_order, num_bins)
    return grid, np.interp(grid, orders, fft_mag)

# ==========================================
# 2. Load Snapshots
# ==========================================
print("Loading snapshots...")
sig_healthy_all = np.loadtxt(HEALTHY_FILE, delimiter="\t")
sig_faulty_all  = np.loadtxt(FAULTY_FILE,  delimiter="\t")
sig_healthy = sig_healthy_all[:, 0]   # Bearing 1 (column 0)
sig_faulty  = sig_faulty_all[:, 0]    # Bearing 1 (column 0)
N = len(sig_healthy)

print(f"Snapshot shape: {sig_healthy_all.shape}")
print(f"Samples: {N}, Duration: {N/fs:.4f} s, Nyquist: {fs/2:.0f} Hz")

# ==========================================
# 3. Statistical Diagnostics
# ==========================================
m_h = compute_metrics(sig_healthy)
m_f = compute_metrics(sig_faulty)

print("\n" + "=" * 68)
print(f"  {'Metric':<24} | {'Day 1 (Healthy)':<16} | {'Feb-19 (Failure)':<16} | Change")
print("=" * 68)
rows = [
    ("RMS (g)", "rms"),
    ("Kurtosis", "kurtosis"),
    ("Peak Amp (g)", "peak"),
    ("Crest Factor", "crest_factor"),
    ("Std Dev (g)", "std"),
]
for label, key in rows:
    h = m_h[key]; f = m_f[key]
    ratio = f / h if h != 0 else float("inf")
    print(f"  {label:<24} | {h:<16.4f} | {f:<16.4f} | x{ratio:.1f}")
print("=" * 68)

# Top FFT peaks
print("\nTop 5 Spectral Peaks - HEALTHY (Bearing 1):")
freqs_h, fft_h = get_fft(sig_healthy, fs)
for idx in np.argsort(fft_h)[::-1][1:6]:   # skip DC
    print(f"  {freqs_h[idx]:8.2f} Hz | Order: {freqs_h[idx]/fr:.2f}x | Amp: {fft_h[idx]:.6f} g")

print("\nTop 5 Spectral Peaks - FAULTY (Bearing 1):")
freqs_f, fft_f = get_fft(sig_faulty, fs)
for idx in np.argsort(fft_f)[::-1][1:6]:   # skip DC
    print(f"  {freqs_f[idx]:8.2f} Hz | Order: {freqs_f[idx]/fr:.2f}x | Amp: {fft_f[idx]:.6f} g")

# ==========================================
# 4. Multi-Domain Comparative Plot
# ==========================================
order_grid, order_spec_h = get_order_spectrum(sig_healthy, fs, fr)
_,          order_spec_f = get_order_spectrum(sig_faulty,  fs, fr)
t_plot = np.arange(1000) / fs  # first 50 ms

fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle(
    "NASA IMS Test 2 -- Bearing 1 Run-to-Failure Analysis\n"
    "Day 1 Healthy (2004-02-12 10:32) vs. Imminent Failure (2004-02-19 05:02)"
    f"    fs={int(fs/1000)} kHz,  fr={fr:.2f} Hz (2000 RPM)",
    fontsize=11, fontweight="bold", y=0.99
)

# ---- Panel 1: Healthy Time Domain ----
ax = axes[0, 0]
ax.plot(t_plot * 1000, sig_healthy[:1000], color="#004b87", lw=0.8)
ax.set_title(f"(1) Time Domain -- Day 1 Healthy  [RMS={m_h['rms']:.4f} g, K={m_h['kurtosis']:.2f}]",
             fontweight="bold", fontsize=10)
ax.set_xlabel("Time (ms)"); ax.set_ylabel("Acceleration (g)")
ax.grid(True, linestyle="--", alpha=0.5)

# ---- Panel 2: Faulty Time Domain ----
ax = axes[0, 1]
ax.plot(t_plot * 1000, sig_faulty[:1000], color="#c0392b", lw=0.8)
ax.set_title(f"(2) Time Domain -- Failure Zone  [RMS={m_f['rms']:.4f} g, K={m_f['kurtosis']:.2f}]",
             fontweight="bold", fontsize=10, color="#c0392b")
ax.set_xlabel("Time (ms)")
ax.grid(True, linestyle="--", alpha=0.5)

# ---- Panel 3: Order Spectrum Healthy ----
ax = axes[1, 0]
ax.plot(order_grid, order_spec_h, color="#27ae60", lw=1.1)
ax.set_title(f"(3) Order Spectrum -- Healthy", fontweight="bold", fontsize=10)
ax.set_xlabel(f"Order (x fr={fr:.2f} Hz)")
ax.set_ylabel("Magnitude (g)")
ax.set_xlim(0.5, 20.0)
for order, label, col in [(BPFO/fr, "BPFO", "purple"), (BPFI/fr, "BPFI", "darkorange"), (BSF/fr, "BSF", "teal")]:
    ax.axvline(order, color=col, linestyle=":", lw=1.2, label=f"{label}={order:.1f}x")
ax.legend(fontsize=8, loc="upper right")
ax.grid(True, linestyle="--", alpha=0.5)

# ---- Panel 4: Order Spectrum Faulty ----
ax = axes[1, 1]
ax.plot(order_grid, order_spec_f, color="#e67e22", lw=1.1)
ax.set_title("(4) Order Spectrum -- Failure (Fault Harmonics)", fontweight="bold", fontsize=10, color="#c0392b")
ax.set_xlabel(f"Order (x fr={fr:.2f} Hz)")
ax.set_xlim(0.5, 20.0)
for order, label, col in [(BPFO/fr, "BPFO", "purple"), (BPFI/fr, "BPFI", "darkorange"), (BSF/fr, "BSF", "teal")]:
    ax.axvline(order,     color=col, linestyle=":",  lw=1.4, label=f"{label}={order:.1f}x")
    ax.axvline(order*2,   color=col, linestyle="--", lw=0.8, alpha=0.6, label=f"2x{label}")
    ax.axvline(order*3,   color=col, linestyle="--", lw=0.6, alpha=0.4)
ax.legend(fontsize=7, loc="upper right", ncol=2)
ax.grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
out_path = r"C:\Users\HP\.gemini\antigravity\brain\ee7b20eb-796e-4707-b78b-26c7a1375df2\nasa_ims_analysis.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nPlot saved to {out_path}")
