"""
Phase 2: Windowing & Slicing --- 98.mat (DC-free signal)
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch

# ─────────────────────────────────────────────────────────
# تحميل الإشارة المصحَّحة من المرحلة الأولى
# ─────────────────────────────────────────────────────────
SIGNAL_PATH = r"C:\Users\HP\.gemini\antigravity\brain\ee7b20eb-796e-4707-b78b-26c7a1375df2\scratch\98_DE_dc_free.npy"
signal = np.load(SIGNAL_PATH)

fs      = 12000.0          # Hz
rpm     = 1772.0
fr      = rpm / 60.0       # 29.53 Hz
N_total = len(signal)
time    = np.arange(N_total) / fs

print("=" * 62)
print("  المرحلة الثانية: تجزئة الإشارة (Windowing & Slicing)")
print("=" * 62)
print(f"  تردد الأخذ بالعينات  fs = {fs:.0f} Hz")
print(f"  سرعة العمود         RPM = {rpm:.0f}  -->  fr = {fr:.4f} Hz")
print(f"  إجمالي عينات الإشارة N = {N_total:,}")
print()

# ─────────────────────────────────────────────────────────
# الخطوة 4 — مواصفات الشباك الزمني
# ─────────────────────────────────────────────────────────
N_win   = 2048           # طول الشباك (نقطة)
overlap = 0.50           # نسبة التداخل
step    = int(N_win * (1 - overlap))   # = 1024

T_win   = N_win / fs                   # مدة الشباك بالثانية
cycles  = T_win * fr                   # عدد دورات العمود داخل الشباك
freq_res = fs / N_win                  # دقة الترددية (Hz/bin)

# عدد المقاطع
n_frames = 1 + (N_total - N_win) // step

print("=" * 62)
print("  الخطوة 4 — مواصفات الشباك الزمني")
print("=" * 62)
print(f"  طول الشباك       N_win    = {N_win} نقطة")
print(f"  مدة الشباك       T_win    = {T_win:.5f} ثانية  ({T_win*1000:.2f} ms)")
print(f"  دورات العمود     cycles   = {cycles:.2f} دورة كاملة / شباك  (> 5 دورات)")
print(f"  نسبة التداخل     Overlap  = {overlap*100:.0f}%")
print(f"  الخطوة الزمنية   Step     = {step} نقطة  ({step/fs*1000:.2f} ms)")
print(f"  الدقة الترددية   Δf       = {freq_res:.4f} Hz/bin  (= fs / N_win)")
print(f"  عدد المقاطع      n_frames = {n_frames}")
print(f"  التغطية الزمنية الكلية    = {(n_frames-1)*step/fs + N_win/fs:.3f} s  من {N_total/fs:.3f} s")
print()

# ─────────────────────────────────────────────────────────
# بناء مصفوفة المقاطع (Frame Matrix)
# ─────────────────────────────────────────────────────────
# طريقة المشاهدة باستخدام stride_tricks (فعّالة جداً — بدون نسخ)
from numpy.lib.stride_tricks import as_strided

# إنشاء مصفوفة (n_frames, N_win) بكفاءة
shape   = (n_frames, N_win)
strides = (signal.strides[0] * step, signal.strides[0])
frames  = as_strided(signal, shape=shape, strides=strides).copy()

print("=" * 62)
print("  بناء مصفوفة المقاطع (Frame Matrix)")
print("=" * 62)
print(f"  شكل مصفوفة المقاطع: {frames.shape}")
print(f"  (n_frames={n_frames}, N_win={N_win})")
print(f"  الحجم في الذاكرة  : {frames.nbytes / 1e6:.2f} MB")

# التحقق من صحة المقطع الأول والأخير
print()
print(f"  -- تحقق من صحة التجزئة --")
print(f"  المقطع 0   : signal[0     : {N_win}]  -->  RMS = {np.sqrt(np.mean(frames[0]**2)):.6f} g")
print(f"  المقطع 1   : signal[{step}  : {step+N_win}]  -->  RMS = {np.sqrt(np.mean(frames[1]**2)):.6f} g")
print(f"  المقطع آخر : signal[{(n_frames-1)*step} : {(n_frames-1)*step+N_win}]  -->  RMS = {np.sqrt(np.mean(frames[-1]**2)):.6f} g")

# حساب RMS وKurtosis لكل مقطع
rms_per_frame  = np.sqrt(np.mean(frames**2, axis=1))
mean_per_frame = np.mean(frames, axis=1)
std_per_frame  = np.std(frames,  axis=1)
kurt_per_frame = np.mean(((frames - mean_per_frame[:, None]) / std_per_frame[:, None])**4, axis=1)

print()
print(f"  -- إحصائيات RMS عبر جميع المقاطع --")
print(f"  RMS المتوسط     : {np.mean(rms_per_frame):.6f} g")
print(f"  RMS الأقصى      : {np.max(rms_per_frame):.6f} g  (في المقطع {np.argmax(rms_per_frame)})")
print(f"  RMS الأدنى      : {np.min(rms_per_frame):.6f} g  (في المقطع {np.argmin(rms_per_frame)})")
print(f"  Kurtosis المتوسط: {np.mean(kurt_per_frame):.4f}")
print()

# حفظ مصفوفة المقاطع لاستخدامها في المرحلة الثالثة
FRAMES_PATH = r"C:\Users\HP\.gemini\antigravity\brain\ee7b20eb-796e-4707-b78b-26c7a1375df2\scratch\frames_2048_50pct.npy"
np.save(FRAMES_PATH, frames)
print(f"  [تم الحفظ] frames  --> frames_2048_50pct.npy")

# ─────────────────────────────────────────────────────────
# الرسم البياني المتكامل
# ─────────────────────────────────────────────────────────
hann_win  = np.hanning(N_win)
rect_win  = np.ones(N_win)
hamm_win  = np.hamming(N_win)

fig = plt.figure(figsize=(16, 13))
fig.suptitle(
    "المرحلة الثانية — تجزئة الإشارة (Windowing & Slicing)\n"
    f"N_win = {N_win} pts ({T_win*1000:.1f} ms)  |  Overlap = {int(overlap*100)}%  |  Step = {step} pts  |  n_frames = {n_frames}",
    fontsize=12, fontweight="bold"
)
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.50, wspace=0.35)

# ── 1) مخطط التجزئة الشاملة (تصور التداخل)
ax1 = fig.add_subplot(gs[0, :])
seg_show = 8000   # أول ~0.67 ثانية
ax1.plot(time[:seg_show], signal[:seg_show], color="#1a5276", lw=0.6, label="الإشارة الكاملة", alpha=0.7)
# رسم أول 6 مقاطع مع ظلال
colors_w = ["#2ecc71", "#e74c3c", "#f39c12", "#9b59b6", "#1abc9c", "#e67e22"]
for i in range(6):
    x_start = i * step / fs
    x_end   = (i * step + N_win) / fs
    ax1.axvspan(x_start, x_end, alpha=0.12, color=colors_w[i % len(colors_w)])
    ax1.axvline(x_start, color=colors_w[i % len(colors_w)], lw=1.0, linestyle="--", alpha=0.6)
    mid = (x_start + x_end) / 2
    ax1.text(mid, np.max(signal[:seg_show]) * 0.88, f"W{i}", ha="center", fontsize=8,
             color=colors_w[i % len(colors_w)], fontweight="bold")
ax1.set_title("1. تصور التجزئة مع التداخل 50% (أول 6 مقاطع — أول 0.67 ثانية)", fontweight="bold")
ax1.set_xlabel("الزمن (ثانية)")
ax1.set_ylabel("التسارع (g)")
ax1.legend(fontsize=9, loc="upper right")
ax1.grid(True, linestyle="--", alpha=0.4)

# ── 2) المقارنة بين دوال الشباك
ax2 = fig.add_subplot(gs[1, 0])
t_w = np.arange(N_win) / fs * 1000   # بالـ ms
ax2.plot(t_w, hann_win,  color="#2980b9", lw=1.5, label="Hann (Hanning)")
ax2.plot(t_w, hamm_win,  color="#e74c3c", lw=1.5, linestyle="--", label="Hamming")
ax2.plot(t_w, rect_win,  color="#27ae60", lw=1.2, linestyle=":", label="Rectangular")
ax2.set_title("2. مقارنة دوال الشباك الزمني", fontweight="bold")
ax2.set_xlabel("الزمن (ms)"); ax2.set_ylabel("السعة (معامل الوزن)")
ax2.legend(fontsize=8); ax2.grid(True, linestyle="--", alpha=0.5)

# ── 3) تأثير الشباك على الطيف (leakage)
ax3 = fig.add_subplot(gs[1, 1])
f0 = fr  # تردد محاكاة ~ 29.53 Hz
t_demo = np.arange(N_win) / fs
tone = np.sin(2 * np.pi * f0 * t_demo) + 0.5 * np.sin(2 * np.pi * (f0 + 15) * t_demo)
freqs_demo = np.fft.rfftfreq(N_win, d=1/fs)
def norm_fft(sig, win):
    return (2/N_win) * np.abs(np.fft.rfft(sig * win))
ax3.plot(freqs_demo, norm_fft(tone, rect_win), color="#27ae60", lw=0.9, alpha=0.8, label="Rectangular (تسرب عالٍ)")
ax3.plot(freqs_demo, norm_fft(tone, hann_win), color="#2980b9", lw=1.3, label="Hann (تسرب منخفض)")
ax3.set_xlim(0, 200); ax3.set_ylim(0, None)
ax3.set_title("3. تأثير الشباك على التسرب الطيفي\n(إشارة توضيحية: نغمتان قريبتان)", fontweight="bold", fontsize=9)
ax3.set_xlabel("التردد (Hz)"); ax3.set_ylabel("السعة (g)")
ax3.legend(fontsize=8); ax3.grid(True, linestyle="--", alpha=0.5)

# ── 4) مقطعان متتاليان (W0 و W1) لإظهار التداخل
ax4 = fig.add_subplot(gs[1, 2])
t_f = np.arange(N_win) / fs * 1000
ax4.plot(t_f,          frames[0], color="#2980b9", lw=0.8, alpha=0.8, label=f"W0: [0:{N_win}]")
ax4.plot(t_f + step/fs*1000, frames[1], color="#e74c3c", lw=0.8, alpha=0.8, label=f"W1: [{step}:{step+N_win}]")
ax4.axvspan(step/fs*1000, N_win/fs*1000, alpha=0.15, color="gray", label=f"تداخل 50%")
ax4.set_title("4. مقطعان متتاليان مع منطقة التداخل", fontweight="bold", fontsize=9)
ax4.set_xlabel("الزمن (ms)"); ax4.set_ylabel("التسارع (g)")
ax4.legend(fontsize=7); ax4.grid(True, linestyle="--", alpha=0.5)

# ── 5) RMS لكل مقطع (Temporal RMS Trend)
ax5 = fig.add_subplot(gs[2, :2])
frame_times = np.arange(n_frames) * step / fs
ax5.plot(frame_times, rms_per_frame, color="#2980b9", lw=0.9, label="RMS لكل مقطع")
ax5.axhline(np.mean(rms_per_frame), color="red", linestyle="--", lw=1.2,
            label=f"متوسط RMS = {np.mean(rms_per_frame):.4f} g")
ax5.fill_between(frame_times, rms_per_frame,
                  np.mean(rms_per_frame), alpha=0.15, color="#2980b9")
ax5.set_title(f"5. مخطط RMS عبر الزمن ({n_frames} مقطع)\n"
              f"ثبات RMS يؤكد ثبات حالة المحمل طوال 40 ثانية", fontweight="bold", fontsize=9)
ax5.set_xlabel("الزمن (ثانية)"); ax5.set_ylabel("RMS (g)")
ax5.legend(fontsize=8); ax5.grid(True, linestyle="--", alpha=0.5)

# ── 6) Kurtosis لكل مقطع
ax6 = fig.add_subplot(gs[2, 2])
ax6.plot(frame_times, kurt_per_frame, color="#8e44ad", lw=0.8, label="Kurtosis لكل مقطع")
ax6.axhline(3.0, color="green", linestyle="--", lw=1.2, label="قيمة غاوسية = 3.0")
ax6.axhline(np.mean(kurt_per_frame), color="red", linestyle=":", lw=1.0,
            label=f"متوسط K = {np.mean(kurt_per_frame):.3f}")
ax6.set_title("6. Kurtosis لكل مقطع\n(ثابت حول 3.0 يؤكد غياب الصدمات)", fontweight="bold", fontsize=9)
ax6.set_xlabel("الزمن (ثانية)"); ax6.set_ylabel("Kurtosis")
ax6.legend(fontsize=7); ax6.grid(True, linestyle="--", alpha=0.5)

plt.tight_layout(rect=[0, 0, 1, 0.96])
out_path = r"C:\Users\HP\.gemini\antigravity\brain\ee7b20eb-796e-4707-b78b-26c7a1375df2\phase2_windowing.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\n  [تم الحفظ] {out_path}")
