"""
Step 5: Frame Matrix Construction + Local Mean Removal
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import kurtosis as scipy_kurt

# ─────────────────────────────────────────────────────────
# تحميل الإشارة الكاملة بعد إزالة DC العام (المرحلة 1)
# ─────────────────────────────────────────────────────────
SIGNAL_PATH = r"C:\Users\HP\.gemini\antigravity\brain\ee7b20eb-796e-4707-b78b-26c7a1375df2\scratch\98_DE_dc_free.npy"
signal = np.load(SIGNAL_PATH)

fs      = 12000.0
rpm     = 1772.0
fr      = rpm / 60.0
N_total = len(signal)

N_win   = 2048
overlap = 0.50
step    = int(N_win * (1 - overlap))   # 1024

# ─────────────────────────────────────────────────────────
# الخطوة 5أ — التقطيع: بناء مصفوفة (M, 2048)
# ─────────────────────────────────────────────────────────
print("=" * 65)
print("  الخطوة 5 — التقطيع وتوليد المصفوفة + إزالة المتوسط المحلي")
print("=" * 65)

M = 1 + (N_total - N_win) // step        # عدد الشبابيك = 471

# ① بناء المصفوفة الخام (M, 2048) باستخدام stride_tricks
from numpy.lib.stride_tricks import as_strided
shape   = (M, N_win)
strides = (signal.strides[0] * step, signal.strides[0])
frames_raw = as_strided(signal, shape=shape, strides=strides).copy()

print(f"\n  ─── 5أ: التقطيع إلى مصفوفة ───")
print(f"  شكل مصفوفة الإطارات الخام : {frames_raw.shape}  (M={M}, N_win={N_win})")
print(f"  الخطوة (Step)              : {step} نقطة")
print(f"  التداخل                    : {int(overlap*100)}%")
print(f"  الحجم في الذاكرة           : {frames_raw.nbytes/1e6:.2f} MB")

# التحقق: كل صف يبدأ بالعينة الصحيحة
for i in [0, 1, 2, M-1]:
    expected_start = i * step
    match = np.allclose(frames_raw[i], signal[expected_start : expected_start + N_win])
    print(f"  تحقق إطار [{i:>3}] : signal[{expected_start}:{expected_start+N_win}]"
          f"  --> {'تطابق ✓' if match else 'خطأ ✗'}")

# ─────────────────────────────────────────────────────────
# الخطوة 5ب — إزالة المتوسط المحلي لكل شباك (Local Mean Removal)
# ─────────────────────────────────────────────────────────
print(f"\n  ─── 5ب: إزالة المتوسط المحلي لكل شباك ───")

# المتوسط المحلي لكل إطار — شكل: (M,)
local_means = np.mean(frames_raw, axis=1)

# البث الصحيح: (M,) --> (M, 1) للطرح من (M, 2048)
frames_centered = frames_raw - local_means[:, np.newaxis]

print(f"  شكل المصفوفة المصحَّحة     : {frames_centered.shape}")
print(f"\n  إحصائيات المتوسطات المحلية (قبل الإزالة):")
print(f"  أكبر متوسط محلي            : {np.max(local_means):.6f} g  (إطار {np.argmax(local_means)})")
print(f"  أصغر متوسط محلي            : {np.min(local_means):.6f} g  (إطار {np.argmin(local_means)})")
print(f"  متوسط المتوسطات المحلية    : {np.mean(local_means):.6f} g")
print(f"  انحراف معياري للمتوسطات    : {np.std(local_means):.6f} g")

# التحقق: متوسط كل إطار بعد الإزالة يجب أن يكون ≈ 0
means_after = np.mean(frames_centered, axis=1)
max_residual = np.max(np.abs(means_after))
print(f"\n  التحقق بعد الإزالة:")
print(f"  أقصى متوسط متبقٍّ           : {max_residual:.2e} g  (يجب أن يكون ≈ 0)")
print(f"  نجاح التحقق                 : {'نعم ✓' if max_residual < 1e-10 else 'فشل ✗'}")

# ─────────────────────────────────────────────────────────
# مقارنة إحصائية: قبل / بعد إزالة المتوسط المحلي
# ─────────────────────────────────────────────────────────
print(f"\n  ─── مقارنة إحصائية: قبل / بعد إزالة المتوسط المحلي ───")

rms_raw  = np.sqrt(np.mean(frames_raw**2,      axis=1))
rms_cen  = np.sqrt(np.mean(frames_centered**2, axis=1))
std_raw  = np.std(frames_raw,      axis=1)
std_cen  = np.std(frames_centered, axis=1)
kurt_raw = np.array([np.mean(((frames_raw[i]  - local_means[i]) / std_raw[i])**4) for i in range(M)])
kurt_cen = np.array([np.mean(((frames_centered[i])/std_cen[i])**4)                 for i in range(M)])

header = f"  {'مقياس':<28} | {'قبل (raw)':<14} | {'بعد (centered)':<14} | تغيير"
print(header)
print("  " + "─" * 70)
stats_compare = [
    ("متوسط RMS (g)",          np.mean(rms_raw),  np.mean(rms_cen)),
    ("متوسط Std Dev (g)",      np.mean(std_raw),  np.mean(std_cen)),
    ("متوسط Kurtosis",         np.mean(kurt_raw), np.mean(kurt_cen)),
    ("RMS المتوسط العام للمتوسطات",np.mean(local_means**2)**0.5, 0.0),
]
for label, before, after in stats_compare:
    delta = after - before
    sign  = "+" if delta >= 0 else ""
    print(f"  {label:<28} | {before:<14.6f} | {after:<14.6f} | {sign}{delta:.6f}")

# ─────────────────────────────────────────────────────────
# حفظ المصفوفة النهائية
# ─────────────────────────────────────────────────────────
SCRATCH = r"C:\Users\HP\.gemini\antigravity\brain\ee7b20eb-796e-4707-b78b-26c7a1375df2\scratch"
OUT_CENTERED = SCRATCH + r"\frames_centered_471x2048.npy"
OUT_MEANS    = SCRATCH + r"\local_means_471.npy"

np.save(OUT_CENTERED, frames_centered)
np.save(OUT_MEANS,    local_means)

print(f"\n  [تم الحفظ] frames_centered  --> frames_centered_471x2048.npy  ({frames_centered.nbytes/1e6:.2f} MB)")
print(f"  [تم الحفظ] local_means      --> local_means_471.npy")

# ─────────────────────────────────────────────────────────
# الرسم البياني المتكامل
# ─────────────────────────────────────────────────────────
fig = plt.figure(figsize=(16, 14))
fig.suptitle(
    "الخطوة 5 — التقطيع وتوليد المصفوفة + إزالة المتوسط المحلي\n"
    f"98.mat  |  M = {M} إطار  |  N_win = {N_win}  |  Overlap = 50%  |  Step = {step}",
    fontsize=12, fontweight="bold"
)
gs = gridspec.GridSpec(4, 3, figure=fig, hspace=0.55, wspace=0.35)

time_win = np.arange(N_win) / fs * 1000   # ms

# ─── 1) Heatmap للمصفوفة (M, N_win) — كثافة الطاقة
ax1 = fig.add_subplot(gs[0, :])
vmax = np.percentile(np.abs(frames_centered), 99)   # تجنب الاستثناءات
im = ax1.imshow(
    frames_centered,
    aspect="auto",
    origin="lower",
    cmap="RdBu_r",
    vmin=-vmax, vmax=vmax,
    extent=[0, N_win/fs*1000, 0, M]
)
fig.colorbar(im, ax=ax1, label="سعة (g)", fraction=0.012, pad=0.01)
ax1.set_title(f"1. Heatmap لمصفوفة المقاطع ({M} × {N_win}) بعد إزالة المتوسط المحلي",
              fontweight="bold")
ax1.set_xlabel("الزمن داخل الشباك (ms)")
ax1.set_ylabel("رقم الإطار (Frame #)")

# ─── 2) إطار واحد: قبل/بعد إزالة المتوسط المحلي
ax2 = fig.add_subplot(gs[1, :2])
i_demo = 50   # إطار اختباري
ax2.plot(time_win, frames_raw[i_demo],      color="#1a5276", lw=0.8, alpha=0.7,
         label=f"قبل الإزالة  (mean={local_means[i_demo]:.5f} g)")
ax2.plot(time_win, frames_centered[i_demo], color="#e74c3c", lw=0.8,
         label=f"بعد الإزالة  (mean≈0)")
ax2.axhline(local_means[i_demo], color="#1a5276", linestyle="--", lw=1.0, alpha=0.5)
ax2.axhline(0,                   color="#e74c3c", linestyle="--", lw=1.0, alpha=0.5)
ax2.set_title(f"2. الإطار #{i_demo} — قبل/بعد إزالة المتوسط المحلي", fontweight="bold")
ax2.set_xlabel("الزمن (ms)"); ax2.set_ylabel("التسارع (g)")
ax2.legend(fontsize=9); ax2.grid(True, linestyle="--", alpha=0.4)

# ─── 3) توزيع المتوسطات المحلية (histogram)
ax3 = fig.add_subplot(gs[1, 2])
ax3.hist(local_means * 1000, bins=35, color="#2980b9", alpha=0.8, edgecolor="white", lw=0.5)
ax3.axvline(np.mean(local_means)*1000, color="red", linestyle="--", lw=1.5,
            label=f"mean = {np.mean(local_means)*1000:.3f} mg")
ax3.set_title("3. توزيع المتوسطات المحلية\n(يجب أن تتمركز حول الصفر)", fontweight="bold", fontsize=9)
ax3.set_xlabel("المتوسط المحلي (mg = 10⁻³ g)"); ax3.set_ylabel("عدد الإطارات")
ax3.legend(fontsize=8); ax3.grid(True, linestyle="--", alpha=0.4)

# ─── 4) RMS per frame — قبل/بعد
ax4 = fig.add_subplot(gs[2, :2])
frame_idx = np.arange(M)
ax4.plot(frame_idx, rms_raw,  color="#1a5276", lw=0.7, alpha=0.6, label="RMS قبل إزالة المتوسط")
ax4.plot(frame_idx, rms_cen,  color="#e74c3c", lw=0.7, label="RMS بعد إزالة المتوسط")
ax4.axhline(np.mean(rms_cen), color="green", linestyle="--", lw=1.0,
            label=f"متوسط RMS بعد = {np.mean(rms_cen):.4f} g")
ax4.set_title(f"4. RMS لكل إطار — قبل/بعد إزالة المتوسط المحلي\n"
              f"(الفرق بين المنحنيين يعكس قيمة المتوسط المحلي لكل إطار)", fontweight="bold", fontsize=9)
ax4.set_xlabel("رقم الإطار"); ax4.set_ylabel("RMS (g)")
ax4.legend(fontsize=8); ax4.grid(True, linestyle="--", alpha=0.4)

# ─── 5) تفاوت المتوسطات المحلية عبر الزمن
ax5 = fig.add_subplot(gs[2, 2])
frame_times = frame_idx * step / fs
ax5.plot(frame_times, local_means * 1000, color="#8e44ad", lw=0.8, alpha=0.8)
ax5.axhline(0, color="black", lw=1.0, linestyle="-")
ax5.fill_between(frame_times, local_means*1000, 0, alpha=0.2, color="#8e44ad")
ax5.set_title("5. تطور المتوسط المحلي عبر الزمن\n(القيم الصغيرة جداً تؤكد غياب اتجاه DC)", fontweight="bold", fontsize=9)
ax5.set_xlabel("الزمن (ثانية)"); ax5.set_ylabel("المتوسط المحلي (mg)")
ax5.grid(True, linestyle="--", alpha=0.4)

# ─── 6) Kurtosis per frame — قبل/بعد
ax6 = fig.add_subplot(gs[3, :2])
ax6.plot(frame_idx, kurt_raw, color="#1a5276", lw=0.7, alpha=0.5, label="Kurtosis قبل الإزالة")
ax6.plot(frame_idx, kurt_cen, color="#e74c3c", lw=0.8, label="Kurtosis بعد الإزالة")
ax6.axhline(3.0, color="green", linestyle="--", lw=1.2, label="مرجع غاوسي K=3.0")
ax6.set_title(f"6. Kurtosis لكل إطار — ثبات حول {np.mean(kurt_cen):.2f} يؤكد صحة العملية",
              fontweight="bold", fontsize=9)
ax6.set_xlabel("رقم الإطار"); ax6.set_ylabel("Kurtosis")
ax6.legend(fontsize=8); ax6.grid(True, linestyle="--", alpha=0.4)

# ─── 7) جدول ملخص نهائي
ax7 = fig.add_subplot(gs[3, 2])
ax7.axis("off")
table_rows = [
    ["طول الشباك $N_w$",    "2048",         "نقطة"],
    ["عدد الإطارات $M$",   "471",           "شباك"],
    ["التداخل",             "50%",           "—"],
    ["الخطوة",             "1024",          "نقطة"],
    ["شكل المصفوفة",       "(471, 2048)",   "—"],
    ["الحجم",              "7.72 MB",       "—"],
    ["أقصى متوسط محلي",    f"{np.max(np.abs(local_means))*1000:.3f}", "mg"],
    ["متوسط بعد الإزالة",  f"{max_residual:.1e}",  "g ≈ 0"],
    ["Kurtosis متوسط",     f"{np.mean(kurt_cen):.4f}", "≈ 3.0 ✓"],
]
col_labels = ["المعلمة", "القيمة", "الوحدة"]
tbl = ax7.table(cellText=table_rows, colLabels=col_labels,
                loc="center", cellLoc="center")
tbl.auto_set_font_size(False); tbl.set_fontsize(8.5); tbl.scale(1.1, 1.4)
for j in range(3):
    tbl[0, j].set_facecolor("#2980b9"); tbl[0, j].set_text_props(color="white", fontweight="bold")
ax7.set_title("7. ملخص الخطوة 5", fontweight="bold", fontsize=9)

out_path = r"C:\Users\HP\.gemini\antigravity\brain\ee7b20eb-796e-4707-b78b-26c7a1375df2\phase2_step5.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\n  [تم الحفظ] {out_path}")
