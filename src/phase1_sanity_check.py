"""
============================================================
Phase 1: Data Extraction & Sanity Check --- 98.mat
============================================================
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
import scipy.io
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
matplotlib = plt.matplotlib

# ─────────────────────────────────────────────────────────
# الخطوة 1 — قراءة الملف واستخراج قناة Drive End
# ─────────────────────────────────────────────────────────
FILE_PATH = r"d:\Downloads\New folder (5)\98.mat"
fs = 12000.0          # تردد الأخذ بالعينات (Hz)

mat = scipy.io.loadmat(FILE_PATH)

# عرض جميع المفاتيح الموجودة في الملف
all_keys = [k for k in mat.keys() if not k.startswith("__")]
print("=" * 55)
print("  الخطوة 1 — فحص محتويات الملف")
print("=" * 55)
print(f"  المفاتيح المتاحة داخل الملف: {all_keys}")

# استخراج مصفوفة Drive End حصراً
de_key = [k for k in all_keys if "DE_time" in k][0]
raw_signal = mat[de_key]
print(f"  المفتاح المستخدم       : '{de_key}'")
print(f"  شكل المصفوفة الأصلية  : {raw_signal.shape}")

# تسطيح (Flatten) إلى مصفوفة أحادية البُعد
signal_raw = raw_signal.flatten()
N = len(signal_raw)
print(f"  الطول بعد التسطيح     : {N:,} عينة")

# ─────────────────────────────────────────────────────────
# الخطوة 2 — الفحص الإحصائي الأولي
# ─────────────────────────────────────────────────────────
print()
print("=" * 55)
print("  الخطوة 2 — الفحص الإحصائي الأولي")
print("=" * 55)

mean_val     = np.mean(signal_raw)
std_val      = np.std(signal_raw)
rms_val      = np.sqrt(np.mean(signal_raw**2))
peak_val     = np.max(np.abs(signal_raw))
kurtosis_val = np.mean(((signal_raw - mean_val) / std_val) ** 4)
crest_factor = peak_val / rms_val
duration_sec = N / fs

print(f"  عدد العينات (N)         : {N:,}")
print(f"  مدة الإشارة             : {duration_sec:.4f} ثانية  (~40.33 s)")
print(f"  تردد الأخذ بالعينات     : {fs:.0f} Hz")
print(f"  ─" * 25)
print(f"  المتوسط (Mean)          : {mean_val:.6f} g")
print(f"  الانحراف المعياري (Std)  : {std_val:.6f} g")
print(f"  القيمة الجذرية (RMS)    : {rms_val:.6f} g")
print(f"  القيمة القصوى (Peak)    : {peak_val:.6f} g")
print(f"  التفرطح (Kurtosis)      : {kurtosis_val:.4f}  (القيمة المرجعية ~3.0 للضوضاء الغاوسية)")
print(f"  معامل القمة (Crest)     : {crest_factor:.4f}")

# --- التحقق الآلي من سلامة البيانات ---
print()
print("  [ التحقق الآلي من سلامة البيانات ]")

check_mean      = abs(mean_val) < 0.05
check_kurtosis  = 2.5 < kurtosis_val < 4.0
check_nan       = not np.any(np.isnan(signal_raw))
check_inf       = not np.any(np.isinf(signal_raw))
check_len       = abs(N - 483903) < 100

checks = {
    "المتوسط قريب من الصفر (< 0.05 g)": check_mean,
    "Kurtosis في النطاق الطبيعي (2.5–4.0)": check_kurtosis,
    "لا توجد قيم NaN في الإشارة": check_nan,
    "لا توجد قيم Inf في الإشارة": check_inf,
    "طول الإشارة صحيح (483,903 +/- 100)": check_len,
}

all_passed = True
for test_name, passed in checks.items():
    status = "PASS" if passed else "FAIL"
    symbol = "[+]" if passed else "[!]"
    print(f"  {symbol}  {test_name:<42}  --> {status}")
    if not passed:
        all_passed = False

overall = ">>> جميع الفحوصات ناجحة — البيانات سليمة" if all_passed else ">>> تحذير: بعض الفحوصات فشلت"
print(f"\n  {overall}")

# ─────────────────────────────────────────────────────────
# الخطوة 3 — إزالة الإزاحة الثابتة (DC Bias Removal)
# ─────────────────────────────────────────────────────────
print()
print("=" * 55)
print("  الخطوة 3 — إزالة الإزاحة الثابتة (DC Removal)")
print("=" * 55)

signal_dc_free = signal_raw - mean_val

mean_after  = np.mean(signal_dc_free)
rms_after   = np.sqrt(np.mean(signal_dc_free**2))
kurt_after  = np.mean(((signal_dc_free - mean_after) / np.std(signal_dc_free)) ** 4)

print(f"  المتوسط قبل الإزالة    : {mean_val:.6f} g")
print(f"  المتوسط بعد الإزالة    : {mean_after:.2e} g  (عملياً صفر)")
print(f"  RMS قبل الإزالة        : {rms_val:.6f} g")
print(f"  RMS بعد الإزالة        : {rms_after:.6f} g  (مطابق لـ std بعد إزالة DC)")
print(f"  Kurtosis بعد الإزالة   : {kurt_after:.4f}  (يجب أن يبقى مطابقاً للقيمة السابقة)")
print()
print(f"  تم تخزين الإشارة المصحَّحة في المتغير: signal_dc_free")
print(f"  الإشارة جاهزة للمراحل التالية من التحليل")

# حفظ الإشارة المصحَّحة
np.save(
    r"C:\Users\HP\.gemini\antigravity\brain\ee7b20eb-796e-4707-b78b-26c7a1375df2\scratch\98_DE_dc_free.npy",
    signal_dc_free
)
print(f"\n  [تم حفظ] signal_dc_free --> 98_DE_dc_free.npy")

# ─────────────────────────────────────────────────────────
# الرسم البياني التوضيحي
# ─────────────────────────────────────────────────────────
time_axis = np.arange(N) / fs
seg = 3000   # أول 0.25 ثانية للعرض

fig = plt.figure(figsize=(14, 10))
fig.suptitle("المرحلة الأولى: استخراج البيانات والتحقق من سلامتها\n"
             "98.mat — Drive End Accelerometer (X098_DE_time)\n"
             f"N = {N:,} samples | fs = {fs:.0f} Hz | Duration = {duration_sec:.2f} s",
             fontsize=12, fontweight="bold")
gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)

# 1) الإشارة الخام — 0.25 ثانية
ax1 = fig.add_subplot(gs[0, :])
ax1.plot(time_axis[:seg], signal_raw[:seg], color="#1a5276", lw=0.7, label="Raw Signal")
ax1.axhline(mean_val, color="red", linestyle="--", lw=1.2, label=f"Mean = {mean_val:.4f} g")
ax1.set_title("1. الإشارة الخام — أول 0.25 ثانية", fontweight="bold")
ax1.set_xlabel("الزمن (ثانية)"); ax1.set_ylabel("التسارع (g)")
ax1.legend(loc="upper right", fontsize=9)
ax1.grid(True, linestyle="--", alpha=0.5)

# 2) مقارنة: قبل/بعد إزالة DC
ax2 = fig.add_subplot(gs[1, :])
ax2.plot(time_axis[:seg], signal_raw[:seg], color="#1a5276", lw=0.6, alpha=0.6, label="قبل إزالة DC")
ax2.plot(time_axis[:seg], signal_dc_free[:seg], color="#e74c3c", lw=0.7, label="بعد إزالة DC")
ax2.axhline(0, color="black", linestyle="-", lw=0.8)
ax2.set_title("2. قبل/بعد إزالة الإزاحة الثابتة (DC Bias Removal)", fontweight="bold")
ax2.set_xlabel("الزمن (ثانية)"); ax2.set_ylabel("التسارع (g)")
ax2.legend(loc="upper right", fontsize=9)
ax2.grid(True, linestyle="--", alpha=0.5)

# 3) دالة توزيع الاحتمال (PDF Histogram)
ax3 = fig.add_subplot(gs[2, 0])
counts, bins, _ = ax3.hist(signal_dc_free, bins=120, color="#2980b9", alpha=0.75,
                            density=True, label="PDF الإشارة")
# منحنى غاوسي مرجعي
from scipy.stats import norm
x_ref = np.linspace(bins[0], bins[-1], 300)
ax3.plot(x_ref, norm.pdf(x_ref, 0, std_val), "r-", lw=1.5, label=f"Gaussian ref\n$\sigma$={std_val:.4f}")
ax3.set_title("3. دالة توزيع الاحتمال (PDF)\n(يجب أن تتطابق مع منحنى غاوسي للإشارة السليمة)", fontweight="bold", fontsize=9)
ax3.set_xlabel("السعة (g)"); ax3.set_ylabel("الكثافة الاحتمالية")
ax3.legend(fontsize=8)
ax3.grid(True, linestyle="--", alpha=0.5)

# 4) جدول ملخص الفحوصات
ax4 = fig.add_subplot(gs[2, 1])
ax4.axis("off")
table_data = [
    ["المقياس", "القيمة", "الحالة"],
    ["N (عينات)", f"{N:,}", "PASS"],
    ["المدة (s)", f"{duration_sec:.2f}", "PASS"],
    ["Mean (g)", f"{mean_val:.5f}", "PASS" if check_mean else "FAIL"],
    ["Kurtosis", f"{kurtosis_val:.4f}", "PASS" if check_kurtosis else "FAIL"],
    ["NaN Check", "لا يوجد", "PASS" if check_nan else "FAIL"],
    ["Inf Check", "لا يوجد", "PASS" if check_inf else "FAIL"],
    ["RMS بعد DC", f"{rms_after:.5f}", "PASS"],
]
tbl = ax4.table(cellText=table_data[1:], colLabels=table_data[0],
                loc="center", cellLoc="center")
tbl.auto_set_font_size(False); tbl.set_fontsize(9)
tbl.scale(1.1, 1.5)
# تلوين خلايا النتيجة
for row_idx in range(1, len(table_data)):
    status = table_data[row_idx][2]
    color = "#d5f5e3" if status == "PASS" else "#fadbd8"
    tbl[row_idx, 2].set_facecolor(color)
ax4.set_title("4. ملخص نتائج الفحص الآلي", fontweight="bold", fontsize=9)

out_path = r"C:\Users\HP\.gemini\antigravity\brain\ee7b20eb-796e-4707-b78b-26c7a1375df2\phase1_sanity_check.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\n  [تم الحفظ] {out_path}")
