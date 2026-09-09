"""
Phase 4: Data Splitting & Z-Score Scaling
Step 9 : Train/Val split (80/20) -- no shuffle (temporal order preserved)
Step 10: Fit StandardScaler on X_train only, transform X_val with frozen scaler
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import joblib
from sklearn.preprocessing import StandardScaler

# ─────────────────────────────────────────────────────────
# تحميل المصفوفة الجاهزة من الخطوة 5
# ─────────────────────────────────────────────────────────
SCRATCH = r"C:\Users\HP\.gemini\antigravity\brain\ee7b20eb-796e-4707-b78b-26c7a1375df2\scratch"
frames  = np.load(SCRATCH + r"\frames_centered_471x2048.npy")   # (471, 2048)

M, N_win = frames.shape
print("=" * 65)
print("  المرحلة الرابعة: إدارة البيانات والمعايرة")
print("  Data Splitting & Z-Score Scaling")
print("=" * 65)
print(f"  مصفوفة الإدخال  : {frames.shape}  (M={M} إطار، N_win={N_win})")
print()

# ═══════════════════════════════════════════════════════════
# الخطوة 9 — تقسيم البيانات (80/20) مع الحفاظ على الترتيب الزمني
# ═══════════════════════════════════════════════════════════
print("=" * 65)
print("  الخطوة 9 — تقسيم البيانات (لمنع Data Leakage)")
print("=" * 65)

split_ratio = 0.80
split_idx   = int(M * split_ratio)        # 376

X_train_raw = frames[:split_idx]          # (376, 2048)
X_val_raw   = frames[split_idx:]          # ( 95, 2048)

print(f"\n  نسبة التدريب     : {split_ratio*100:.0f}%")
print(f"  نقطة الانقسام    : الإطار رقم {split_idx}  (زمن ≈ {split_idx*1024/12000:.2f} ثانية)")
print()
print(f"  X_train_raw : {X_train_raw.shape}   "
      f"  الإطارات [0 – {split_idx-1}]      "
      f"  ≈ {split_idx/M*100:.1f}% من البيانات")
print(f"  X_val_raw   : {X_val_raw.shape}    "
      f"  الإطارات [{split_idx} – {M-1}]    "
      f"  ≈ {len(X_val_raw)/M*100:.1f}% من البيانات")

# تحقق: عدم الخلط
assert X_train_raw.shape[0] + X_val_raw.shape[0] == M, "خطأ: مجموع الإطارات لا يساوي الكلي"
assert np.allclose(X_train_raw[-1], frames[split_idx-1]),  "خطأ في نقطة الانقسام"
assert np.allclose(X_val_raw[0],   frames[split_idx]),     "خطأ في نقطة الانقسام"
print(f"\n  التحقق: عدم تداخل Train / Val    --> نجح ✓")
print(f"  التحقق: مجموع {split_idx} + {M-split_idx} = {M}       --> نجح ✓")

# ═══════════════════════════════════════════════════════════
# الخطوة 10 — Z-Score Scaling (Fit on Train Only)
# ═══════════════════════════════════════════════════════════
print()
print("=" * 65)
print("  الخطوة 10 — Z-Score Scaling (تجميد الميزان على Train فقط)")
print("=" * 65)

# ① تهيئة الـ Scaler وتدريبه على Train فقط
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_raw)   # fit + transform

# ② تطبيق نفس الميزان المجمَّد على Val (transform فقط، لا fit)
X_val_scaled   = scaler.transform(X_val_raw)

print(f"\n  الميزان مُدرَّب على   : X_train_raw  ({X_train_raw.shape[0]} إطار فقط)")
print(f"  الميزان مُطبَّق على  : X_val_raw    ({X_val_raw.shape[0]} إطار — بنفس المعاملات)")
print()

# معاملات الـ Scaler المجمَّدة
print(f"  ─── معاملات الـ Scaler المُجمَّدة (من X_train فقط) ───")
print(f"  mean_  (متوسط كل عمود/ميزة) : شكل {scaler.mean_.shape}")
print(f"    المتوسط الكلي لجميع الأعمدة   : {np.mean(scaler.mean_):.6f} g")
print(f"    أقصى انحراف عن الصفر          : {np.max(np.abs(scaler.mean_)):.6f} g")
print(f"  scale_ (std لكل عمود/ميزة)   : شكل {scaler.scale_.shape}")
print(f"    متوسط الانحراف المعياري         : {np.mean(scaler.scale_):.6f} g")
print(f"    min std                         : {np.min(scaler.scale_):.6f} g")
print(f"    max std                         : {np.max(scaler.scale_):.6f} g")

# ─────────────────────────────────────────────────────────
# التحقق من جودة المعايرة
# ─────────────────────────────────────────────────────────
print()
print(f"  ─── التحقق من جودة المعايرة ───")

# Train: يجب أن يكون mean≈0, std≈1 بالتعريف
train_mean_after = np.mean(X_train_scaled)
train_std_after  = np.std(X_train_scaled)
val_mean_after   = np.mean(X_val_scaled)
val_std_after    = np.std(X_val_scaled)

checks = [
    ("Train: متوسط ≈ 0",      abs(train_mean_after) < 1e-6,  f"{train_mean_after:.2e}"),
    ("Train: std ≈ 1.0",       abs(train_std_after - 1) < 0.01, f"{train_std_after:.6f}"),
    ("Val: لا NaN",            not np.any(np.isnan(X_val_scaled)),  "نظيف"),
    ("Val: لا Inf",            not np.any(np.isinf(X_val_scaled)),  "نظيف"),
    ("Val: std معقول (≠ 0)",   val_std_after > 0.5,              f"{val_std_after:.6f}"),
]
all_ok = True
for name, passed, value in checks:
    sym = "[+]" if passed else "[!]"
    status = "PASS" if passed else "FAIL"
    print(f"  {sym}  {name:<30} = {value:<14}  {status}")
    if not passed: all_ok = False

print(f"\n  {'جميع الفحوصات نجحت ✓' if all_ok else 'تحذير: بعض الفحوصات فشلت ✗'}")

# مقارنة التوزيع: Train vs Val بعد المعايرة
print()
print(f"  ─── مقارنة إحصائية: قبل/بعد المعايرة ───")
header = f"  {'المجموعة':<12} | {'mean (قبل)':<14} | {'std (قبل)':<14} | {'mean (بعد)':<14} | {'std (بعد)'}"
print(header)
print("  " + "─" * 72)
for name, raw, scaled in [("X_train", X_train_raw, X_train_scaled),
                           ("X_val",   X_val_raw,   X_val_scaled)]:
    print(f"  {name:<12} | {np.mean(raw):<14.6f} | {np.std(raw):<14.6f} | "
          f"{np.mean(scaled):<14.6f} | {np.std(scaled):.6f}")

# ─────────────────────────────────────────────────────────
# حفظ جميع المخرجات
# ─────────────────────────────────────────────────────────
OUT = r"C:\Users\HP\.gemini\antigravity\brain\ee7b20eb-796e-4707-b78b-26c7a1375df2\scratch"
np.save(OUT + r"\X_train_scaled.npy", X_train_scaled)
np.save(OUT + r"\X_val_scaled.npy",   X_val_scaled)
np.save(OUT + r"\X_train_raw.npy",    X_train_raw)
np.save(OUT + r"\X_val_raw.npy",      X_val_raw)
joblib.dump(scaler, OUT + r"\scaler_98_baseline.pkl")

print()
print(f"  [تم الحفظ] X_train_scaled      --> {X_train_scaled.shape}  ({X_train_scaled.nbytes/1e6:.2f} MB)")
print(f"  [تم الحفظ] X_val_scaled        --> {X_val_scaled.shape}    ({X_val_scaled.nbytes/1e6:.2f} MB)")
print(f"  [تم الحفظ] X_train_raw         --> {X_train_raw.shape}")
print(f"  [تم الحفظ] X_val_raw           --> {X_val_raw.shape}")
print(f"  [تم الحفظ] scaler_98_baseline.pkl  --> كائن StandardScaler مُجمَّد للاستخدام لاحقاً")

# ─────────────────────────────────────────────────────────
# الرسم البياني الشامل
# ─────────────────────────────────────────────────────────
fig = plt.figure(figsize=(16, 14))
fig.suptitle(
    "المرحلة الرابعة: Data Splitting & Z-Score Scaling\n"
    f"X_train: {X_train_raw.shape}  |  X_val: {X_val_raw.shape}  "
    f"|  Scaler fit on TRAIN only (Anti Data-Leakage)",
    fontsize=11, fontweight="bold"
)
gs = gridspec.GridSpec(4, 3, figure=fig, hspace=0.55, wspace=0.35)
frame_times = np.arange(M) * 1024 / 12000   # الزمن لكل إطار

# ─── 1) Heatmap قبل/بعد المعايرة — Train
ax1a = fig.add_subplot(gs[0, :2])
vmax_raw = np.percentile(np.abs(X_train_raw), 99)
im = ax1a.imshow(X_train_raw, aspect="auto", origin="lower",
                 cmap="RdBu_r", vmin=-vmax_raw, vmax=vmax_raw,
                 extent=[0, N_win, 0, split_idx])
fig.colorbar(im, ax=ax1a, label="g", fraction=0.012, pad=0.01)
ax1a.set_title(f"1. X_train_raw ({X_train_raw.shape}) — قبل المعايرة", fontweight="bold", fontsize=9)
ax1a.set_xlabel("العينة داخل الإطار"); ax1a.set_ylabel("رقم الإطار (Train)")

ax1b = fig.add_subplot(gs[0, 2])
vmax_sc = np.percentile(np.abs(X_train_scaled), 99)
ax1b.imshow(X_train_scaled, aspect="auto", origin="lower",
            cmap="RdBu_r", vmin=-vmax_sc, vmax=vmax_sc,
            extent=[0, N_win, 0, split_idx])
ax1b.set_title(f"2. X_train_scaled — بعد المعايرة", fontweight="bold", fontsize=9)
ax1b.set_xlabel("العينة"); ax1b.set_ylabel("رقم الإطار")

# ─── 2) توزيع قيم Train: قبل/بعد
ax2 = fig.add_subplot(gs[1, :2])
ax2.hist(X_train_raw.ravel(),    bins=150, density=True, alpha=0.55,
         color="#1a5276", label=f"Train قبل  (mean={np.mean(X_train_raw):.4f}, std={np.std(X_train_raw):.4f})")
ax2.hist(X_train_scaled.ravel(), bins=150, density=True, alpha=0.55,
         color="#e74c3c", label=f"Train بعد  (mean={np.mean(X_train_scaled):.4f}, std={np.std(X_train_scaled):.4f})")
ax2.set_title("3. توزيع قيم X_train: قبل / بعد Z-Score Scaling", fontweight="bold", fontsize=9)
ax2.set_xlabel("السعة (g)"); ax2.set_ylabel("الكثافة الاحتمالية")
ax2.legend(fontsize=8); ax2.grid(True, linestyle="--", alpha=0.4)
ax2.set_xlim(-2, 2)

# ─── 3) Val: قبل/بعد
ax3 = fig.add_subplot(gs[1, 2])
ax3.hist(X_val_raw.ravel(),    bins=100, density=True, alpha=0.55,
         color="#2980b9", label=f"Val قبل  (std={np.std(X_val_raw):.4f})")
ax3.hist(X_val_scaled.ravel(), bins=100, density=True, alpha=0.55,
         color="#e67e22", label=f"Val بعد  (std={np.std(X_val_scaled):.4f})")
ax3.set_title("4. توزيع قيم X_val: قبل / بعد", fontweight="bold", fontsize=9)
ax3.set_xlabel("السعة"); ax3.set_ylabel("الكثافة")
ax3.legend(fontsize=8); ax3.grid(True, linestyle="--", alpha=0.4)
ax3.set_xlim(-2, 2)

# ─── 4) mean_ و scale_ الـ Scaler لكل عمود
ax4 = fig.add_subplot(gs[2, :2])
col_idx = np.arange(N_win)
ax4.plot(col_idx, scaler.mean_,  color="#1a5276", lw=0.7, label="mean_ (متوسط كل عمود/نقطة)")
ax4.plot(col_idx, scaler.scale_, color="#e74c3c", lw=0.7, label="scale_ (std لكل عمود/نقطة)")
ax4.axhline(0,  color="#1a5276", linestyle="--", lw=0.8, alpha=0.4)
ax4.axhline(np.mean(scaler.scale_), color="#e74c3c", linestyle="--", lw=0.8, alpha=0.4,
            label=f"متوسط scale_ = {np.mean(scaler.scale_):.4f}")
ax4.set_title("5. معاملات الـ Scaler (مُجمَّدة من Train): mean_ و scale_ لكل نقطة زمنية",
              fontweight="bold", fontsize=9)
ax4.set_xlabel("رقم العينة داخل الإطار [0–2047]"); ax4.set_ylabel("القيمة (g)")
ax4.legend(fontsize=8); ax4.grid(True, linestyle="--", alpha=0.4)

# ─── 5) RMS عبر الزمن: Train vs Val (بعد المعايرة)
ax5 = fig.add_subplot(gs[2, 2])
rms_train = np.sqrt(np.mean(X_train_scaled**2, axis=1))
rms_val   = np.sqrt(np.mean(X_val_scaled**2,   axis=1))
t_train = frame_times[:split_idx]
t_val   = frame_times[split_idx:]
ax5.plot(t_train, rms_train, color="#2980b9", lw=0.9, label=f"Train RMS (n={split_idx})")
ax5.plot(t_val,   rms_val,   color="#e67e22", lw=0.9, label=f"Val RMS (n={M-split_idx})")
ax5.axvline(frame_times[split_idx], color="black", linestyle="--", lw=1.5, label="نقطة الانقسام")
ax5.set_title("6. RMS (بعد المعايرة)\nعبر Train ثم Val", fontweight="bold", fontsize=9)
ax5.set_xlabel("الزمن (ثانية)"); ax5.set_ylabel("RMS (scaled)")
ax5.legend(fontsize=7); ax5.grid(True, linestyle="--", alpha=0.4)

# ─── 6) مخطط انتشار: Data Leakage التوضيحي
ax6 = fig.add_subplot(gs[3, :2])
# إظهار فارق توزيع Val بمقياس Train
val_mean_per_frame = np.mean(X_val_scaled, axis=1)
train_mean_per_frame = np.mean(X_train_scaled, axis=1)
ax6.plot(np.arange(split_idx),           train_mean_per_frame,
         ".", color="#2980b9", ms=4, alpha=0.6, label=f"Train (n={split_idx})")
ax6.plot(np.arange(split_idx, M), val_mean_per_frame,
         ".", color="#e67e22", ms=5, alpha=0.8, label=f"Val   (n={M-split_idx})")
ax6.axhline(0, color="black", lw=1.0, linestyle="-")
ax6.axvline(split_idx, color="red", linestyle="--", lw=1.5, label="نقطة الانقسام (80%)")
ax6.set_title("7. متوسط كل إطار بعد المعايرة\n"
              "(قيم Val ليست صفراً بالضرورة — هذا طبيعي ومقصود)",
              fontweight="bold", fontsize=9)
ax6.set_xlabel("رقم الإطار"); ax6.set_ylabel("متوسط الإطار (scaled)")
ax6.legend(fontsize=8); ax6.grid(True, linestyle="--", alpha=0.4)

# ─── 7) جدول ملخص نهائي
ax7 = fig.add_subplot(gs[3, 2])
ax7.axis("off")
rows = [
    ["إجمالي الإطارات M",    "471",           "—"],
    ["X_train_raw",          "(376, 2048)",   "80%"],
    ["X_val_raw",            "(95, 2048)",    "20%"],
    ["نقطة الانقسام",        "إطار #376",     "≈ 32.4 s"],
    ["Scaler.fit على",       "Train فقط",     "Anti-Leakage"],
    ["Train mean (بعد)",     f"{np.mean(X_train_scaled):.2e}", "≈ 0"],
    ["Train std (بعد)",      f"{np.std(X_train_scaled):.6f}",  "= 1.0"],
    ["Val std (بعد)",        f"{np.std(X_val_scaled):.6f}",    "مقبول"],
    ["Scaler محفوظ كـ",     ".pkl",          "للأعطال+NASA"],
]
tbl = ax7.table(cellText=rows, colLabels=["المعلمة", "القيمة", "ملاحظة"],
                loc="center", cellLoc="center")
tbl.auto_set_font_size(False); tbl.set_fontsize(8); tbl.scale(1.05, 1.38)
for j in range(3):
    tbl[0, j].set_facecolor("#2980b9")
    tbl[0, j].set_text_props(color="white", fontweight="bold")
for i in [5, 6]:
    tbl[i, 2].set_facecolor("#d5f5e3")
ax7.set_title("8. ملخص المرحلة الرابعة", fontweight="bold", fontsize=9)

out_path = r"C:\Users\HP\.gemini\antigravity\brain\ee7b20eb-796e-4707-b78b-26c7a1375df2\phase4_splitting_scaling.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\n  [تم الحفظ] {out_path}")
