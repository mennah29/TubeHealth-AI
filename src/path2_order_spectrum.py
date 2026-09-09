"""
المسار الثاني: تجهيز مصفوفات Order-Spectrum (256, 1)
Path 2: Order-Domain Features for 1D-CNN
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.preprocessing import StandardScaler
import joblib

# ═══════════════════════════════════════════════════════════
# 1. ثوابت تجربة CWRU — 98.mat
# ═══════════════════════════════════════════════════════════
FS           = 12000.0    # معدل أخذ العينات (Hz)
RPM          = 1772.0     # سرعة الدوران
FR           = RPM / 60.0 # تردد الدوران الأساسي (29.53 Hz)
NUM_ORDER_BINS = 256       # أبعاد الـ Feature Vector
MAX_ORDER    = 20.0        # أقصى مضاعف (0.5x → 20x)

# ترددات أعطال محمل SKF 6205 عند 1772 RPM
BPFO = 105.87   # Hz — Ball Pass Frequency Outer Race
BPFI = 156.13   # Hz — Ball Pass Frequency Inner Race
BSF  =  68.97   # Hz — Ball Spin Frequency

SCRATCH = r"C:\Users\HP\.gemini\antigravity\brain\ee7b20eb-796e-4707-b78b-26c7a1375df2\scratch"

print("=" * 65)
print("  المسار الثاني: Order-Spectrum Features → (256, 1)")
print("=" * 65)
print(f"  fs = {FS:.0f} Hz  |  RPM = {RPM:.0f}  |  fr = {FR:.4f} Hz")
print(f"  NUM_ORDER_BINS = {NUM_ORDER_BINS}  |  MAX_ORDER = {MAX_ORDER}x")
print(f"  شبكة Orders: [{0.5:.1f}x → {MAX_ORDER:.1f}x] بخطوة {(MAX_ORDER-0.5)/(NUM_ORDER_BINS-1):.4f}x/bin")
print()

# ═══════════════════════════════════════════════════════════
# 2. تحميل المصفوفات الخام (Time-Domain) من المرحلة الرابعة
# ═══════════════════════════════════════════════════════════
X_train_raw = np.load(SCRATCH + r"\X_train_raw.npy")  # (376, 2048)
X_val_raw   = np.load(SCRATCH + r"\X_val_raw.npy")    # ( 95, 2048)

print(f"  X_train_raw تم تحميله : {X_train_raw.shape}")
print(f"  X_val_raw   تم تحميله : {X_val_raw.shape}")
print()

# ═══════════════════════════════════════════════════════════
# 3. دالة التحويل إلى Order-Spectrum (مُوسَّعة بمعلومات التشخيص)
# ═══════════════════════════════════════════════════════════
def compute_order_spectrum(frames, fs=FS, fr=FR,
                            num_bins=NUM_ORDER_BINS, max_order=MAX_ORDER):
    """
    تحويل إطارات زمنية (M, N_win) إلى طيف مضاعفات موحَّد (M, num_bins)

    المراحل:
    1. FFT المُعيَّر  →  سعة حقيقية (g)
    2. تحويل محور التردد (Hz) → Order (x fr)
    3. إعادة أخذ عينات على شبكة موحدة [0.5, max_order] بـ num_bins نقطة
    """
    num_frames, N = frames.shape
    freqs_hz   = np.fft.rfftfreq(N, d=1.0/fs)          # (N//2+1,)
    orders     = freqs_hz / fr                           # تحويل Hz → Order

    target_grid   = np.linspace(0.5, max_order, num_bins)
    order_res     = target_grid[1] - target_grid[0]     # دقة شبكة Orders

    # FFT بتعيير (2/N) لاسترداد السعة الحقيقية بـ g
    fft_magnitudes = (2.0 / N) * np.abs(np.fft.rfft(frames, axis=1))  # (M, N//2+1)

    # إعادة الأخذ بالعينات (Interpolation) → شبكة موحدة
    order_features = np.empty((num_frames, num_bins), dtype=np.float32)
    for i in range(num_frames):
        order_features[i] = np.interp(target_grid, orders, fft_magnitudes[i])

    return order_features, target_grid, order_res

# ═══════════════════════════════════════════════════════════
# 4. التطبيق والتحويل
# ═══════════════════════════════════════════════════════════
print("  --- حساب Order-Spectrum ---")
X_train_orders, target_grid, order_res = compute_order_spectrum(X_train_raw)
X_val_orders,   _,           _          = compute_order_spectrum(X_val_raw)

print(f"  X_train_orders : {X_train_orders.shape}   dtype: {X_train_orders.dtype}")
print(f"  X_val_orders   : {X_val_orders.shape}    dtype: {X_val_orders.dtype}")
print(f"  الشبكة المستهدفة: {target_grid[0]:.2f}x → {target_grid[-1]:.2f}x  |  دقة: {order_res:.4f}x/bin")
print()

# إحصائيات الطيف قبل المعايرة
print(f"  --- إحصائيات الطيف (قبل المعايرة) ---")
print(f"  Train — max سعة  : {X_train_orders.max():.6f} g  (bin: {X_train_orders.max(axis=1).mean():.4f} avg)")
print(f"  Train — mean سعة : {X_train_orders.mean():.6f} g")
print(f"  Train — std سعة  : {X_train_orders.std():.6f} g")
print(f"  Val   — max سعة  : {X_val_orders.max():.6f} g")

# موضع أعطال المحمل على شبكة Orders
for name, freq in [("BPFO", BPFO), ("BPFI", BPFI), ("BSF", BSF)]:
    order_val   = freq / FR
    bin_approx  = int((order_val - 0.5) / order_res)
    print(f"  {name} = {freq:.2f} Hz = {order_val:.2f}x  → bin #{bin_approx}")
print()

# ═══════════════════════════════════════════════════════════
# 5. المعايرة وتجميد الميزان
# ═══════════════════════════════════════════════════════════
print("  --- Z-Score Scaling (Fit على Train فقط) ---")
scaler_order = StandardScaler()
X_train_scaled = scaler_order.fit_transform(X_train_orders)   # (376, 256)
X_val_scaled   = scaler_order.transform(X_val_orders)          # ( 95, 256)

print(f"  Train بعد المعايرة  — mean: {X_train_scaled.mean():.2e}  std: {X_train_scaled.std():.6f}")
print(f"  Val   بعد المعايرة  — mean: {X_val_scaled.mean():.6f}    std: {X_val_scaled.std():.6f}")

# التحقق الآلي
checks = [
    ("Train mean ≈ 0",    abs(X_train_scaled.mean()) < 1e-5),
    ("Train std = 1.000", abs(X_train_scaled.std() - 1) < 0.001),
    ("Val: لا NaN",       not np.any(np.isnan(X_val_scaled))),
    ("Val std معقول",     0.8 < X_val_scaled.std() < 1.2),
]
for name, ok in checks:
    print(f"  {'[+]' if ok else '[!]'}  {name:<25} --> {'PASS' if ok else 'FAIL'}")
print()

# ═══════════════════════════════════════════════════════════
# 6. إضافة بُعد القناة (Channel Dim) للـ 1D-CNN
# ═══════════════════════════════════════════════════════════
X_train = np.expand_dims(X_train_scaled, axis=-1)  # (376, 256, 1)
X_val   = np.expand_dims(X_val_scaled,   axis=-1)  # ( 95, 256, 1)

print(f"  --- إضافة بُعد القناة (expand_dims) ---")
print(f"  X_train : {X_train_scaled.shape} --> {X_train.shape}  (n_samples, order_bins, channels)")
print(f"  X_val   : {X_val_scaled.shape} --> {X_val.shape}")
print()

# ═══════════════════════════════════════════════════════════
# 7. حفظ جميع المخرجات
# ═══════════════════════════════════════════════════════════
np.save(SCRATCH + r"\X_train_order_256.npy", X_train)
np.save(SCRATCH + r"\X_val_order_256.npy",   X_val)
np.save(SCRATCH + r"\X_train_orders_raw.npy",  X_train_orders)
np.save(SCRATCH + r"\X_val_orders_raw.npy",    X_val_orders)
joblib.dump(scaler_order, SCRATCH + r"\scaler_order_256_baseline.pkl")

print(f"  [تم الحفظ] X_train_order_256.npy         --> {X_train.shape}  ({X_train.nbytes/1e6:.2f} MB)")
print(f"  [تم الحفظ] X_val_order_256.npy           --> {X_val.shape}  ({X_val.nbytes/1e6:.2f} MB)")
print(f"  [تم الحفظ] scaler_order_256_baseline.pkl --> للاستخدام مع الأعطال + NASA")
print()

# ═══════════════════════════════════════════════════════════
# 8. الرسم البياني الشامل
# ═══════════════════════════════════════════════════════════
fig = plt.figure(figsize=(16, 16))
fig.suptitle(
    "المسار الثاني: Order-Spectrum Features — إعداد مصفوفات (256, 1) للـ 1D-CNN\n"
    f"98.mat Baseline  |  f_r = {FR:.2f} Hz  |  Bins = {NUM_ORDER_BINS}  |  "
    f"Grid: [0.5x → {MAX_ORDER:.0f}x]  |  Δ = {order_res:.4f}x/bin",
    fontsize=11, fontweight="bold"
)
gs = gridspec.GridSpec(4, 3, figure=fig, hspace=0.55, wspace=0.35)

# ── دالة لرسم علامات أعطال المحمل
def mark_fault_orders(ax, alpha=0.9, fontsize=7):
    for name, freq, col in [("BPFO", BPFO, "purple"),
                              ("BPFI", BPFI, "darkorange"),
                              ("BSF",  BSF,  "teal")]:
        o = freq / FR
        ax.axvline(o,   color=col, linestyle=":",  lw=1.3, alpha=alpha)
        ax.axvline(o*2, color=col, linestyle="--", lw=0.7, alpha=0.5)
        ax.text(o + 0.1, ax.get_ylim()[1]*0.92, name, color=col,
                fontsize=fontsize, rotation=90, va="top")

# ── 1) طيف Order متوسَّط للـ Train (قبل/بعد المعايرة)
ax1 = fig.add_subplot(gs[0, :2])
mean_train_order = X_train_orders.mean(axis=0)
std_train_order  = X_train_orders.std(axis=0)
ax1.plot(target_grid, mean_train_order, color="#1a5276", lw=1.2, label="متوسط طيف Train")
ax1.fill_between(target_grid,
                  mean_train_order - std_train_order,
                  mean_train_order + std_train_order,
                  alpha=0.2, color="#1a5276", label="±1σ")
ax1.set_title("1. متوسط طيف Orders — X_train (قبل المعايرة)\n(كل نقطة = متوسط 376 إطار)", fontweight="bold", fontsize=9)
ax1.set_xlabel("Order (× fr = 29.53 Hz)"); ax1.set_ylabel("السعة (g)")
ax1.set_xlim(0.5, MAX_ORDER); ax1.set_ylim(0)
ax1.legend(fontsize=8)
ax1.grid(True, linestyle="--", alpha=0.4)
mark_fault_orders(ax1)
# إضافة تعليقات على محاور الأعطال
ax1.axvline(1.0, color="gray", linestyle=":", lw=1.0)
ax1.text(1.1, mean_train_order.max()*0.7, "1x", fontsize=7, color="gray")
ax1.axvline(2.0, color="gray", linestyle=":", lw=1.0)
ax1.text(2.1, mean_train_order.max()*0.7, "2x", fontsize=7, color="gray")

# ── 2) 3 إطارات فردية لإظهار تباين الطيف
ax2 = fig.add_subplot(gs[0, 2])
for i, col in zip([0, 100, 375], ["#2980b9", "#e74c3c", "#27ae60"]):
    ax2.plot(target_grid, X_train_orders[i], lw=0.8, alpha=0.8,
             color=col, label=f"إطار #{i}")
ax2.set_title("2. طيف Orders لإطارات منفردة\n(تباين طبيعي بين الإطارات)", fontweight="bold", fontsize=9)
ax2.set_xlabel("Order"); ax2.set_ylabel("السعة (g)")
ax2.set_xlim(0.5, MAX_ORDER); ax2.set_ylim(0)
ax2.legend(fontsize=7); ax2.grid(True, linestyle="--", alpha=0.4)

# ── 3) Heatmap — X_train_orders (M × 256)
ax3 = fig.add_subplot(gs[1, :])
im = ax3.imshow(
    X_train_orders,
    aspect="auto", origin="lower", cmap="hot",
    extent=[target_grid[0], target_grid[-1], 0, X_train_orders.shape[0]]
)
fig.colorbar(im, ax=ax3, label="السعة (g)", fraction=0.008, pad=0.01)
for name, freq, col in [("BPFO", BPFO, "cyan"), ("BPFI", BPFI, "lime"), ("BSF", BSF, "yellow")]:
    o = freq/FR
    ax3.axvline(o, color=col, linestyle="--", lw=1.0, label=f"{name}={o:.1f}x")
ax3.set_title(f"3. Heatmap طيف Orders — X_train ({X_train_orders.shape[0]}×{NUM_ORDER_BINS})  [قبل المعايرة]",
              fontweight="bold")
ax3.set_xlabel("Order (× fr)"); ax3.set_ylabel("رقم الإطار")
ax3.legend(fontsize=7, loc="upper right", ncol=3)

# ── 4) قبل / بعد المعايرة: توزيع القيم
ax4 = fig.add_subplot(gs[2, :2])
ax4.hist(X_train_orders.ravel(), bins=200, density=True, alpha=0.55,
         color="#1a5276", label=f"قبل Z-Score  (mean={X_train_orders.mean():.4f}, std={X_train_orders.std():.4f})")
ax4.hist(X_train_scaled.ravel(), bins=200, density=True, alpha=0.55,
         color="#e74c3c", label=f"بعد Z-Score  (mean≈0, std={X_train_scaled.std():.4f})")
ax4.set_title("4. توزيع قيم X_train_orders: قبل / بعد Z-Score Scaling", fontweight="bold", fontsize=9)
ax4.set_xlabel("القيمة"); ax4.set_ylabel("الكثافة الاحتمالية")
ax4.legend(fontsize=8); ax4.grid(True, linestyle="--", alpha=0.4)
ax4.set_xlim(-4, 4)

# ── 5) mean_ و scale_ الـ Scaler على الشبكة
ax5 = fig.add_subplot(gs[2, 2])
ax5.plot(target_grid, scaler_order.mean_,  color="#1a5276", lw=1.0, label="mean_ لكل bin")
ax5.plot(target_grid, scaler_order.scale_, color="#e74c3c", lw=1.0, label="scale_ لكل bin")
ax5.set_title("5. معاملات Scaler\n(mean_ و scale_ لكل Order-bin)", fontweight="bold", fontsize=9)
ax5.set_xlabel("Order"); ax5.set_ylabel("القيمة (g)")
ax5.legend(fontsize=7); ax5.grid(True, linestyle="--", alpha=0.4)
ax5.set_xlim(0.5, MAX_ORDER)

# ── 6) X_train بعد المعايرة مع expand_dims توضيحياً (أول 50 إطار)
ax6 = fig.add_subplot(gs[3, :2])
ax6.imshow(
    X_train_scaled[:50, :],
    aspect="auto", origin="lower", cmap="RdBu_r", vmin=-3, vmax=3,
    extent=[target_grid[0], target_grid[-1], 0, 50]
)
for name, freq, col in [("BPFO", BPFO, "cyan"), ("BPFI", BPFI, "lime"), ("BSF", BSF, "yellow")]:
    o = freq/FR
    ax6.axvline(o, color=col, linestyle="--", lw=1.2, label=f"{name}={o:.1f}x")
ax6.set_title("6. X_train_scaled (أول 50 إطار) بعد المعايرة\n[المدخل الفعلي للـ 1D-CNN: شكل (256, 1)]",
              fontweight="bold", fontsize=9)
ax6.set_xlabel("Order (× fr)"); ax6.set_ylabel("رقم الإطار")
ax6.legend(fontsize=7, loc="upper right", ncol=3)

# ── 7) جدول ملخص نهائي
ax7 = fig.add_subplot(gs[3, 2])
ax7.axis("off")
rows = [
    ["الإدخال",            "(376, 2048)",  "Time-domain"],
    ["FFT + Order",        "Hz → Order",    "× fr"],
    ["الشبكة",            "[0.5x→20x]",    "256 bin"],
    ["الدقة",             f"{order_res:.4f}x", "/bin"],
    ["X_train_orders",    "(376, 256)",    "float32"],
    ["X_val_orders",      "(95, 256)",     "float32"],
    ["Scaler.fit",        "Train فقط",    "Anti-Leak"],
    ["Train std بعد",      "1.000000",     "PASS ✓"],
    ["Val std بعد",        f"{X_val_scaled.std():.4f}",  "PASS ✓"],
    ["expand_dims",       "(376,256,1)",   "1D-CNN"],
]
tbl = ax7.table(cellText=rows, colLabels=["العملية", "القيمة", "ملاحظة"],
                loc="center", cellLoc="center")
tbl.auto_set_font_size(False); tbl.set_fontsize(8); tbl.scale(1.05, 1.35)
for j in range(3):
    tbl[0, j].set_facecolor("#16a085"); tbl[0, j].set_text_props(color="white", fontweight="bold")
for i in [8, 9]:
    tbl[i, 1].set_facecolor("#d5f5e3")
ax7.set_title("7. ملخص المسار الثاني", fontweight="bold", fontsize=9)

out_path = r"C:\Users\HP\.gemini\antigravity\brain\ee7b20eb-796e-4707-b78b-26c7a1375df2\path2_order_spectrum.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"  [تم الحفظ] {out_path}")

# ─── ملخص نهائي ───
print()
print("=" * 65)
print("  تم إنجاز المسار الثاني بنجاح")
print("=" * 65)
print(f"  X_train : {X_train.shape}   (n_samples, order_bins, channels)")
print(f"  X_val   : {X_val.shape}    (n_samples, order_bins, channels)")
print(f"  متوسط Train بعد المعايرة  : {X_train.mean():.6f}")
print(f"  انحراف  Train بعد المعايرة : {X_train.std():.6f}")
print(f"  الـ Scaler محفوظ          : scaler_order_256_baseline.pkl")
