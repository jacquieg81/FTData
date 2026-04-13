import matplotlib.pyplot as plt
import csv
import glob
import numpy as np
from scipy.signal import savgol_filter

# =========================
# SETTINGS
# =========================
files = sorted(glob.glob("test*.csv"))
t_common = np.linspace(-2, 2, 500)

print("Found files:", files)

all_fx, all_fy, all_fz = [], [], []
all_time = []
regions = []

# metrics
peak_forces = []
interaction_times = []

# =========================
# LOAD + ALIGN
# =========================
for filename in files:
    t = []
    fx, fy, fz = [], [], []

    with open(filename, 'r') as f:
        reader = csv.reader(f)
        next(reader)

        for row in reader:
            if len(row) != 7:
                continue

            t.append(float(row[0]) / 1000.0)
            fx.append(float(row[1]))
            fy.append(float(row[2]))
            fz.append(float(row[3]))

    t = np.array(t)
    fx = np.array(fx)
    fy = np.array(fy)
    fz = np.array(fz)

    # =========================
    # MAGNITUDE + SMOOTH
    # =========================
    mag = np.sqrt(fx**2 + fy**2 + fz**2)
    mag_smooth = savgol_filter(mag, 31, 3)

    peak_idx = np.argmax(mag_smooth)
    t_aligned = t - t[peak_idx]

    all_time.append(t_aligned)
    all_fx.append(fx)
    all_fy.append(fy)
    all_fz.append(fz)

    # =========================
    # WINDOWED MINIMA (KEY FIX)
    # =========================
    dt = t[1] - t[0]

    START_WINDOW = int(0.35 / dt)
    END_WINDOW = int(0.15 / dt)

    search_start = max(0, peak_idx - START_WINDOW)
    search_end = min(len(mag_smooth), peak_idx + END_WINDOW)

    # ---- start (before peak) ----
    pre = mag_smooth[search_start:peak_idx]
    start_idx = search_start + np.argmin(pre)

    # ---- end (after peak) ----
    post = mag_smooth[peak_idx:search_end]
    end_idx = peak_idx + np.argmin(post)

    regions.append((t_aligned[start_idx], t_aligned[end_idx]))

    # =========================
    # METRICS
    # =========================
    peak_force = mag_smooth[peak_idx]
    interaction_time = t[end_idx] - t[start_idx]

    peak_forces.append(peak_force)
    interaction_times.append(interaction_time)

    print(f"\nFile: {filename}")
    print(f"  Peak force: {peak_force:.2f} N")
    print(f"  Interaction time: {interaction_time:.3f} s")

# =========================
# INTERPOLATE
# =========================
fx_interp, fy_interp, fz_interp = [], [], []

for t, fx, fy, fz in zip(all_time, all_fx, all_fy, all_fz):
    fx_i = np.interp(t_common, t, fx)
    fy_i = np.interp(t_common, t, fy)
    fz_i = np.interp(t_common, t, fz)

    fx_interp.append(fx_i)
    fy_interp.append(fy_i)
    fz_interp.append(fz_i)

fx_interp = np.array(fx_interp)
fy_interp = np.array(fy_interp)
fz_interp = np.array(fz_interp)

# =========================
# MEAN SIGNAL
# =========================
fx_mean = np.mean(fx_interp, axis=0)
fy_mean = np.mean(fy_interp, axis=0)
fz_mean = np.mean(fz_interp, axis=0)

# mean magnitude
mag_mean = np.sqrt(fx_mean**2 + fy_mean**2 + fz_mean**2)
mean_peak_force_curve = np.max(mag_mean)

# =========================
# MEAN REGION
# =========================
starts = [r[0] for r in regions]
ends = [r[1] for r in regions]

mean_start = np.mean(starts)
mean_end = np.mean(ends)

# =========================
# SUMMARY METRICS
# =========================
peak_forces = np.array(peak_forces)
interaction_times = np.array(interaction_times)

print("\n=========================")
print("SUMMARY METRICS")
print("=========================")
print(f"Peak force (trials): {np.mean(peak_forces):.2f} ± {np.std(peak_forces):.2f} N")
print(f"Interaction time: {np.mean(interaction_times):.3f} ± {np.std(interaction_times):.3f} s")
print(f"Mean curve peak force: {mean_peak_force_curve:.2f} N")

# =========================
# PLOT
# =========================
fig, ax = plt.subplots()

# faint runs
for fx, fy, fz in zip(fx_interp, fy_interp, fz_interp):
    ax.plot(t_common, fx, color='tab:blue', alpha=0.1)
    ax.plot(t_common, fy, color='tab:orange', alpha=0.1)
    ax.plot(t_common, fz, color='tab:green', alpha=0.1)

# mean
ax.plot(t_common, fx_mean, color='tab:blue', linewidth=2, label="Fx mean")
ax.plot(t_common, fy_mean, color='tab:orange', linewidth=2, label="Fy mean")
ax.plot(t_common, fz_mean, color='tab:green', linewidth=2, label="Fz mean")

# interaction region
ax.axvspan(mean_start, mean_end, color='red', alpha=0.25, label='Interaction region')

# peak marker
ax.axvline(0, linestyle='--', color='black', label='Peak')

ax.set_xlabel("Time (aligned to peak) (s)")
ax.set_ylabel("Force (N)")
ax.legend()
ax.grid(True)

plt.tight_layout()
plt.show()