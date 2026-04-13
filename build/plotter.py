import matplotlib.pyplot as plt
import csv

# ===== CHANGE THIS =====
filename = "test1_20260413_165722.csv"

t = []
fx, fy, fz = [], [], []
tx, ty, tz = [], [], []

with open(filename, 'r') as f:
    reader = csv.reader(f)
    header = next(reader)  # skip header

    for row in reader:
        if len(row) != 7:
            continue

        t.append(float(row[0]) / 1000.0)  # convert ms → seconds
        fx.append(float(row[1]))
        fy.append(float(row[2]))
        fz.append(float(row[3]))
        tx.append(float(row[4]))
        ty.append(float(row[5]))
        tz.append(float(row[6]))

# ===== PLOT =====
fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)

# Forces
ax1.plot(t, fx, label="Fx")
ax1.plot(t, fy, label="Fy")
ax1.plot(t, fz, label="Fz")
ax1.set_ylabel("Force (N)")
ax1.legend()
ax1.grid(True)

# Torques
ax2.plot(t, tx, label="Tx")
ax2.plot(t, ty, label="Ty")
ax2.plot(t, tz, label="Tz")
ax2.set_ylabel("Torque (Nm)")
ax2.set_xlabel("Time (s)")
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.show()
