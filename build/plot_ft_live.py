import matplotlib.pyplot as plt
import sys

plt.ion()
fig, (ax1, ax2) = plt.subplots(2, 1)
fx, fy, fz, tx, ty, tz = [], [], [], [], [], []

while True:
    line = sys.stdin.readline()
    if not line:
        break
    try:
        vals = list(map(float, line.strip().split()))
        if len(vals) != 6:
            continue
        fx.append(vals[0]); fy.append(vals[1]); fz.append(vals[2])
        tx.append(vals[3]); ty.append(vals[4]); tz.append(vals[5])

        # keep only recent ~500 points
        if len(fx) > 50:
            fx, fy, fz, tx, ty, tz = fx[-500:], fy[-500:], fz[-500:], tx[-500:], ty[-500:], tz[-500:]

        ax1.cla()
        ax1.plot(fx, 'r-', label='Fx')
        ax1.plot(fy, 'g-', label='Fy')
        ax1.plot(fz, 'b-', label='Fz')
        ax1.set_ylabel('Force (N)')
        ax1.legend(loc='upper right')

        ax2.cla()
        ax2.plot(tx, 'r--', label='Tx')
        ax2.plot(ty, 'g--', label='Ty')
        ax2.plot(tz, 'b--', label='Tz')
        ax2.set_ylabel('Torque (N·m)')
        ax2.legend(loc='upper right')

        plt.pause(0.01)
    except Exception:
        continue
