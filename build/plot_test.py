import matplotlib.pyplot as plt
import sys

fx, fy, fz = [], [], []
tx, ty, tz = [], [], []

HIST = 200

plt.ion()
fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)

while True:
    line = sys.stdin.readline()
    if not line:
        break

    try:
        vals = list(map(float, line.strip().split()))
       

        # Expect: Fx Fy Fz Tx Ty Tz
        if len(vals) != 6:
            print("Bad line:", line)
            continue

        fx.append(vals[0])
        fy.append(vals[1])
        fz.append(vals[2])
        tx.append(vals[3])
        ty.append(vals[4])
        tz.append(vals[5])

        # trim history
        fx = fx[-HIST:]
        fy = fy[-HIST:]
        fz = fz[-HIST:]
        tx = tx[-HIST:]
        ty = ty[-HIST:]
        tz = tz[-HIST:]

        # plot
        ax1.cla()
        ax1.plot(fx, label="Fx")
        ax1.plot(fy, label="Fy")
        ax1.plot(fz, label="Fz")
        ax1.set_ylabel("Force (N)")
        ax1.legend()
        ax1.grid(True)

        ax2.cla()
        ax2.plot(tx, label="Tx")
        ax2.plot(ty, label="Ty")
        ax2.plot(tz, label="Tz")
        ax2.set_ylabel("Torque (Nm)")
        ax2.legend()
        ax2.grid(True)

        plt.pause(0.001)

    except Exception as e:
        print("Parse error:", e, line)
