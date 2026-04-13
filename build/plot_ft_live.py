import matplotlib.pyplot as plt
import sys
import threading
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray

# -------------------------
# What this script expects
# -------------------------
# - FTData stream on stdin: 6 floats per line: Fx Fy Fz Tx Ty Tz
# - Gripper currents on ROS topic: /gripper/motor_currents (12 floats)
#
# It will plot:
#   Forces (Fx,Fy,Fz)  +  "motor torque proxy" (tau_sum) on top plot
#   Torques (Tx,Ty,Tz) +  M4 motor torques (tau1,tau2,tau3) on bottom plot
#
# Run example:
#   stdbuf -oL ./FTData | python3 plot_ft_vs_motor.py
#
# (Make sure your ROS2 environment is sourced in the same terminal.)

KT_NM_PER_A = 0.98  # should match gripper driver
IDX_F1M4 = 3
IDX_F2M4 = 7
IDX_F3M4 = 11

HIST = 200
PLOT_DT = 0.05  # 20 Hz plot refresh


class CurrentsSubscriber(Node):
    def __init__(self):
        super().__init__('ft_vs_motor_plotter')
        self.last_currents = None
        self.sub = self.create_subscription(
            Float32MultiArray,
            'gripper/motor_currents',
            self._cb,
            10
        )

    def _cb(self, msg: Float32MultiArray):
        data = list(msg.data)
        if len(data) >= 12:
            self.last_currents = data[:12]


def stdin_reader(ft_buf, stop_flag):
    """Read FTData lines from stdin and append parsed values to ft_buf."""
    while not stop_flag["stop"]:
        line = sys.stdin.readline()
        if not line:
            stop_flag["stop"] = True
            return
        try:
            vals = list(map(float, line.strip().split()))
            if len(vals) != 6:
                continue
            ft_buf["fx"].append(vals[0])
            ft_buf["fy"].append(vals[1])
            ft_buf["fz"].append(vals[2])
            ft_buf["tx"].append(vals[3])
            ft_buf["ty"].append(vals[4])
            ft_buf["tz"].append(vals[5])

            # trim
            if len(ft_buf["fx"]) > HIST:
                for k in ("fx", "fy", "fz", "tx", "ty", "tz"):
                    ft_buf[k] = ft_buf[k][-HIST:]
        except Exception:
            continue


def main():
    # Start ROS2 (in this same process)
    rclpy.init()
    node = CurrentsSubscriber()

    # Buffers for FT (stdin) and motor torques (computed from ROS currents)
    ft = {"fx": [], "fy": [], "fz": [], "tx": [], "ty": [], "tz": []}
    motor = {"tau1": [], "tau2": [], "tau3": [], "tausum": []}

    stop_flag = {"stop": False}

    # Start stdin reader thread so ROS spinning + plotting can continue
    t = threading.Thread(target=stdin_reader, args=(ft, stop_flag), daemon=True)
    t.start()

    # Matplotlib setup
    plt.ion()
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
    fig.suptitle("FT (stdin) vs Motor Torque Proxy (ROS /gripper/motor_currents)")

    last_plot = time.monotonic()

    try:
        while rclpy.ok() and not stop_flag["stop"]:
            # let ROS process incoming currents
            rclpy.spin_once(node, timeout_sec=0.0)

            # compute motor torques from latest currents
            cur = node.last_currents
            if cur is not None:
                i1 = float(cur[IDX_F1M4])
                i2 = float(cur[IDX_F2M4])
                i3 = float(cur[IDX_F3M4])
                tau1 = KT_NM_PER_A * i1
                tau2 = KT_NM_PER_A * i2
                tau3 = KT_NM_PER_A * i3
                tausum = abs(tau1) + abs(tau2) + abs(tau3)

                motor["tau1"].append(tau1)
                motor["tau2"].append(tau2)
                motor["tau3"].append(tau3)
                motor["tausum"].append(tausum)

                # trim motor buffers to match HIST
                if len(motor["tau1"]) > HIST:
                    for k in ("tau1", "tau2", "tau3", "tausum"):
                        motor[k] = motor[k][-HIST:]

            # plot at throttled rate
            now = time.monotonic()
            if (now - last_plot) >= PLOT_DT:
                last_plot = now

                # Only plot if we have some FT data
                if len(ft["fx"]) > 1:
                    ax1.cla()
                    ax1.plot(ft["fx"], 'r-', label='Fx (N)')
                    ax1.plot(ft["fy"], 'g-', label='Fy (N)')
                    ax1.plot(ft["fz"], 'b-', label='Fz (N)')

                    # Overlay tau_sum on same plot with a 2nd y-axis
                    ax1b = ax1.twinx()
                    if len(motor["tausum"]) > 1:
                        ax1b.plot(motor["tausum"], 'k-', alpha=0.7, label='|tau1|+|tau2|+|tau3| (Nm)')
                        ax1b.set_ylabel('Motor torque proxy (Nm)')
                    ax1.set_ylabel('Force (N)')
                    ax1.grid(True, alpha=0.3)

                    # Legends for both axes
                    lines1, labels1 = ax1.get_legend_handles_labels()
                    lines2, labels2 = ax1b.get_legend_handles_labels()
                    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')

                    ax2.cla()
                    ax2.plot(ft["tx"], 'r--', label='Tx (N·m)')
                    ax2.plot(ft["ty"], 'g--', label='Ty (N·m)')
                    ax2.plot(ft["tz"], 'b--', label='Tz (N·m)')

                    # Overlay motor M4 torques
                    if len(motor["tau1"]) > 1:
                        ax2.plot(motor["tau1"], 'm-', alpha=0.6, label='tau F1M4 (Nm)')
                        ax2.plot(motor["tau2"], 'c-', alpha=0.6, label='tau F2M4 (Nm)')
                        ax2.plot(motor["tau3"], 'y-', alpha=0.6, label='tau F3M4 (Nm)')

                    ax2.set_ylabel('Torque (N·m)')
                    ax2.grid(True, alpha=0.3)
                    ax2.legend(loc='upper right')

                    plt.pause(0.001)

            time.sleep(0.005)

    finally:
        stop_flag["stop"] = True
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()