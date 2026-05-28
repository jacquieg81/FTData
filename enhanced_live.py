#!/usr/bin/env python3
"""Long-running live runner for the enhanced controller.

This script keeps the controller alive so it can continue receiving
`gripper/joint_states` and `/ft_data` updates over rosbridge.

Usage:
    python enhanced_live.py --urdf delto_gripper_3f.urdf
"""

from __future__ import annotations

import argparse
import time
from collections import deque
from typing import Optional

import numpy as np

try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None

from enhanced import ExtrinsicDexterityController


def _fmt_vec(vec: Optional[np.ndarray], precision: int = 4) -> str:
    if vec is None:
        return "None"
    arr = np.asarray(vec).reshape(-1)
    return np.array2string(arr, precision=precision, separator=", ")


def _history_to_matrix(history: deque[np.ndarray]) -> Optional[np.ndarray]:
    if not history:
        return None
    return np.vstack(history)


def _update_axis(ax, rel_t: np.ndarray, mat: Optional[np.ndarray], title: str, label_prefix: str) -> None:
    ax.clear()
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

    if mat is None or rel_t.size == 0:
        ax.text(0.5, 0.5, "waiting for data", ha="center", va="center", transform=ax.transAxes)
        return

    for idx in range(mat.shape[1]):
        ax.plot(rel_t, mat[:, idx], label=f"{label_prefix}{idx}]")

    if mat.shape[1] <= 8:
        ax.legend(loc="upper left", fontsize=8)


def _normalize_vector(vec: Optional[np.ndarray], target_size: int) -> np.ndarray:
    if vec is None:
        return np.full(target_size, np.nan)

    arr = np.asarray(vec).reshape(-1)
    if arr.size == target_size:
        return arr
    if arr.size > target_size:
        return arr[:target_size]

    out = np.full(target_size, np.nan)
    out[: arr.size] = arr
    return out


def _update_live_plot(
    fig,
    ax,
    times: deque[float],
    raw_hist: deque[np.ndarray],
    predicted_hist: deque[np.ndarray],
    compensated_hist: deque[np.ndarray],
    bias_hist: deque[np.ndarray],
) -> None:
    if not times:
        return

    t_arr = np.asarray(times)
    rel_t = t_arr - t_arr[0]

    ax.clear()
    ax.set_title("External (biased-out) Force")
    ax.grid(True, alpha=0.3)

    comp_mat = _history_to_matrix(compensated_hist)
    bias_mat = _history_to_matrix(bias_hist)

    ext_mat = None
    if comp_mat is not None and bias_mat is not None:
        # align lengths if needed and compute compensated - bias (force axes only)
        nrows = min(comp_mat.shape[0], bias_mat.shape[0])
        try:
            ext_mat = comp_mat[-nrows:, :3] - bias_mat[-nrows:, :3]
        except Exception:
            # fallback: elementwise subtract where possible
            try:
                ext_mat = comp_mat[:, :3] - bias_mat[:, :3]
            except Exception:
                ext_mat = None

    if ext_mat is None:
        ax.text(0.5, 0.5, "waiting for external force data", ha="center", va="center", transform=ax.transAxes)
        fig.canvas.draw_idle()
        plt.pause(0.001)
        return

    labels = ["Fx", "Fy", "Fz"]
    colors = ["tab:blue", "tab:orange", "tab:green"]
    for i in range(min(3, ext_mat.shape[1])):
        ax.plot(rel_t[-ext_mat.shape[0]:], ext_mat[:, i], label=labels[i], color=colors[i])

    ax.set_ylabel("force (N)")
    ax.set_xlabel("time (s)")
    ax.legend(loc="upper left", fontsize=9)

    fig.tight_layout()
    fig.canvas.draw_idle()
    plt.pause(0.001)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the enhanced controller in a long-lived loop.")
    parser.add_argument("--urdf", default="delto_gripper_3f.urdf", help="Path to the URDF file")
    parser.add_argument("--sensor-frame", default="delto_base_link", help="Sensor frame used for theta / wrench estimation")
    parser.add_argument("--interval", type=float, default=1.0, help="Status print interval in seconds")
    parser.add_argument("--alpha", type=float, default=0.01, help="EMA alpha used by the controller")
    parser.add_argument("--delta-thresh", type=float, default=0.03, help="Delta threshold used by the controller")
    parser.add_argument("--debug-prediction", action="store_true", help="Print detailed prediction-path debug output")
    parser.add_argument("--joint-units", default="radians", help="Joint unit mode: radians, degrees, tenths_deg, counts")
    parser.add_argument("--history-seconds", type=float, default=60.0, help="Rolling window for live plots in seconds")
    parser.add_argument("--plot", dest="plot", action="store_true", help="Enable live plotting (default)")
    parser.add_argument("--no-plot", dest="plot", action="store_false", help="Disable live plotting")
    parser.set_defaults(plot=True)
    args = parser.parse_args()

    controller = ExtrinsicDexterityController(
        args.urdf,
        alpha=args.alpha,
        delta_thresh=args.delta_thresh,
        debug_prediction=args.debug_prediction,
        joint_units=args.joint_units,
    )
    controller.start()

    print("Live controller started.")
    print("Waiting for gripper/joint_states and /ft_data... Press Ctrl-C to stop.")

    plotting_enabled = bool(args.plot and plt is not None)
    if args.plot and plt is None:
        print("Live plotting disabled: matplotlib is not available in this environment.")

    history_len = max(10, int(args.history_seconds / max(args.interval, 1e-3)))
    times: deque[float] = deque(maxlen=history_len)
    raw_hist: deque[np.ndarray] = deque(maxlen=history_len)
    predicted_hist: deque[np.ndarray] = deque(maxlen=history_len)
    compensated_hist: deque[np.ndarray] = deque(maxlen=history_len)
    bias_hist: deque[np.ndarray] = deque(maxlen=history_len)
    last_bias_vec = None

    fig = None
    ax = None
    if plotting_enabled:
        try:
            plt.ion()
            fig, ax = plt.subplots(1, 1, figsize=(11, 6))
            fig.suptitle("Enhanced Controller Wrench State")
            plt.show(block=False)
        except Exception as ex:
            print(f"Live plotting disabled: failed to initialize plotting window ({ex}).")
            plotting_enabled = False

    last_theta = None
    last_pred = None

    try:
        while True:
            time.sleep(args.interval)

            q = getattr(controller, "current_q", None)
            dq = getattr(controller, "current_dq", None)
            theta = getattr(controller, "theta", None)
            contact = getattr(controller, "contact_forces", None)
            have_joint_data = bool(getattr(controller, "has_joint_state", False))

            if have_joint_data and controller.model is not None and q is not None and getattr(q, "size", 0) > 0:
                try:
                    theta = controller.compute_theta_from_model(q, sensor_frame=args.sensor_frame)
                except Exception:
                    pass

                try:
                    last_pred = controller.compute_predicted_wrench(q, dq, link_name=args.sensor_frame)
                except Exception:
                    last_pred = np.zeros(6)

            if have_joint_data and theta is not None and q is not None and getattr(q, "size", 0) > 0:
                now = time.time()
                times.append(now)
                raw_hist.append(_normalize_vector(getattr(controller, "raw_wrench", None), 6)[:3])
                predicted_hist.append(_normalize_vector(last_pred, 6)[:3])
                compensated_hist.append(_normalize_vector(getattr(controller, "gripper_compensated_wrench", None), 6)[:3])
                current_bias = np.array(
                    [
                        controller.bias.get("fx", 0.0),
                        controller.bias.get("fy", 0.0),
                        controller.bias.get("fz", 0.0),
                    ],
                    dtype=float,
                )
                bias_hist.append(current_bias)

                bias_delta_norm = None
                if last_bias_vec is not None:
                    bias_delta_norm = float(np.linalg.norm(current_bias - last_bias_vec))
                last_bias_vec = current_bias

                # check for external contact using controller helper
                contact_flag = False
                try:
                    contact_flag = bool(controller.detect_contact())
                except Exception:
                    # fallback: use contact_forces magnitude
                    try:
                        cf = getattr(controller, 'contact_forces', None)
                        contact_flag = False if cf is None else (float(np.linalg.norm(np.asarray(cf)[:3])) > getattr(controller, 'contact_threshold', 0.0))
                    except Exception:
                        contact_flag = False

                if plotting_enabled and fig is not None and ax is not None:
                    try:
                        if not plt.fignum_exists(fig.number):
                            plotting_enabled = False
                            print("Live plotting disabled: plot window was closed.")
                        else:
                            _update_live_plot(fig, ax, times, raw_hist, predicted_hist, compensated_hist, bias_hist)
                            # visually indicate contact in the figure title
                            try:
                                if contact_flag:
                                    fig.suptitle("Enhanced Controller Wrench State — CONTACT DETECTED", color='red')
                                else:
                                    fig.suptitle("Enhanced Controller Wrench State")
                            except Exception:
                                pass
                    except Exception as ex:
                        plotting_enabled = False
                        print(f"Live plotting disabled: update failed ({ex}).")

                print("--- live update ---")
                print("q:", _fmt_vec(q))
                print("dq:", _fmt_vec(dq))
                print("theta:", _fmt_vec(theta))
                print("raw_force:", _fmt_vec(getattr(controller, "raw_wrench", None)[:3] if getattr(controller, "raw_wrench", None) is not None else None))
                print("predicted_gripper_force:", _fmt_vec(last_pred[:3] if last_pred is not None else None))
                print("gripper_compensated_force:", _fmt_vec(getattr(controller, "gripper_compensated_wrench", None)[:3] if getattr(controller, "gripper_compensated_wrench", None) is not None else None))
                print("bias:", _fmt_vec(current_bias))
                if bias_delta_norm is not None:
                    print("bias_delta_norm:", f"{bias_delta_norm:.6f}")
                print("bias_initialized:", bool(getattr(controller, "bias_initialized", False)))
                if contact_flag:
                    print("*** EXTERNAL CONTACT DETECTED ***")
            else:
                print("Waiting for the first parsed joint-state message...")

    except KeyboardInterrupt:
        print("Stopping live controller...")
    finally:
        try:
            controller.stop()
        except Exception:
            pass
        if plotting_enabled and fig is not None:
            try:
                plt.ioff()
                plt.close(fig)
            except Exception:
                pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
