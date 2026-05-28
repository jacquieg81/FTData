import roslibpy
import time
import sys
import numpy as np
from collections import deque
import time
try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None

class FTSubscriber:
    def __init__(self, alpha=0.01, delta_thresh=0.03):
        self.client = roslibpy.Ros(host='localhost', port=9090)
        self.topic = roslibpy.Topic(self.client, '/ft_data', 'geometry_msgs/WrenchStamped')
        # bias is estimated with a compact Kalman filter (3D: fx,fy,fz)
        self.bias = {'fx': 0.0, 'fy': 0.0, 'fz': 0.0}
        self.last_raw = {'fx': 0.0, 'fy': 0.0, 'fz': 0.0}
        self.delta_thresh = delta_thresh
        self.status = ""
        # Kalman filter state for 3-element bias
        self._kf_initialized = False
        self._kf_seed_samples = []
        # number of quiet samples used to seed the KF; reduce to shorten startup pause
        self._kf_seed_count = 8
        # simple KF matrices (state x=b, A=I)
        self._x = np.zeros(3)
        self._P = np.eye(3) * 1e-2
        self._Q = np.eye(3) * 1e-6  # process noise (bias drift)
        self._R = np.eye(3) * 1e-3  # measurement noise
        # live-plotting history (forces only)
        self._plot_history = deque(maxlen=600)
        self._plot_bias = deque(maxlen=600)
        self._plot_time = deque(maxlen=600)
        self._plot_enabled = plt is not None
        self._fig = None
        self._ax = None
        # EMA smoothing for plotting to avoid jagged updates
        self._plot_ema = None
        self._plot_ema_alpha = 0.18
    def start(self):
        self.client.run()
        self.topic.subscribe(self.callback)
        print("Connected. Online biasing enabled (Kalman KF).")
        if self._plot_enabled:
            try:
                plt.ion()
                self._fig, self._ax = plt.subplots(1, 1, figsize=(10, 5))
                self._fig.suptitle("External (bias-corrected) Force (Fx,Fy,Fz)")
                plt.show(block=False)
                try:
                    # draw an initial empty frame to reduce perceived startup pause
                    self._fig.canvas.draw_idle()
                    plt.pause(0.001)
                except Exception:
                    pass
            except Exception:
                self._plot_enabled = False

    def callback(self, message):
        f = message['wrench']['force']
        raw_fx, raw_fy, raw_fz = f['x'], f['y'], f['z']

        # Calculate delta from last
        delta_fx = abs(raw_fx - self.last_raw['fx'])
        delta_fy = abs(raw_fy - self.last_raw['fy'])
        delta_fz = abs(raw_fz - self.last_raw['fz'])
        # If we're still (deltas below threshold), use the reading to update the bias KF.
        still = (delta_fx < self.delta_thresh) and (delta_fy < self.delta_thresh) and (delta_fz < self.delta_thresh)

        if not self._kf_initialized:
            # Collect initial quiet-window samples to seed the Kalman state
            self._kf_seed_samples.append(np.array([raw_fx, raw_fy, raw_fz], dtype=float))
            if len(self._kf_seed_samples) >= self._kf_seed_count:
                mean_seed = np.mean(np.vstack(self._kf_seed_samples), axis=0)
                self._x = mean_seed.copy()
                self._kf_initialized = True
                self._kf_seed_samples.clear()
                self.status = "KF seeded"
            else:
                self.status = f"Seeding KF ({len(self._kf_seed_samples)}/{self._kf_seed_count})"
            clean_fx = raw_fx - self._x[0]
            clean_fy = raw_fy - self._x[1]
            clean_fz = raw_fz - self._x[2]
        else:
            if still:
                # Kalman predict (A = I)
                # x_prior = x; P_prior = P + Q
                x_prior = self._x
                P_prior = self._P + self._Q

                # measurement = raw reading; model y = x + noise
                y = np.array([raw_fx, raw_fy, raw_fz], dtype=float)
                S = P_prior + self._R
                K = P_prior.dot(np.linalg.inv(S))
                self._x = x_prior + K.dot(y - x_prior)
                self._P = (np.eye(3) - K).dot(P_prior)
                self.status = "Bias KF updating"
            else:
                self.status = f"Bias frozen (Δfx: {delta_fx:.3f}, Δfy: {delta_fy:.3f}, Δfz: {delta_fz:.3f})"
            clean_fx = raw_fx - self._x[0]
            clean_fy = raw_fy - self._x[1]
            clean_fz = raw_fz - self._x[2]

        # reflect KF bias back into public structure
        self.bias['fx'], self.bias['fy'], self.bias['fz'] = float(self._x[0]), float(self._x[1]), float(self._x[2])

        # append plotting history (use EMA-smoothed clean values for plot)
        try:
            t = time.time()
            self._plot_time.append(t)
            clean_vec = np.array([clean_fx, clean_fy, clean_fz], dtype=float)
            if self._plot_ema is None:
                self._plot_ema = clean_vec.copy()
            else:
                a = float(self._plot_ema_alpha)
                self._plot_ema = (1.0 - a) * self._plot_ema + a * clean_vec
            self._plot_history.append(self._plot_ema.copy())
            self._plot_bias.append(np.array([self._x[0], self._x[1], self._x[2]], dtype=float))
        except Exception:
            pass

        # Build single-line output, pad with spaces to clear previous long lines
        line = (f"Bias -> X: {self.bias['fx']:7.3f} | "
                f"Y: {self.bias['fy']:7.3f} | Z: {self.bias['fz']:7.3f} | "
                f"{self.status}")
        # Pad with spaces for clearing previous longer output
        sys.stdout.write('\r' + line + ' ' * 10)
        sys.stdout.flush()

        # Save last
        self.last_raw['fx'] = raw_fx
        self.last_raw['fy'] = raw_fy
        self.last_raw['fz'] = raw_fz

# --- Main Run ---
node = FTSubscriber(alpha=0.005, delta_thresh=0.02)
node.start()

try:
    while node.client.is_connected:
        time.sleep(0.1)
        # update live plot if available
        if node._plot_enabled and node._fig is not None:
            try:
                if not plt.fignum_exists(node._fig.number):
                    node._plot_enabled = False
                else:
                    # Only attempt to vstack when we have matching history lengths
                    if len(node._plot_time) > 0 and len(node._plot_history) > 0:
                        try:
                            times = np.asarray(node._plot_time)
                            rel_t = times - times[0]
                            mat = np.vstack(node._plot_history) if len(node._plot_history) > 0 else None
                            bias_mat = np.vstack(node._plot_bias) if len(node._plot_bias) > 0 else None
                        except Exception as e:
                            print('Plot history vstack failed:', e)
                            continue

                        if mat is None:
                            continue

                        ax = node._ax
                        ax.clear()
                        labels = ["Fx", "Fy", "Fz"]
                        colors = ["tab:blue", "tab:orange", "tab:green"]
                        for i in range(3):
                            ax.plot(rel_t, mat[:, i], label=labels[i], color=colors[i])
                        # optionally overlay bias if available
                        if bias_mat is not None:
                            try:
                                for i in range(3):
                                    ax.plot(rel_t, bias_mat[:, i], linestyle='--', color=colors[i], alpha=0.6)
                            except Exception:
                                pass
                        ax.set_xlabel('time (s)')
                        ax.set_ylabel('force (N)')
                        ax.legend(loc='upper left')
                        node._fig.canvas.draw_idle()
                        plt.pause(0.001)
            except Exception as e:
                print('Plot update error:', e)
except KeyboardInterrupt:
    node.client.terminate()