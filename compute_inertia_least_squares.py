import numpy as np
import pinocchio as pin
import roslibpy
import time
from collections import deque
from threading import Lock

try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None


class WrenchLeastSquaresCalibrator:
    def __init__(self, min_samples=20, max_samples=200, ridge=1e-8):
        self.min_samples = int(max(5, min_samples))
        self.max_samples = int(max(20, max_samples))
        self.ridge = float(ridge)
        self.predicted_deltas = deque(maxlen=self.max_samples)
        self.measured_deltas = deque(maxlen=self.max_samples)
        self.matrix = np.eye(6, dtype=float)
        self.offset = np.zeros(6, dtype=float)
        self.initialized = False

    def add_sample(self, predicted_delta, measured_delta):
        predicted_delta = np.asarray(predicted_delta, dtype=float).reshape(6,)
        measured_delta = np.asarray(measured_delta, dtype=float).reshape(6,)
        self.predicted_deltas.append(predicted_delta.copy())
        self.measured_deltas.append(measured_delta.copy())
        if len(self.predicted_deltas) >= self.min_samples:
            self._refit()

    def _refit(self):
        x = np.vstack(self.predicted_deltas)
        y = np.vstack(self.measured_deltas)
        x_aug = np.hstack([x, np.ones((x.shape[0], 1), dtype=float)])

        if self.ridge > 0.0:
            reg = np.sqrt(self.ridge) * np.eye(x_aug.shape[1], dtype=float)
            x_aug = np.vstack([x_aug, reg])
            y = np.vstack([y, np.zeros((reg.shape[0], y.shape[1]), dtype=float)])

        beta, *_ = np.linalg.lstsq(x_aug, y, rcond=None)
        self.matrix = beta[:6, :].T
        self.offset = beta[6, :]
        self.initialized = True

    def estimate_delta(self, predicted_delta):
        predicted_delta = np.asarray(predicted_delta, dtype=float).reshape(6,)
        if not self.initialized:
            return predicted_delta.copy()
        return self.matrix.dot(predicted_delta) + self.offset

    def sample_count(self):
        return len(self.predicted_deltas)


class PinocchioRosAnalyzer:
    def __init__(self, urdf_path):
        self.root_joint = pin.JointModelFreeFlyer()
        self.model = pin.buildModelFromUrdf(urdf_path, self.root_joint)
        self.data = self.model.createData()

        self.q = pin.neutral(self.model)

        target_position = np.array([0.5, 0.2, 0.3])
        target_rotation = pin.utils.rotate('y', np.pi / 2) @ pin.utils.rotate('x', np.pi / 2)
        target_quat = pin.Quaternion(target_rotation)

        self.q[0:3] = target_position
        self.q[3:7] = np.array([target_quat.x, target_quat.y, target_quat.z, target_quat.w])

        self.client = roslibpy.Ros(host='localhost', port=9090)
        self.listener = roslibpy.Topic(self.client, '/gripper/joint_states', 'sensor_msgs/JointState')
        self.ft_listener = roslibpy.Topic(self.client, '/ft_data', 'geometry_msgs/WrenchStamped')

        self.initial_measured_wrench = None
        self.initial_predicted_wrench = None
        self.last_measured_wrench = np.zeros(6, dtype=float)
        self.last_predicted_wrench = np.zeros(6, dtype=float)
        self.last_predicted_delta = np.zeros(6, dtype=float)
        self.last_measured_delta = np.zeros(6, dtype=float)
        self.last_estimated_wrench = np.zeros(6, dtype=float)
        self.last_residual_wrench = np.zeros(6, dtype=float)
        self.has_joint_state = False
        self._ft_message_count = 0
        self._last_ft_message_time = None

        self.calibrator = WrenchLeastSquaresCalibrator(min_samples=20, max_samples=250, ridge=1e-7)

        self._state_lock = Lock()
        self._pending_samples = deque()
        self._history_times = deque(maxlen=2000)
        self._history_residuals = deque(maxlen=2000)
        self._plot_ready = False
        self._fig = None
        self._axes = None
        self._lines = None
        self._status_text = None

    def _setup_plot(self):
        if plt is None:
            raise RuntimeError('matplotlib is required for plotting')

        plt.ion()
        self._fig, (force_ax, torque_ax) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
        self._fig.suptitle('Least-Squares Residual Wrench')

        force_ax.set_ylabel('Force residual (N)')
        torque_ax.set_ylabel('Torque residual (Nm)')
        torque_ax.set_xlabel('Time (s)')

        labels = ['Fx', 'Fy', 'Fz', 'Tx', 'Ty', 'Tz']
        colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple', 'tab:brown']
        lines = []
        for i in range(3):
            line, = force_ax.plot([], [], color=colors[i], label=labels[i])
            lines.append(line)
        for i in range(3):
            line, = torque_ax.plot([], [], color=colors[i + 3], label=labels[i + 3])
            lines.append(line)

        status_text = force_ax.text(
            0.02,
            0.98,
            '',
            transform=force_ax.transAxes,
            va='top',
            ha='left',
            fontsize=10,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.85),
        )

        force_ax.axhline(0.0, color='black', linewidth=0.8)
        torque_ax.axhline(0.0, color='black', linewidth=0.8)
        force_ax.grid(True, alpha=0.25)
        torque_ax.grid(True, alpha=0.25)
        force_ax.legend(loc='upper left')
        torque_ax.legend(loc='upper left')

        self._axes = (force_ax, torque_ax)
        self._lines = lines
        self._status_text = status_text
        self._plot_ready = True

    def _update_plot(self):
        if not self._plot_ready or self._fig is None or self._lines is None:
            return

        with self._state_lock:
            times = list(self._history_times)
            residuals = list(self._history_residuals)
            estimated = np.asarray(self.last_estimated_wrench, dtype=float).reshape(6,)
            sample_count = self.calibrator.sample_count()
            initialized = self.calibrator.initialized
            ft_count = self._ft_message_count
            last_ft_time = self._last_ft_message_time

        n = min(len(times), len(residuals))
        if n < 2:
            return

        times = np.asarray(times[:n], dtype=float)
        residuals = np.vstack(residuals[:n])
        window_start = times[-1] - 5.0
        window_mask = times >= window_start
        times = times[window_mask]
        residuals = residuals[window_mask]

        if times.size < 2:
            return

        rel_t = times - times[-1]
        latest_residual = residuals[-1]

        force_ax, torque_ax = self._axes
        for i, line in enumerate(self._lines[:3]):
            line.set_data(rel_t, residuals[:, i])
        for i, line in enumerate(self._lines[3:6]):
            line.set_data(rel_t, residuals[:, i + 3])

        force_limit = max(1.0, float(np.max(np.abs(residuals[:, 0:3]))) * 1.2)
        torque_limit = max(1.0, float(np.max(np.abs(residuals[:, 3:6]))) * 1.2)
        force_ax.set_xlim(-5.0, 0.0)
        force_ax.set_ylim(-force_limit, force_limit)
        torque_ax.set_xlim(-5.0, 0.0)
        torque_ax.set_ylim(-torque_limit, torque_limit)

        if last_ft_time is None:
            ft_status = 'FT RX: waiting'
            ft_age = float('inf')
        else:
            ft_age = time.time() - float(last_ft_time)
            ft_status = 'FT RX: OK' if ft_age < 0.5 else 'FT RX: stale'

        self._status_text.set_text(
            f'samples={sample_count} | fitted={initialized}\n'
            f'{ft_status} | count={ft_count} | age={ft_age:.3f}s\n'
            f'||residual||={float(np.linalg.norm(latest_residual)):.4f} | '
            f'||estimate||={float(np.linalg.norm(estimated)):.4f}'
        )
        self._status_text.set_color('tab:green' if last_ft_time is not None and ft_age < 0.5 else 'tab:red')
        self._fig.canvas.draw_idle()
        self._fig.canvas.flush_events()

    def start(self):
        self._setup_plot()
        print('Connecting to ROS Bridge...')
        self.client.run()
        if self.client.is_connected:
            print('Connected successfully! Listening for joint states...')
            self.listener.subscribe(self.joint_state_callback)
            self.ft_listener.subscribe(self.ft_callback)
            try:
                while self.client.is_connected:
                    self._drain_pending_samples()
                    if self._plot_ready:
                        self._update_plot()
                        plt.pause(0.001)
                    time.sleep(0.005)
            except KeyboardInterrupt:
                print('\nDisconnecting...')
                self.client.terminate()
        else:
            print('Failed to connect to rosbridge. Is it running?')

    def _drain_pending_samples(self):
        drained = []
        with self._state_lock:
            while self._pending_samples:
                drained.append(self._pending_samples.popleft())

        if not drained:
            return

        with self._state_lock:
            for sample_time, residual, estimated in drained:
                self._history_times.append(sample_time)
                self._history_residuals.append(residual)
                self.last_estimated_wrench = estimated

    def joint_state_callback(self, message):
        names = message['name']
        positions = message['position']

        for name, pos in zip(names, positions):
            if name in self.model.names:
                joint_id = self.model.getJointId(name)
                idx_q = self.model.joints[joint_id].idx_q
                self.q[idx_q] = pos

        self.has_joint_state = True

    def _compute_pinocchio_gravity_wrench(self):
        pin.forwardKinematics(self.model, self.data, self.q)
        pin.updateFramePlacements(self.model, self.data)

        pin.crba(self.model, self.data, self.q)
        base_joint_id = 1
        total_inertia = self.data.Ycrb[base_joint_id]

        tau_gravity = pin.computeGeneralizedGravity(self.model, self.data, self.q)
        base_wrench = tau_gravity[0:6]
        return base_joint_id, total_inertia, base_wrench

    def ft_callback(self, message):
        try:
            force = message['wrench']['force']
            torque = message['wrench']['torque']
        except Exception:
            force = message.get('wrench', {}).get('force', {'x': 0.0, 'y': 0.0, 'z': 0.0})
            torque = message.get('wrench', {}).get('torque', {'x': 0.0, 'y': 0.0, 'z': 0.0})

        measured = np.array([
            float(force['x']), float(force['y']), float(force['z']),
            float(torque['x']), float(torque['y']), float(torque['z']),
        ], dtype=float)
        self.last_measured_wrench = measured

        if not self.has_joint_state:
            return

        try:
            _, _, predicted = self._compute_pinocchio_gravity_wrench()
        except Exception:
            return

        predicted = np.asarray(predicted, dtype=float).reshape(6,)

        with self._state_lock:
            self._ft_message_count += 1
            self._last_ft_message_time = time.time()
            if self.initial_measured_wrench is None:
                self.initial_measured_wrench = measured.copy()
            if self.initial_predicted_wrench is None:
                self.initial_predicted_wrench = predicted.copy()

            measured_delta = measured - self.initial_measured_wrench
            predicted_delta = predicted - self.initial_predicted_wrench

            self.last_measured_delta = measured_delta
            self.last_predicted_delta = predicted_delta

            self.calibrator.add_sample(predicted_delta, measured_delta)
            estimated_delta = self.calibrator.estimate_delta(predicted_delta)
            estimated = self.initial_measured_wrench + estimated_delta
            residual = measured - estimated

            sample_time = time.time()
            self._pending_samples.append((sample_time, residual.copy(), estimated.copy()))
            self.last_residual_wrench = residual


if __name__ == '__main__':
    urdf_file = 'delto_gripper_3f.urdf'
    analyzer = PinocchioRosAnalyzer(urdf_file)
    analyzer.start()