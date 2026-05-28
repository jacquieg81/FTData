import numpy as np
import pinocchio as pin
import roslibpy
import time
import sys
from threading import Lock

try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None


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

        self.initial_wrench_bias = None
        self.initial_predicted_wrench = None
        self.current_bias = np.zeros(6, dtype=float)

        self.last_measured_wrench = np.zeros(6)
        self.last_corrected_wrench = np.zeros(6)
        self.last_predicted_wrench = np.zeros(6)
        self.last_motion_delta = np.zeros(6)
        self.has_joint_state = False
        self.bias_pose_locked = False

        self._state_lock = Lock()
        self._plot_dirty = False
        self._plot_ready = False
        self._fig = None
        self._axes = None
        self._bars = None

    def _setup_plot(self):
        if plt is None:
            raise RuntimeError('matplotlib is required for plotting')

        plt.ion()
        self._fig, ax = plt.subplots(1, 1, figsize=(11, 6))
        self._fig.suptitle('Final Bias-Corrected Wrench')

        labels = ['Fx', 'Fy', 'Fz', 'Tx', 'Ty', 'Tz']
        colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple', 'tab:brown']
        bars = ax.bar(labels, np.zeros(6, dtype=float), color=colors)
        ax.axhline(0.0, color='black', linewidth=0.8)
        ax.set_ylabel('N / Nm')
        ax.grid(True, axis='y', alpha=0.25)

        self._axes = ax
        self._bars = bars
        self._plot_ready = True

    def _update_plot(self):
        if not self._plot_ready or self._fig is None or self._bars is None:
            return

        with self._state_lock:
            if not self._plot_dirty:
                return
            wrench = np.asarray(self.last_corrected_wrench, dtype=float).reshape(6,)
            self._plot_dirty = False

        ax = self._axes
        for bar, value in zip(self._bars, wrench):
            bar.set_height(float(value))

        limit = max(1.0, float(np.max(np.abs(wrench))) * 1.2)
        ax.set_ylim(-limit, limit)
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
                    if self._plot_ready:
                        self._update_plot()
                        plt.pause(0.01)
                    time.sleep(0.01)
            except KeyboardInterrupt:
                print('\nDisconnecting...')
                self.client.terminate()
        else:
            print('Failed to connect to rosbridge. Is it running?')

    def joint_state_callback(self, message):
        names = message['name']
        positions = message['position']

        for name, pos in zip(names, positions):
            if name in self.model.names:
                joint_id = self.model.getJointId(name)
                idx_q = self.model.joints[joint_id].idx_q
                self.q[idx_q] = pos

        self.has_joint_state = True

        if self.initial_wrench_bias is not None and not self.bias_pose_locked:
            try:
                _, _, predicted = self._compute_pinocchio_gravity_wrench()
                self.initial_predicted_wrench = np.asarray(predicted, dtype=float).reshape(6,)
                self.bias_pose_locked = True
            except Exception:
                pass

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

        if self.initial_wrench_bias is None:
            self.initial_wrench_bias = measured.copy()

        corrected = measured - self.initial_wrench_bias

        if not self.has_joint_state:
            self.current_bias = self.initial_wrench_bias.copy()
            self.last_corrected_wrench = corrected
            return

        try:
            base_joint_id, total_inertia, predicted = self._compute_pinocchio_gravity_wrench()
        except Exception as exc:
            self.current_bias = self.initial_wrench_bias.copy()
            self.last_corrected_wrench = corrected
            return

        self.last_predicted_wrench = np.asarray(predicted, dtype=float).reshape(6,)
        if self.initial_predicted_wrench is None:
            self.initial_predicted_wrench = self.last_predicted_wrench.copy()
            self.bias_pose_locked = True

        motion_delta = self.last_predicted_wrench - self.initial_predicted_wrench
        self.last_motion_delta = motion_delta
        self.current_bias = self.initial_wrench_bias + motion_delta
        corrected = measured - self.current_bias

        with self._state_lock:
            self.last_corrected_wrench = corrected
            self._plot_dirty = True


if __name__ == '__main__':
    urdf_file = 'delto_gripper_3f.urdf'
    analyzer = PinocchioRosAnalyzer(urdf_file)
    analyzer.start()