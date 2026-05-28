import numpy as np
import pinocchio as pin
import roslibpy
import time
import sys


class VectorKalman6:
    """Simple 6D Kalman filter for slowly varying wrench residuals."""

    def __init__(self, q_scale=1e-5, r_scale=2e-2):
        self.x = np.zeros(6, dtype=float)
        self.P = np.eye(6, dtype=float) * 1e-1
        self.Q = np.eye(6, dtype=float) * q_scale
        self.R = np.eye(6, dtype=float) * r_scale
        self.initialized = False

    def seed(self, value):
        self.x = np.asarray(value, dtype=float).reshape(6,)
        self.P = np.eye(6, dtype=float) * 1e-1
        self.initialized = True

    def update(self, measurement):
        measurement = np.asarray(measurement, dtype=float).reshape(6,)
        if not self.initialized:
            self.seed(measurement)
            return self.x.copy()

        x_prior = self.x
        P_prior = self.P + self.Q
        S = P_prior + self.R
        K = P_prior.dot(np.linalg.inv(S))
        self.x = x_prior + K.dot(measurement - x_prior)
        self.P = (np.eye(6) - K).dot(P_prior)
        return self.x.copy()

    def reset(self, value=None):
        self.x = np.zeros(6, dtype=float) if value is None else np.asarray(value, dtype=float).reshape(6,)
        self.P = np.eye(6, dtype=float) * 1e-1
        self.initialized = value is not None

class PinocchioRosAnalyzer:
    def __init__(self, urdf_path):
        # 1. Load the Pinocchio model with a Free-Flyer root joint
        self.root_joint = pin.JointModelFreeFlyer()
        self.model = pin.buildModelFromUrdf(urdf_path, self.root_joint)
        self.data = self.model.createData()
        
        # 2. Initialize the q configuration vector
        self.q = pin.neutral(self.model)
        
        # Set a static base position and multi-axis rotation in space
        target_position = np.array([0.5, 0.2, 0.3])
        target_rotation = pin.utils.rotate('y', np.pi / 2) @ pin.utils.rotate('x', np.pi / 2)
        target_quat = pin.Quaternion(target_rotation)
        
        self.q[0:3] = target_position
        self.q[3:7] = np.array([target_quat.x, target_quat.y, target_quat.z, target_quat.w])
        
        # 3. Establish the ROS Bridge Connection
        # Update host if your ROS master/rosbridge_suite is on a different machine
        self.client = roslibpy.Ros(host='localhost', port=9090)
        
        # Subscribe to standard ROS JointState messages
        self.listener = roslibpy.Topic(self.client, '/gripper/joint_states', 'sensor_msgs/JointState')
        self.ft_listener = roslibpy.Topic(self.client, '/ft_data', 'geometry_msgs/WrenchStamped')

        # Paste your measured 10-second bias here.
        # Standard correction is: corrected_wrench = raw_wrench - bias
        self.starting_bias = np.array([
            3.155599,
            -13.89531,
            -4.772635,
            -0.310553,
            -0.069676,
            0.109591,
        ], dtype=float)

        self.last_measured_wrench = np.zeros(6)
        self.last_corrected_wrench = np.zeros(6)
        self.last_kf_adjusted_wrench = np.zeros(6)
        self.last_residual_measurement = np.zeros(6)
        self.residual_kf = VectorKalman6()
        self.residual_kf_enabled = True
        self.residual_near_zero_count = 0
        self.residual_near_zero_count = 0
        # Require more consecutive near-zero updates to avoid premature shutoff
        self.residual_near_zero_required = 10
        # Threshold on mean-absolute residual (per-component) to consider "near zero"
        self.residual_disable_norm = 0.02
        # Minimum KF update count before allowing shutoff (lets the KF settle)
        self.residual_kf_min_updates = 20
        self.residual_kf_update_count = 0
        self.residual_kf_locked_off = False
        self.last_predicted_wrench = np.zeros(6)
        self.has_joint_state = False
        # Track last printed KF state to detect transitions
        self._last_residual_kf_enabled = self.residual_kf_enabled
        self._last_residual_kf_locked = self.residual_kf_locked_off
        self._last_debug_stats = ""
        
    def start(self):
        print("Connecting to ROS Bridge...")
        self.client.run()
        if self.client.is_connected:
            print("Connected successfully! Listening for joint states...")
            # Assign the callback function
            self.listener.subscribe(self.joint_state_callback)
            self.ft_listener.subscribe(self.ft_callback)
            
            # Keep the main thread alive cleanly
            try:
                while self.client.is_connected:
                    time.sleep(1)
            except KeyboardInterrupt:
                print("\nDisconnecting...")
                self.client.terminate()
        else:
            print("Failed to connect to rosbridge. Is it running?")

    def joint_state_callback(self, message):
        """ This function runs automatically every time a ROS message arrives """
        names = message['name']
        positions = message['position']
        
        # Map the incoming joint angles to their exact matching slots inside Pinocchio
        # This handles situations where ROS sends joints in a different text order than your URDF
        for name, pos in zip(names, positions):
            if name in self.model.names:
                # Find where this joint lives in the kinematic model
                joint_id = self.model.getJointId(name)
                # Free-Flyer occupies velocity index 0-5 and position index 0-6
                # model.joints[joint_id].idx_q gives the exact index for this specific joint in q
                idx_q = self.model.joints[joint_id].idx_q
                self.q[idx_q] = pos

        self.has_joint_state = True

    def _compute_pinocchio_gravity_wrench(self):
        """Compute the gravity wrench at the base joint from Pinocchio."""
        pin.forwardKinematics(self.model, self.data, self.q)
        pin.updateFramePlacements(self.model, self.data)

        pin.crba(self.model, self.data, self.q)
        base_joint_id = 1
        total_inertia = self.data.Ycrb[base_joint_id]

        tau_gravity = pin.computeGeneralizedGravity(self.model, self.data, self.q)
        base_wrench = tau_gravity[0:6]
        return base_joint_id, total_inertia, base_wrench

    def ft_callback(self, message):
        """Receive measured wrench and print it next to the Pinocchio estimate."""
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

        corrected = measured - self.starting_bias
        self.last_corrected_wrench = corrected

        if not self.has_joint_state:
            sys.stdout.write("\rWaiting for joint states before computing Pinocchio wrench..." + " " * 20)
            sys.stdout.flush()
            return

        try:
            base_joint_id, total_inertia, predicted = self._compute_pinocchio_gravity_wrench()
        except Exception as exc:
            sys.stdout.write(f"\rPinocchio computation failed: {exc}" + " " * 20)
            sys.stdout.flush()
            return

        self.last_predicted_wrench = np.asarray(predicted, dtype=float).reshape(6,)
        error = corrected - self.last_predicted_wrench

        measured_force = measured[0:3]
        measured_torque = measured[3:6]
        corrected_force = corrected[0:3]
        corrected_torque = corrected[3:6]
        predicted_force = self.last_predicted_wrench[0:3]
        predicted_torque = self.last_predicted_wrench[3:6]

        # Learn the remaining model mismatch as a slowly varying 6D residual.
        residual_measurement = corrected - self.last_predicted_wrench
        self.last_residual_measurement = residual_measurement
        residual_norm = float(np.linalg.norm(residual_measurement))
        if self.residual_kf_locked_off:
            residual_estimate = np.zeros(6, dtype=float)
        elif not self.residual_kf_enabled:
            residual_estimate = np.zeros(6, dtype=float)
        else:
            residual_estimate = self.residual_kf.update(residual_measurement)
            self.residual_kf_update_count += 1
            # Compute the KF-adjusted wrench and the error vs predicted
            temp_kf_adjusted = corrected - residual_estimate
            temp_kf_error = temp_kf_adjusted - self.last_predicted_wrench
            mean_abs_kf_error = float(np.mean(np.abs(temp_kf_error)))
            # Also keep measurement and estimate summaries for debug
            residual_mean_abs_meas = float(np.mean(np.abs(residual_measurement)))
            residual_mean_abs_est = float(np.mean(np.abs(residual_estimate)))
            # Decide shutoff based on how close the KF-adjusted wrench is to the prediction
            # Compute max-abs too for debugging, but base the shutoff on mean-abs for stability
            max_abs_kf_error = float(np.max(np.abs(temp_kf_error)))
            # Prepare terse debug stats so they persist in the main summary
            self._last_debug_stats = (
                f"residual_norm={residual_norm:.4f} meas_mean_abs={residual_mean_abs_meas:.4f} "
                f"est_mean_abs={residual_mean_abs_est:.4f} kf_err_mean_abs={mean_abs_kf_error:.4f} "
                f"max_abs_kf_err={max_abs_kf_error:.4f} count={self.residual_near_zero_count} updates={self.residual_kf_update_count} enabled={self.residual_kf_enabled}"
            )
            if self.residual_kf_update_count >= self.residual_kf_min_updates and mean_abs_kf_error < self.residual_disable_norm:
                self.residual_near_zero_count += 1
            else:
                self.residual_near_zero_count = 0
            if self.residual_near_zero_count >= self.residual_near_zero_required:
                # Permanently disable the residual KF for the rest of the run
                self.residual_kf_enabled = False
                self.residual_kf_locked_off = True
                self.residual_near_zero_count = 0
                residual_estimate = np.zeros(6, dtype=float)
            # Print state transition when KF changes state
            if (self.residual_kf_enabled != self._last_residual_kf_enabled) or (self.residual_kf_locked_off != self._last_residual_kf_locked):
                trans = f"Residual KF state change: enabled={self._last_residual_kf_enabled}->{self.residual_kf_enabled} locked={self._last_residual_kf_locked}->{self.residual_kf_locked_off}"
                # append transition to the persistent debug stats
                self._last_debug_stats = (self._last_debug_stats + " | " + trans) if self._last_debug_stats else trans
                self._last_residual_kf_enabled = self.residual_kf_enabled
                self._last_residual_kf_locked = self.residual_kf_locked_off
            # Periodic status summary every 100 updates to help debugging
            if self.residual_kf_update_count % 100 == 0:
                print(f"STATUS: updates={self.residual_kf_update_count} near_zero_count={self.residual_near_zero_count} max_abs_kf_error={max_abs_kf_error:.6f} enabled={self.residual_kf_enabled} locked={self.residual_kf_locked_off}")

        kf_adjusted = corrected - residual_estimate
        self.last_kf_adjusted_wrench = kf_adjusted

        kf_error = kf_adjusted - self.last_predicted_wrench
        force_error = kf_error[0:3]
        torque_error = kf_error[3:6]
        residual_force = residual_estimate[0:3]
        residual_torque = residual_estimate[3:6]
        kf_force = kf_adjusted[0:3]
        kf_torque = kf_adjusted[3:6]

        sys.stdout.write("\033[H\033[J")
        print("=" * 72)
        # Persistent debug line from recent updates
        if self._last_debug_stats:
            print(f"DEBUG: {self._last_debug_stats}")
        print(f" MEASURED F/T SENSOR vs PINOCCHIO PREDICTION ({self.model.names[base_joint_id]})")
        print("=" * 72)
        print(f"Total Mass:           {total_inertia.mass:.4f} kg")
        print(f"Composite CoM (m):    {total_inertia.lever.flatten()}")
        print("-- Measured from F/T sensor --")
        print(f"Force  (N):           X: {measured_force[0]: .3f} | Y: {measured_force[1]: .3f} | Z: {measured_force[2]: .3f}")
        print(f"Torque (Nm):          X: {measured_torque[0]: .4f} | Y: {measured_torque[1]: .4f} | Z: {measured_torque[2]: .4f}")
        print(f"|F| / |T|:            {np.linalg.norm(measured_force):.3f} N / {np.linalg.norm(measured_torque):.4f} Nm")
        print("-- Bias-corrected wrench (raw - starting_bias) --")
        print(f"Force  (N):           X: {corrected_force[0]: .3f} | Y: {corrected_force[1]: .3f} | Z: {corrected_force[2]: .3f}")
        print(f"Torque (Nm):          X: {corrected_torque[0]: .4f} | Y: {corrected_torque[1]: .4f} | Z: {corrected_torque[2]: .4f}")
        print(f"|F| / |T|:            {np.linalg.norm(corrected_force):.3f} N / {np.linalg.norm(corrected_torque):.4f} Nm")
        print("-- KF-estimated residual (corrected - predicted mismatch) --")
        print(f"Residual force (N):    X: {residual_force[0]: .3f} | Y: {residual_force[1]: .3f} | Z: {residual_force[2]: .3f}")
        print(f"Residual torque (Nm):  X: {residual_torque[0]: .4f} | Y: {residual_torque[1]: .4f} | Z: {residual_torque[2]: .4f}")
        print("-- KF-adjusted wrench (corrected - residual_estimate) --")
        print(f"Force  (N):           X: {kf_force[0]: .3f} | Y: {kf_force[1]: .3f} | Z: {kf_force[2]: .3f}")
        print(f"Torque (Nm):          X: {kf_torque[0]: .4f} | Y: {kf_torque[1]: .4f} | Z: {kf_torque[2]: .4f}")
        print(f"|F| / |T|:            {np.linalg.norm(kf_force):.3f} N / {np.linalg.norm(kf_torque):.4f} Nm")
        print("-- Pinocchio predicted wrench (gravity-based) --")
        print(f"Force  (N):           X: {predicted_force[0]: .3f} | Y: {predicted_force[1]: .3f} | Z: {predicted_force[2]: .3f}")
        print(f"Torque (Nm):          X: {predicted_torque[0]: .4f} | Y: {predicted_torque[1]: .4f} | Z: {predicted_torque[2]: .4f}")
        print(f"|F| / |T|:            {np.linalg.norm(predicted_force):.3f} N / {np.linalg.norm(predicted_torque):.4f} Nm")
        print(f"Residual KF:          {'ON' if self.residual_kf_enabled else 'OFF'}{' (locked)' if self.residual_kf_locked_off else ''}")
        print("-- KF-adjusted minus predicted --")
        print(f"Force error (N):      X: {force_error[0]: .3f} | Y: {force_error[1]: .3f} | Z: {force_error[2]: .3f}")
        print(f"Torque error (Nm):    X: {torque_error[0]: .4f} | Y: {torque_error[1]: .4f} | Z: {torque_error[2]: .4f}")
        print("=" * 72)
        sys.stdout.flush()

if __name__ == "__main__":
    urdf_file = "delto_gripper_3f.urdf"
    analyzer = PinocchioRosAnalyzer(urdf_file)
    analyzer.start()
