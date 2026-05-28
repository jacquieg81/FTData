import roslibpy
import time
import sys
import numpy as np
pin = None
_pin_candidates = []
try:
    import pinocchio as pinocchio_mod
    _pin_candidates.append(('pinocchio', pinocchio_mod))
except Exception:
    pass
try:
    import pin as pin_mod
    _pin_candidates.append(('pin', pin_mod))
except Exception:
    pass
try:
    import pinocchio_pywrap as pinwrap_mod
    _pin_candidates.append(('pinocchio_pywrap', pinwrap_mod))
except Exception:
    pass

# Choose a candidate that appears to have the needed APIs
for name, mod in _pin_candidates:
    if hasattr(mod, 'buildModelFromUrdf') or hasattr(mod, 'RobotWrapper') or hasattr(mod, 'buildModelFromUrdfString'):
        pin = mod
        try:
            print(f'Using Pinocchio module: {name}')
        except Exception:
            pass
        break
if pin is None and len(_pin_candidates) > 0:
    # pick first available but warn it may not have full API
    pin = _pin_candidates[0][1]
    try:
        print(f'Using Pinocchio fallback module: {_pin_candidates[0][0]} (may lack model-building API)')
    except Exception:
        pass
import os
import traceback
from collections import deque
import threading
import json


def skew(v):
    v = np.asarray(v).reshape(3,)
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def cross_motion(v):
    """Return 6x6 motion cross-product matrix for spatial velocity v = [w, v]."""
    w = np.asarray(v[0:3]).reshape(3,)
    lin = np.asarray(v[3:6]).reshape(3,)
    M = np.zeros((6, 6))
    M[0:3, 0:3] = skew(w)
    M[3:6, 0:3] = skew(lin)
    M[3:6, 3:6] = skew(w)
    return M


def spatial_inertia_from_theta(theta):
    """Build 6x6 spatial inertia matrix from 10-element theta.

    theta: [m, mx, my, mz, Ixx, Iyy, Izz, Ixy, Ixz, Iyz]
    where p = [mx, my, mz] is first moment (m*c) and I is 3x3 rotational inertia
    about sensor origin.
    """
    m = float(theta[0])
    p = np.asarray(theta[1:4], dtype=float)
    Ixx, Iyy, Izz, Ixy, Ixz, Iyz = map(float, theta[4:10])
    I = np.array([[Ixx, Ixy, Ixz], [Ixy, Iyy, Iyz], [Ixz, Iyz, Izz]], dtype=float)
    S = np.zeros((6, 6))
    S[0:3, 0:3] = I
    S[0:3, 3:6] = skew(p)
    S[3:6, 0:3] = -skew(p)
    S[3:6, 3:6] = m * np.eye(3)
    return S


def build_D_i(model, data, frame_id, q=None, dq=None, ddq=None):
    """Numerically assemble D_i (6x10) such that W = D_i @ theta.

    This builds each column by setting theta to the unit basis and computing
    the wrench produced by that inertial parameter using spatial inertia
    equations: F = I * a + crossMotion(v) * I * v.
    """
    # get spatial velocity and acceleration for frame
    if q is None:
        q = np.zeros(model.nq)
    if dq is None:
        dq = np.zeros(model.nv)
    if ddq is None:
        ddq = np.zeros(model.nv)

    try:
        pin.forwardKinematics(model, data, q, dq, ddq)
        pin.updateFramePlacements(model, data)
    except Exception:
        try:
            pin.forwardKinematics(model, data, q)
            pin.updateFramePlacements(model, data)
        except Exception:
            raise

    # Try to compute the frame Jacobian; this is often more reliable than
    # relying on frame velocity accessors for fixed sensor frames.
    J = None
    try:
        pin.computeJointJacobians(model, data, q)
        pin.framesForwardKinematics(model, data, q)
        J = pin.computeFrameJacobian(model, data, q, frame_id)
    except Exception:
        try:
            J = pin.computeFrameJacobian(model, data, q, frame_id)
        except Exception:
            J = None

    # obtain twist v (omega, v) and spatial accel a (alpha, a)
    # For frames, use Pinocchio's frame accessors instead of data.v/data.a indexing.
    try:
        fdata = pin.getFrameVelocity(model, data, frame_id)
    except Exception:
        fdata = None
    try:
        adata = pin.getFrameClassicalAcceleration(model, data, frame_id)
    except Exception:
        try:
            adata = pin.getFrameAcceleration(model, data, frame_id)
        except Exception:
            adata = None
    # represent as 6-vectors [omega, linear], [alpha, linear_acc]
    if (fdata is not None) and hasattr(fdata, 'angular'):
        v_vec = np.hstack((np.array(fdata.angular).reshape(3,), np.array(fdata.linear).reshape(3,)))
    elif J is not None:
        dq_vec = np.asarray(dq, dtype=float).reshape(-1)
        v_j = J.dot(dq_vec)
        v_vec = np.hstack((v_j[:3], v_j[3:6]))
    else:
        # fallback if numpy arrays
        v_vec = np.hstack((np.zeros(3,), np.zeros(3,)))
    if (adata is not None) and hasattr(adata, 'angular'):
        a_vec = np.hstack((np.array(adata.angular).reshape(3,), np.array(adata.linear).reshape(3,)))
    else:
        a_vec = np.hstack((np.zeros(3,), np.zeros(3,)))

    D = np.zeros((6, 10))
    # for each theta basis, build theta vector with 1 in that position
    for j in range(10):
        theta_j = np.zeros(10)
        theta_j[j] = 1.0
        S = spatial_inertia_from_theta(theta_j)
        # compute wrench: S * a + crossMotion(v) * S * v
        term1 = S.dot(a_vec)
        term2 = cross_motion(v_vec).dot(S.dot(v_vec))
        w = term1 + term2
        D[:, j] = w
    return D


def _spatial_force_from_link(R_sensor, t_sensor, R_link, t_link, m, com_local, I_local, omega, alpha, a_origin, g_world):
    """Approximate spatial wrench contributed by one rigid link, expressed in the sensor frame.

    This is a pragmatic link-by-link Newton-Euler accumulation used as a fallback when
    the sensor frame itself is fixed and its own Jacobian is therefore zero.
    """
    com_world = R_link.dot(com_local) + t_link
    c_world = com_world - t_link
    r_sensor = com_world - t_sensor

    # Acceleration of the COM from the link-frame origin acceleration + rigid-body terms.
    a_com = a_origin + np.cross(alpha, c_world) + np.cross(omega, np.cross(omega, c_world))

    # Inertia and gravity in world coordinates.
    I_world = R_link.dot(I_local).dot(R_link.T)
    f_world = m * (a_com + g_world)
    tau_world = I_world.dot(alpha) + np.cross(omega, I_world.dot(omega)) + np.cross(r_sensor, f_world)

    # Express wrench in the sensor frame.
    f_sensor = R_sensor.T.dot(f_world)
    tau_sensor = R_sensor.T.dot(tau_world)
    return np.hstack((tau_sensor, f_sensor))

class ExtrinsicDexterityController:
    def __init__(self, urdf_path, alpha=0.01, delta_thresh=0.03, debug_prediction=False, joint_units='radians'):
        # ROS setup
        self.client = roslibpy.Ros(host='localhost', port=9090)
        self.ft_topic = roslibpy.Topic(self.client, '/ft_data', 'geometry_msgs/WrenchStamped')
        # subscribe to gripper joint states published by your gripper script
        self.joint_sub = roslibpy.Topic(self.client, 'gripper/joint_states', 'sensor_msgs/JointState')
        self.gripper_pub = roslibpy.Topic(self.client, '/gripper_command', 'control_msgs/GripperCommand')
        
        # Force/Torque processing
        self.bias = {'fx': 0.0, 'fy': 0.0, 'fz': 0.0, 'tx': 0.0, 'ty': 0.0, 'tz': 0.0}
        self.last_raw = {'fx': 0.0, 'fy': 0.0, 'fz': 0.0, 'tx': 0.0, 'ty': 0.0, 'tz': 0.0}
        self.alpha = alpha
        self.delta_thresh = delta_thresh
        self.debug_prediction = debug_prediction
        self.joint_units = joint_units
        self._joint_units_auto_reported = False
        self.bias_update_force_gate = 1.0
        self.bias_initialized = False
        self.bias_init_samples = []
        self.bias_init_count = 20
        self.bias_motion_q_scale = 1e-6
        # If joint velocity norm exceeds this, consider the gripper "in motion"
        # and suspend contact detection / bias learning to avoid treating motion
        # induced internal forces as external contacts.
        self.motion_ignore_dq = 0.5  # rad/s (tunable)
        # Learning rate applied to Kalman bias updates to force very slow adaptation
        self.bias_learning_rate = 0.02  # 0..1, smaller => slower
        self.bias_kf_base_Q = None
        
        # Pinocchio dynamics setup (optional)
        self.model = None
        self.data = None
        if pin is not None:
            # Try multiple Pinocchio loaders to support different installs
            loaded = False
            last_exc = None
            try:
                if hasattr(pin, 'buildModelFromUrdf'):
                    try:
                        self.model = pin.buildModelFromUrdf(urdf_path)
                        self.data = self.model.createData()
                        print('Pinocchio: loaded model with buildModelFromUrdf')
                        loaded = True
                    except Exception as e:
                        last_exc = e
                        # try absolute path
                        try:
                            upath = os.path.abspath(urdf_path)
                            self.model = pin.buildModelFromUrdf(upath)
                            self.data = self.model.createData()
                            print('Pinocchio: loaded model with buildModelFromUrdf(abs path)')
                            loaded = True
                        except Exception as e2:
                            last_exc = e2
            except Exception as e:
                last_exc = e

            if not loaded:
                # Try RobotWrapper if available
                try:
                    RobotWrapper = getattr(pin, 'RobotWrapper', None)
                    if RobotWrapper is not None:
                        try:
                            # BuildFromURDF is a common helper
                            if hasattr(RobotWrapper, 'BuildFromURDF'):
                                wrapper = RobotWrapper.BuildFromURDF(urdf_path, [])
                            else:
                                wrapper = RobotWrapper(urdf_path, [])
                            self.model = getattr(wrapper, 'model', None)
                            self.data = getattr(wrapper, 'data', None)
                            self.robot_wrapper = wrapper
                            if self.model is not None and self.data is not None:
                                print('Pinocchio: loaded model via RobotWrapper')
                                loaded = True
                        except Exception as e:
                            last_exc = e
                except Exception as e:
                    last_exc = e

            if not loaded:
                # Try building from URDF string if available
                try:
                    if hasattr(pin, 'buildModelFromUrdfString'):
                        with open(urdf_path, 'r') as fh:
                            urdf_str = fh.read()
                        self.model = pin.buildModelFromUrdfString(urdf_str)
                        self.data = self.model.createData()
                        print('Pinocchio: loaded model with buildModelFromUrdfString')
                        loaded = True
                except Exception as e:
                    last_exc = e

            if not loaded:
                print('pinocchio failed to build model from URDF; last exception:', repr(last_exc))
                try:
                    traceback.print_exception(type(last_exc), last_exc, last_exc.__traceback__)
                except Exception:
                    pass
                self.model = None
                self.data = None
        else:
            # pinocchio not available; methods depending on it will raise later
            pass
        # Log Pinocchio/model availability for debugging
        try:
            if pin is None:
                print('Pinocchio: NOT available (using URDF fallback)')
            else:
                if self.model is not None:
                    nq = getattr(self.model, 'nq', None)
                    nv = getattr(self.model, 'nv', None)
                    print(f'Pinocchio: available, model.nq={nq}, model.nv={nv}')
                else:
                    print('Pinocchio: available but failed to build model from URDF')
        except Exception:
            pass
        self.urdf_path = urdf_path

        # parse all link inertials from URDF for later dynamic theta assembly
        try:
            self.link_inertials = self._parse_all_inertials_from_urdf(urdf_path)
        except Exception:
            self.link_inertials = {}
        
        # State tracking
        if self.model is not None:
            try:
                self.current_q = np.zeros(self.model.nq)
                self.current_dq = np.zeros(self.model.nv)
            except Exception:
                self.current_q = np.array([])
                self.current_dq = np.array([])
        else:
            self.current_q = np.array([])
            self.current_dq = np.array([])
        self._prev_joint_positions = None
        self._prev_joint_time = None
        self.wrench_history = deque(maxlen=50)  # Store recent force measurements
        self.raw_wrench = np.zeros(6)  # Raw sensor wrench
        self.gripper_compensated_wrench = np.zeros(6)  # Raw wrench minus predicted gripper wrench
        self.external_wrench = np.zeros(6)  # Bias-corrected external wrench estimate
        self.contact_forces = np.zeros(6)  # Current estimated contact forces
        
        # Control parameters (from paper)
        self.contact_threshold = 2.0  # Force threshold for contact detection
        self.manipulation_force_limit = 10.0  # Maximum manipulation force
        self.gripper_force_target = 5.0  # Target gripper force
        
        # State machine for extrinsic manipulation
        self.manipulation_state = "APPROACH"  # APPROACH, CONTACT, MANIPULATE, GRASP
        self.contact_point = None
        self.manipulation_direction = None
        
        # Learning components (simplified version of paper's approach)
        self.success_history = deque(maxlen=100)
        self.manipulation_strategies = self._initialize_strategies()

        # Try to compute gripper inertial parameters (theta)
        try:
            if self.model is not None:
                # compute dynamic theta using model kinematics
                self.theta = self.compute_theta_from_model(self.current_q, sensor_frame='delto_base_link')
            else:
                self.theta = self.compute_theta_from_urdf('delto_base_link')
        except Exception:
            self.theta = None

        # Kalman filters
        self.joint_kf = None
        # Determine number of joints (nq). Prefer Pinocchio model if available,
        # otherwise fall back to parsing URDF joints so JointStateKalman can run.
        nq = 0
        if self.model is not None:
            try:
                nq = int(getattr(self.model, 'nq', 0) or 0)
            except Exception:
                nq = 0
        if nq == 0:
            # parse URDF kinematics to count non-fixed joints
            try:
                kin = self._parse_urdf_kinematics(self.urdf_path)
                joints = kin.get('joints', {})
                movable = [j for j in joints.values() if j.get('type', 'revolute') != 'fixed']
                nq = len(movable)
            except Exception:
                nq = 0

        if nq > 0:
            # initialize state arrays if not already sized
            if getattr(self, 'current_q', None) is None or getattr(self.current_q, 'size', 0) != nq:
                self.current_q = np.zeros(nq)
            if getattr(self, 'current_dq', None) is None or getattr(self.current_dq, 'size', 0) != nq:
                self.current_dq = np.zeros(nq)
            self.joint_kf = JointStateKalman(nq, dt=0.01)
        self.bias_kf = BiasKalman(dt=0.01)
        try:
            self.bias_kf_base_Q = np.array(self.bias_kf.Q, copy=True)
        except Exception:
            self.bias_kf_base_Q = None

    def _convert_joint_positions(self, positions):
        """Convert incoming joint positions into radians for Pinocchio/URDF kinematics."""
        arr = np.asarray(positions, dtype=float).reshape(-1)
        units = (self.joint_units or 'radians').lower()
        if units in ('rad', 'radian', 'radians'):
            return arr
        if units in ('auto', 'infer', 'inferred'):
            if arr.size == 0:
                return arr
            max_abs = float(np.nanmax(np.abs(arr)))
            if max_abs <= (2.0 * np.pi + 0.5):
                if self.debug_prediction and not self._joint_units_auto_reported:
                    print('[joint_units] auto-detected radians from position magnitude')
                    self._joint_units_auto_reported = True
                return arr
            if max_abs <= 360.0:
                if self.debug_prediction and not self._joint_units_auto_reported:
                    print('[joint_units] auto-detected degrees from position magnitude')
                    self._joint_units_auto_reported = True
                return np.deg2rad(arr)
            if max_abs <= 3600.0:
                if self.debug_prediction and not self._joint_units_auto_reported:
                    print('[joint_units] auto-detected tenths of degrees from position magnitude')
                    self._joint_units_auto_reported = True
                return np.deg2rad(arr * 0.1)
            if self.debug_prediction and not self._joint_units_auto_reported:
                print('[joint_units] auto could not infer units reliably; leaving positions unchanged')
                self._joint_units_auto_reported = True
            return arr
        if units in ('deg', 'degree', 'degrees'):
            return np.deg2rad(arr)
        if units in ('tenths_deg', 'tenths_degree', 'tenths-deg', '0.1deg', '0.1_deg'):
            return np.deg2rad(arr * 0.1)
        if units in ('counts', 'encoder', 'raw'):
            # Treat as raw counts. Leave as-is unless you provide your own scaling.
            return arr
        return arr

    def _convert_joint_velocities(self, velocities):
        """Convert incoming joint velocities into radians/sec."""
        arr = np.asarray(velocities, dtype=float).reshape(-1)
        units = (self.joint_units or 'radians').lower()
        if units in ('rad', 'radian', 'radians'):
            return arr
        if units in ('auto', 'infer', 'inferred'):
            if arr.size == 0:
                return arr
            max_abs = float(np.nanmax(np.abs(arr)))
            if max_abs <= (2.0 * np.pi + 0.5):
                return arr
            if max_abs <= 360.0:
                return np.deg2rad(arr)
            if max_abs <= 3600.0:
                return np.deg2rad(arr * 0.1)
            return arr
        if units in ('deg', 'degree', 'degrees'):
            return np.deg2rad(arr)
        if units in ('tenths_deg', 'tenths_degree', 'tenths-deg', '0.1deg', '0.1_deg'):
            return np.deg2rad(arr * 0.1)
        if units in ('counts', 'encoder', 'raw'):
            return arr
        return arr
        
    def _initialize_strategies(self):
        """Initialize manipulation strategies as described in the paper"""
        strategies = {
            'pivot': {
                'description': 'Pivot object against surface',
                'force_direction': np.array([0, 0, -1]),  # Downward force
                'success_rate': 0.5
            },
            'slide': {
                'description': 'Slide object along surface',
                'force_direction': np.array([1, 0, 0]),   # Horizontal force
                'success_rate': 0.5
            },
            'tilt': {
                'description': 'Tilt object using wall contact',
                'force_direction': np.array([0, 1, 0]),   # Lateral force
                'success_rate': 0.5
            }
        }
        return strategies
    
    def start(self):
        """Initialize ROS connections and start the control loop"""
        self.client.run()
        self.ft_topic.subscribe(self.ft_callback)
        self.joint_sub.subscribe(self.joint_callback)
        print("ExtrinsicDexterityController connected to ROS.")

        # Start control loop thread
        self._running = True
        self._control_thread = threading.Thread(target=self._control_loop)
        self._control_thread.daemon = True
        self._control_thread.start()

    def stop(self):
        """Stop the controller and unsubscribe topics"""
        self._running = False
        try:
            self.ft_topic.unsubscribe()
            self.joint_sub.unsubscribe()
            self.gripper_pub.unadvertise()
        except Exception:
            pass
        try:
            if hasattr(self, '_control_thread'):
                self._control_thread.join(timeout=1.0)
        except Exception:
            pass

    def ft_callback(self, message):
        """ROS callback for force/torque sensor (WrenchStamped)"""
        try:
            f = message['wrench']['force']
            t = message['wrench']['torque']
        except Exception:
            # message may include header wrapper
            f = message.get('wrench', {}).get('force', {'x':0,'y':0,'z':0})
            t = message.get('wrench', {}).get('torque', {'x':0,'y':0,'z':0})

        raw = {
            'fx': float(f['x']), 'fy': float(f['y']), 'fz': float(f['z']),
            'tx': float(t['x']), 'ty': float(t['y']), 'tz': float(t['z'])
        }
        raw_vec = np.array([
            raw['fx'], raw['fy'], raw['fz'],
            raw['tx'], raw['ty'], raw['tz'],
        ], dtype=float)
        self.raw_wrench = raw_vec

        # Remove the gripper's own predicted wrench so the bias learns on the
        # gripper-zeroed signal rather than on the loaded sensor reading.
        internal_wrench = np.zeros(6)
        try:
            if self.model is not None and getattr(self.current_q, 'size', 0) > 0:
                internal_wrench = np.asarray(
                    self.compute_predicted_wrench(
                        self.current_q,
                        self.current_dq,
                        link_name='delto_base_link',
                    ),
                    dtype=float,
                ).reshape(6,)
        except Exception:
            internal_wrench = np.zeros(6)

        compensated = raw_vec - internal_wrench
        self.gripper_compensated_wrench = compensated

        # Seed the bias from a short window of gripper-compensated samples.
        # This gives the controller a nonzero baseline to cancel the static
        # wrench from the attached gripper before the slow drift estimator takes over.
        if not self.bias_initialized:
            self.bias_init_samples.append(np.asarray(compensated, dtype=float).reshape(6,))
            if len(self.bias_init_samples) >= self.bias_init_count:
                init_bias = np.mean(np.vstack(self.bias_init_samples), axis=0)
                for idx, key in enumerate(('fx', 'fy', 'fz', 'tx', 'ty', 'tz')):
                    self.bias[key] = float(init_bias[idx])
                self.bias_initialized = True
                self.bias_init_samples.clear()
                try:
                    self.bias_kf.x[0:6] = init_bias
                except Exception:
                    pass

        # Predict bias drift every wrench update, then correct it using the
        # gripper-compensated wrench. This keeps the bias from drifting while
        # still allowing it to track slow sensor offset changes.
        try:
            motion_scale = float(np.linalg.norm(np.asarray(self.current_dq, dtype=float).reshape(-1))) if getattr(self.current_dq, 'size', 0) > 0 else 0.0
            in_motion = motion_scale > self.motion_ignore_dq
            q_scale = 1.0 + min(motion_scale, 20.0) * self.bias_motion_q_scale
            if self.bias_kf_base_Q is not None:
                self.bias_kf.Q = self.bias_kf_base_Q * q_scale
            self.bias_kf.predict()
        except Exception:
            pass

        if self.bias_initialized:
            current_bias = np.asarray(self.bias_kf.get_bias(), dtype=float).reshape(6,)
            corrected = compensated - current_bias
            force_norm = float(np.linalg.norm(corrected[:3]))
            torque_norm = float(np.linalg.norm(corrected[3:]))
            # Only update bias when we're not moving and forces are small.
            if (not in_motion) and force_norm < self.bias_update_force_gate and torque_norm < (2.0 * self.bias_update_force_gate):
                try:
                    # apply Kalman update but blend the state with previous to constrain learning rate
                    old_x = np.array(self.bias_kf.x, copy=True)
                    self.bias_kf.update(compensated)
                    try:
                        # blend bias (x[0:6]) and bias rate (x[6:12]) with a small learning rate
                        self.bias_kf.x[0:6] = old_x[0:6] + self.bias_learning_rate * (self.bias_kf.x[0:6] - old_x[0:6])
                        self.bias_kf.x[6:12] = old_x[6:12] + self.bias_learning_rate * (self.bias_kf.x[6:12] - old_x[6:12])
                    except Exception:
                        pass
                except Exception:
                    pass

        bias_vec = np.asarray(self.bias_kf.get_bias(), dtype=float).reshape(6,) if self.bias_initialized else np.array([self.bias[k] for k in ('fx', 'fy', 'fz', 'tx', 'ty', 'tz')], dtype=float)
        for idx, key in enumerate(('fx', 'fy', 'fz', 'tx', 'ty', 'tz')):
            self.bias[key] = float(bias_vec[idx])

        # Subtract the learned bias from the gripper-zeroed wrench to obtain
        # an external force/torque estimate.
        clean = np.array([
            compensated[0] - self.bias['fx'],
            compensated[1] - self.bias['fy'],
            compensated[2] - self.bias['fz'],
            compensated[3] - self.bias['tx'],
            compensated[4] - self.bias['ty'],
            compensated[5] - self.bias['tz'],
        ])

        # Save last
        self.last_raw['fx'] = float(compensated[0])
        self.last_raw['fy'] = float(compensated[1])
        self.last_raw['fz'] = float(compensated[2])
        self.last_raw['tx'] = float(compensated[3])
        self.last_raw['ty'] = float(compensated[4])
        self.last_raw['tz'] = float(compensated[5])

        # Store history and update current estimate
        # If the gripper is in motion, suppress external-wrench reporting so that
        # motion-induced internal dynamics aren't treated as external contact.
        try:
            in_motion  # referenced earlier
        except Exception:
            in_motion = False

        if in_motion:
            self.external_wrench = np.zeros(6)
            self.contact_forces = np.zeros(6)
        else:
            self.wrench_history.append(clean)
            self.external_wrench = clean
            self.contact_forces = clean
            # also append to history for smoothing
            if len(self.wrench_history) > self.wrench_history.maxlen:
                # deque will handle truncation automatically
                pass

    def joint_callback(self, message):
        """ROS callback for joint states -- keep current q/dq"""
        try:
            positions = message.get('position', [])
            velocities = message.get('velocity', [])
            now = time.time()

            positions_rad = self._convert_joint_positions(positions)
            velocities_rad = self._convert_joint_velocities(velocities)

            # If message provides joint names, try to map them to model q indices
            names = message.get('name', [])
            if self.model is not None and len(names) > 0:
                # best-effort mapping: use model.getJointId and joint.idx_q if present
                for i, nm in enumerate(names):
                    try:
                        jid = self.model.getJointId(nm)
                        j = self.model.joints[jid]
                        q_idx = getattr(j, 'idx_q', None)
                        if q_idx is None:
                            q_idx = getattr(j, 'idx', None)
                        # fallback: if still None, use i
                        if q_idx is None:
                            q_idx = i
                        if i < len(positions_rad) and q_idx < getattr(self.current_q, 'size', len(positions_rad)):
                            if self.current_q.size > 0:
                                self.current_q[q_idx] = float(positions_rad[i])
                        if i < len(velocities_rad) and q_idx < getattr(self.current_dq, 'size', len(velocities_rad)):
                            if self.current_dq.size > 0:
                                self.current_dq[q_idx] = float(velocities_rad[i])
                    except Exception:
                        # fallback to positional fill if mapping fails for this name
                        pass
                # if mapping didn't populate arrays because sizes mismatched, fallback to positional copy
                if self.current_q.size == 0 or len(positions_rad) == self.current_q.size:
                    n = min(len(positions_rad), self.current_q.size)
                    if n > 0:
                        self.current_q[:n] = np.array(positions_rad[:n])
                if self.current_dq.size == 0 or len(velocities_rad) == self.current_dq.size:
                    m = min(len(velocities_rad), self.current_dq.size)
                    if m > 0:
                        self.current_dq[:m] = np.array(velocities_rad[:m])
            else:
                # No names or no model: positional copy into arrays if sizes allow
                n = min(len(positions), self.current_q.size)
                if n > 0:
                    self.current_q[:n] = np.array(positions_rad[:n])
                m = min(len(velocities_rad), self.current_dq.size)
                if m > 0:
                    self.current_dq[:m] = np.array(velocities_rad[:m])

            # If the message velocity field is missing or all zeros, estimate dq from
            # position differences so moving joints still produce a nonzero motion input.
            velocities_arr = np.asarray(velocities, dtype=float) if len(velocities) > 0 else np.array([])
            needs_velocity_estimate = (
                velocities_arr.size == 0
                or np.all(np.abs(velocities_arr) < 1e-12)
            )
            if needs_velocity_estimate and self._prev_joint_positions is not None and self._prev_joint_time is not None:
                dt = max(now - self._prev_joint_time, 1e-6)
                prev = np.asarray(self._prev_joint_positions, dtype=float)
                curr = np.asarray(self.current_q, dtype=float)
                n = min(prev.size, curr.size, self.current_dq.size)
                if n > 0:
                    self.current_dq[:n] = (curr[:n] - prev[:n]) / dt
                    if self.debug_prediction:
                        print('[joint_callback] estimated dq from position delta:')
                        print('  dt:', dt)
                        print('  dq_head:', self.current_dq[: min(6, n)])

            self._prev_joint_positions = np.array(self.current_q, copy=True)
            self._prev_joint_time = now
            # save latest joint name->position mapping for URDF-FK fallback
            try:
                if len(names) > 0 and len(positions_rad) > 0:
                    # store converted (radians) joint values for URDF FK and bias/prediction
                    self.last_joint_positions = {names[i]: float(positions_rad[i]) for i in range(min(len(names), len(positions_rad)))}
                else:
                    self.last_joint_positions = {}
            except Exception:
                self.last_joint_positions = {}
            # Mark that we have received at least one joint-state message.
            self.has_joint_state = True
            if self.debug_prediction:
                print('[joint_callback] received joint state:')
                print('  names:', names)
                print('  positions_len:', len(positions), 'velocities_len:', len(velocities))
                if len(positions) > 0:
                    print('  first positions:', np.asarray(positions[: min(6, len(positions))]))
                    print('  first positions_rad:', np.asarray(positions_rad[: min(6, len(positions_rad))]))
                if len(velocities) > 0:
                    print('  first velocities:', np.asarray(velocities[: min(6, len(velocities))]))
                    print('  first velocities_rad:', np.asarray(velocities_rad[: min(6, len(velocities_rad))]))
                print('  current_q_size:', getattr(self.current_q, 'size', None), 'current_dq_size:', getattr(self.current_dq, 'size', None))
            # Recompute theta from model if possible (gripper configuration changed)
            try:
                if hasattr(self, 'link_inertials') and len(self.link_inertials) > 0 and self.model is not None:
                    self.compute_theta_from_model(self.current_q, sensor_frame='delto_base_link')
            except Exception:
                pass
        except Exception:
            pass

    def _control_loop(self):
        """Periodic control loop handling state machine and actions"""
        rate = 50.0  # Hz
        period = 1.0 / rate
        while getattr(self, '_running', False) and self.client.is_connected:
            try:
                self.process_wrench()
                self.update_state_machine()
                self.apply_manipulation()
            except Exception:
                pass
            time.sleep(period)

    def process_wrench(self):
        """Process recent wrenches to produce a smoothed estimate"""
        if len(self.wrench_history) == 0:
            return
        arr = np.vstack(self.wrench_history)
        # simple median filter across history
        smoothed = np.median(arr, axis=0)
        self.contact_forces = smoothed

    def compute_predicted_wrench(self, q=None, dq=None, ddq=None, link_name='delto_base_link'):
        """Compute predicted wrench on sensor using theta and kinematics.

        Returns 6-vector predicted wrench (D_i * theta). If pinocchio or theta
        are not available, returns zeros.
        """
        if pin is None or self.theta is None or self.model is None or self.data is None:
            if self.debug_prediction:
                print('[predicted_wrench] early return zero: missing pin/theta/model/data')
                print('  pin is None:', pin is None)
                print('  theta is None:', self.theta is None)
                print('  model is None:', self.model is None)
                print('  data is None:', self.data is None)
            return np.zeros(6)
        if q is None:
            q = self.current_q
        if dq is None:
            dq = self.current_dq
        if ddq is None:
            ddq = np.zeros_like(dq)

        if self.debug_prediction:
            print('[predicted_wrench] input state:')
            print('  q_size:', getattr(q, 'size', None), 'dq_size:', getattr(dq, 'size', None), 'ddq_size:', getattr(ddq, 'size', None))
            print('  q_head:', np.asarray(q)[: min(6, len(q))] if q is not None else None)
            print('  dq_head:', np.asarray(dq)[: min(6, len(dq))] if dq is not None else None)
            print('  theta:', np.asarray(self.theta))

        try:
            pin.forwardKinematics(self.model, self.data, q, dq, ddq)
            pin.updateFramePlacements(self.model, self.data)
        except Exception:
            try:
                pin.forwardKinematics(self.model, self.data, q)
                pin.updateFramePlacements(self.model, self.data)
            except Exception:
                if self.debug_prediction:
                    print('[predicted_wrench] early return zero: forwardKinematics failed')
                return np.zeros(6)

        J = None
        try:
            pin.computeJointJacobians(self.model, self.data, q)
            pin.framesForwardKinematics(self.model, self.data, q)
            J = pin.computeFrameJacobian(self.model, self.data, q, link_name)
        except Exception:
            try:
                frame_id_tmp = self.model.getFrameId(link_name)
                J = pin.computeFrameJacobian(self.model, self.data, q, frame_id_tmp)
            except Exception:
                J = None

        # find frame id for link
        frame_id = None
        for i, f in enumerate(self.model.frames):
            if f.name == link_name:
                frame_id = i
                break
        if frame_id is None:
            try:
                frame_id = self.model.getFrameId(link_name)
            except Exception:
                if self.debug_prediction:
                    print('[predicted_wrench] early return zero: frame lookup failed for', link_name)
                    print('  model frame names sample:', [f.name for f in self.model.frames[: min(12, len(self.model.frames))]])
                return np.zeros(6)

        if self.debug_prediction:
            try:
                print('[predicted_wrench] frame lookup:')
                print('  link_name:', link_name)
                print('  frame_id:', frame_id)
                print('  frame_name:', self.model.frames[frame_id].name)
            except Exception:
                pass

        # get spatial velocity and acceleration for frame
        try:
            try:
                v = pin.getFrameVelocity(self.model, self.data, frame_id)
            except Exception:
                v = None
            try:
                a = pin.getFrameClassicalAcceleration(self.model, self.data, frame_id)
            except Exception:
                try:
                    a = pin.getFrameAcceleration(self.model, self.data, frame_id)
                except Exception:
                    a = None

            # If frame-accessor motion is zero, derive twist from the Jacobian.
            if J is not None:
                dq_vec = np.asarray(dq, dtype=float).reshape(-1)
                if v is None or float(np.linalg.norm(np.hstack((v.angular, v.linear)))) < 1e-12:
                    v_j = J.dot(dq_vec)
                    try:
                        from types import SimpleNamespace
                        v = SimpleNamespace(angular=np.asarray(v_j[:3]).reshape(3,), linear=np.asarray(v_j[3:6]).reshape(3,))
                    except Exception:
                        pass
                if (a is None or float(np.linalg.norm(np.hstack((a.angular, a.linear)))) < 1e-12) and ddq is not None:
                    ddq_vec = np.asarray(ddq, dtype=float).reshape(-1)
                    a_j = J.dot(ddq_vec)
                    try:
                        from types import SimpleNamespace
                        a = SimpleNamespace(angular=np.asarray(a_j[:3]).reshape(3,), linear=np.asarray(a_j[3:6]).reshape(3,))
                    except Exception:
                        pass

            if self.debug_prediction:
                try:
                    v_norm = None if v is None else float(np.linalg.norm(np.hstack((v.angular, v.linear))))
                    a_norm = None if a is None else float(np.linalg.norm(np.hstack((a.angular, a.linear))))
                    print('[predicted_wrench] frame motion:')
                    print('  v_norm:', v_norm)
                    print('  a_norm:', a_norm)
                    if v is not None:
                        print('  v.angular:', np.asarray(v.angular))
                        print('  v.linear:', np.asarray(v.linear))
                    if a is not None:
                        print('  a.angular:', np.asarray(a.angular))
                        print('  a.linear:', np.asarray(a.linear))
                    if J is not None:
                        print('  jacobian_norm:', float(np.linalg.norm(J)))
                        print('  jacobian_head:', np.asarray(J)[: min(3, J.shape[0]), : min(6, J.shape[1])])
                except Exception:
                    pass
        except Exception:
            # fallback: zeros
            return np.zeros(6)

        # If the sensor frame itself is fixed, its own twist/Jacobian will be zero.
        # In that case, estimate the transmitted wrench by summing the moving links.
        use_link_sum = True
        try:
            if v is not None:
                use_link_sum = float(np.linalg.norm(np.hstack((v.angular, v.linear)))) < 1e-12
        except Exception:
            use_link_sum = True

        if use_link_sum and getattr(self, 'link_inertials', None):
            try:
                # Update all frame placements to get link poses.
                pin.framesForwardKinematics(self.model, self.data, q)
            except Exception:
                pass

            try:
                sensor_T = self.data.oMf[frame_id]
                R_sensor = sensor_T.rotation
                t_sensor = sensor_T.translation
            except Exception:
                R_sensor = np.eye(3)
                t_sensor = np.zeros(3)

            g_world = np.array([0.0, 0.0, -9.81])
            wrench_sum = np.zeros(6)

            if self.debug_prediction:
                print('[predicted_wrench] using link-sum fallback for fixed sensor frame')

            for lname, inv in self.link_inertials.items():
                if lname == link_name:
                    continue
                try:
                    fid = self.model.getFrameId(lname)
                except Exception:
                    continue
                try:
                    T_link = self.data.oMf[fid]
                    R_link = T_link.rotation
                    t_link = T_link.translation
                except Exception:
                    continue

                # Motion of the link frame.
                try:
                    v_link = pin.getFrameVelocity(self.model, self.data, fid)
                except Exception:
                    v_link = None
                try:
                    a_link = pin.getFrameClassicalAcceleration(self.model, self.data, fid)
                except Exception:
                    try:
                        a_link = pin.getFrameAcceleration(self.model, self.data, fid)
                    except Exception:
                        a_link = None

                omega = np.zeros(3)
                alpha = np.zeros(3)
                a_origin = np.zeros(3)
                if v_link is not None and hasattr(v_link, 'angular'):
                    omega = np.asarray(v_link.angular).reshape(3,)
                if a_link is not None and hasattr(a_link, 'angular'):
                    alpha = np.asarray(a_link.angular).reshape(3,)
                    a_origin = np.asarray(a_link.linear).reshape(3,)

                wrench_sum += _spatial_force_from_link(
                    R_sensor=R_sensor,
                    t_sensor=t_sensor,
                    R_link=R_link,
                    t_link=t_link,
                    m=float(inv['mass']),
                    com_local=np.asarray(inv['com'], dtype=float).reshape(3,),
                    I_local=np.asarray(inv['I'], dtype=float).reshape(3, 3),
                    omega=omega,
                    alpha=alpha,
                    a_origin=a_origin,
                    g_world=g_world,
                )

            if self.debug_prediction:
                print('[predicted_wrench] link-sum wrench:', wrench_sum)
            return np.asarray(wrench_sum).reshape(6,)

        # build spatial inertia from theta
        m = float(self.theta[0])
        com = np.array([self.theta[1] / (m + 1e-12), self.theta[2] / (m + 1e-12), self.theta[3] / (m + 1e-12)]) if m != 0 else np.zeros(3)
        Ixx, Iyy, Izz, Ixy, Ixz, Iyz = map(float, self.theta[4:10])
        inertia_mat = np.array([[Ixx, Ixy, Ixz], [Ixy, Iyy, Iyz], [Ixz, Iyz, Izz]])

        try:
            I = pin.Inertia(m, com, inertia_mat)
            # spatial force: f = I * a + crossM(v) * (I * v)
            Ia = I.multiply(a) if (a is not None and hasattr(I, 'multiply')) else None
            if Ia is None:
                # fallback: attempt to use matrix multiply
                # build 6x6 spatial inertia matrix
                S = np.zeros((6, 6))
                S[0:3, 0:3] = inertia_mat
                S[0:3, 3:6] = m * skew(com)
                S[3:6, 0:3] = -m * skew(com)
                S[3:6, 3:6] = m * np.eye(3)
                a_vec = np.hstack((a.angular, a.linear)) if (a is not None and hasattr(a, 'angular')) else np.zeros(6)
                v_vec = np.hstack((v.angular, v.linear)) if (v is not None and hasattr(v, 'angular')) else np.zeros(6)
                Ia_vec = S.dot(a_vec)
                # crossMotion(v) * (S * v)
                cross = pin.cross(v) if hasattr(pin, 'cross') else (pin.crossMotion(v) if (v is not None and hasattr(pin, 'crossMotion')) else None)
                if cross is not None:
                    f_vec = Ia_vec + cross.dot(S.dot(v_vec))
                else:
                    f_vec = Ia_vec
                # ensure length 6
                return np.asarray(f_vec).reshape(6,)
            else:
                cross_term = None
                try:
                    if hasattr(pin, 'cross'):
                        cross_term = pin.cross(v).action(I.multiply(v))
                    elif hasattr(pin, 'crossMotion'):
                        cross_term = pin.crossMotion(v).action(I.multiply(v))
                except Exception:
                    cross_term = None
                fv = Ia + cross_term if cross_term is not None else Ia
                # convert spatial force to 6-vector
                vec = np.hstack((fv.rot, fv.lin)) if hasattr(fv, 'rot') else np.zeros(6)
                if self.debug_prediction:
                    print('[predicted_wrench] computed wrench:', np.asarray(vec).reshape(6,))
                return np.asarray(vec).reshape(6,)
        except Exception:
            if self.debug_prediction:
                print('[predicted_wrench] early return zero: exception during wrench computation')
                traceback.print_exc()
            return np.zeros(6)

    def detect_contact(self):
        """Return True if contact is detected based on force magnitude"""
        # If gripper is in motion, don't report contact
        try:
            motion_scale = float(np.linalg.norm(np.asarray(self.current_dq, dtype=float).reshape(-1))) if getattr(self.current_dq, 'size', 0) > 0 else 0.0
        except Exception:
            motion_scale = 0.0
        if motion_scale > getattr(self, 'motion_ignore_dq', 0.5):
            return False
        f = self.contact_forces[:3]
        mag = np.linalg.norm(f)
        return mag > self.contact_threshold

    def update_state_machine(self):
        """Update manipulation state machine based on sensor data"""
        contact = self.detect_contact()
        if self.manipulation_state == 'APPROACH':
            if contact:
                self.manipulation_state = 'CONTACT'
                # choose direction and contact point approx
                f = self.contact_forces[:3]
                self.manipulation_direction = f / (np.linalg.norm(f) + 1e-9)
                self.contact_point = None
        elif self.manipulation_state == 'CONTACT':
            # decide strategy and start manipulate if appropriate
            self.current_strategy = self.select_strategy()
            self.manipulation_state = 'MANIPULATE'
        elif self.manipulation_state == 'MANIPULATE':
            # if force rises near target or we detect a stable change, attempt grasp
            fmag = np.linalg.norm(self.contact_forces[:3])
            if fmag > (0.8 * self.manipulation_force_limit):
                self.manipulation_state = 'GRASP'
        elif self.manipulation_state == 'GRASP':
            # simulate success condition and update learning
            success = np.linalg.norm(self.contact_forces[:3]) > self.gripper_force_target
            self.success_history.append(success)
            # Update strategy success estimate
            if hasattr(self, 'current_strategy') and self.current_strategy in self.manipulation_strategies:
                s = self.manipulation_strategies[self.current_strategy]
                # simple incremental update
                s['success_rate'] = 0.9 * s.get('success_rate', 0.5) + 0.1 * float(success)
            # after grasp, return to approach
            self.manipulation_state = 'APPROACH'

    def select_strategy(self):
        """Choose a manipulation strategy based on measured contact direction"""
        if self.manipulation_direction is None:
            # fallback to highest success rate
            best = max(self.manipulation_strategies.items(), key=lambda kv: kv[1].get('success_rate', 0))[0]
            return best
        # compute alignment with each strategy force_direction
        best = None
        best_score = -1e9
        for name, s in self.manipulation_strategies.items():
            fd = s['force_direction']
            score = float(np.dot(fd / (np.linalg.norm(fd)+1e-9), self.manipulation_direction)) + s.get('success_rate', 0)
            if score > best_score:
                best_score = score
                best = name
        return best

    def apply_manipulation(self):
        """Apply manipulation action using the selected strategy and gripper"""
        if not hasattr(self, 'current_strategy'):
            return
        strat = self.manipulation_strategies.get(self.current_strategy, None)
        if strat is None:
            return

        # Build a simple gripper command message using control_msgs/GripperCommand shape
        cmd = {
            'command': {
                'position': 0.0,
                'max_effort': float(self.gripper_force_target)
            }
        }
        try:
            self.gripper_pub.publish(roslibpy.Message(cmd))
        except Exception:
            # if publish fails (e.g., not connected), ignore silently
            pass

    def save_results(self, path='manipulation_log.json'):
        """Dump a brief log with strategy success rates and recent history"""
        out = {
            'strategies': {k: {'success_rate': v.get('success_rate', 0.0)} for k, v in self.manipulation_strategies.items()},
            'recent_success': list(self.success_history)
        }
        with open(path, 'w') as fh:
            json.dump(out, fh, indent=2)

    def compute_theta_from_urdf(self, link_name='delto_base_link'):
        """Parse the URDF and extract a 10x1 inertial parameter vector `theta`.

        theta format: [m, mx, my, mz, Ixx, Iyy, Izz, Ixy, Ixz, Iyz]
        where m*cx = mx etc. Falls back to searching frames if necessary.
        """
        import xml.etree.ElementTree as ET
        tree = ET.parse(self.urdf_path)
        root = tree.getroot()

        # URDF uses <link name="..."> with child <inertial>
        ns = ''
        # find link
        link = None
        for l in root.findall('link'):
            if l.get('name') == link_name:
                link = l
                break
        if link is None:
            # try namespaced tags
            for l in root.findall('.//{http://www.ros.org}link'):
                if l.get('name') == link_name:
                    link = l
                    break
        if link is None:
            raise ValueError(f"Link '{link_name}' not found in URDF")

        inertial = link.find('inertial')
        if inertial is None:
            # try namespaced
            inertial = link.find('{http://www.ros.org}inertial')
        if inertial is None:
            raise ValueError(f"No inertial tag for link '{link_name}' in URDF")

        mass_tag = inertial.find('mass') or inertial.find('{http://www.ros.org}mass')
        inertia_tag = inertial.find('inertia') or inertial.find('{http://www.ros.org}inertia')
        origin_tag = inertial.find('origin') or inertial.find('{http://www.ros.org}origin')

        m = float(mass_tag.get('value')) if mass_tag is not None else 0.0
        # origin gives com offset
        if origin_tag is not None and origin_tag.get('xyz'):
            xyz = [float(x) for x in origin_tag.get('xyz').split()]
            cx, cy, cz = xyz[0], xyz[1], xyz[2]
        else:
            cx = cy = cz = 0.0

        if inertia_tag is not None:
            ixx = float(inertia_tag.get('ixx', '0'))
            iyy = float(inertia_tag.get('iyy', '0'))
            izz = float(inertia_tag.get('izz', '0'))
            ixy = float(inertia_tag.get('ixy', '0'))
            ixz = float(inertia_tag.get('ixz', '0'))
            iyz = float(inertia_tag.get('iyz', '0'))
        else:
            ixx = iyy = izz = ixy = ixz = iyz = 0.0

        # assemble theta: mass, first moments (m*cx...), inertia terms
        theta = np.array([m, m * cx, m * cy, m * cz, ixx, iyy, izz, ixy, ixz, iyz], dtype=float)
        return theta

    def _parse_all_inertials_from_urdf(self, urdf_path):
        """Parse the URDF and return dict of per-link inertials: {name: {mass, com, I}}"""
        import xml.etree.ElementTree as ET
        tree = ET.parse(urdf_path)
        root = tree.getroot()
        inertials = {}
        for l in root.findall('link'):
            name = l.get('name')
            inertial = l.find('inertial')
            if inertial is None:
                continue
            def find_child(elem, tag):
                c = elem.find(tag)
                if c is not None:
                    return c
                return elem.find(f'{{http://www.ros.org}}{tag}')
            mass_tag = find_child(inertial, 'mass')
            origin_tag = find_child(inertial, 'origin')
            inertia_tag = find_child(inertial, 'inertia')
            if mass_tag is None or inertia_tag is None:
                continue
            m = float(mass_tag.get('value', '0'))
            if origin_tag is not None and origin_tag.get('xyz'):
                xyz = [float(x) for x in origin_tag.get('xyz').split()]
                com = np.array(xyz)
            else:
                com = np.zeros(3)
            ixx = float(inertia_tag.get('ixx', '0'))
            iyy = float(inertia_tag.get('iyy', '0'))
            izz = float(inertia_tag.get('izz', '0'))
            ixy = float(inertia_tag.get('ixy', '0'))
            ixz = float(inertia_tag.get('ixz', '0'))
            iyz = float(inertia_tag.get('iyz', '0'))
            I = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])
            inertials[name] = {'mass': m, 'com': com, 'I': I}
        return inertials

    def _parse_urdf_kinematics(self, urdf_path):
        """Parse joints and build a simple kinematic tree from URDF for FK without Pinocchio."""
        import xml.etree.ElementTree as ET
        tree = ET.parse(urdf_path)
        root = tree.getroot()
        joints = {}
        child_links = set()
        for j in root.findall('joint'):
            name = j.get('name')
            jtype = j.get('type', 'revolute')
            parent = j.find('parent').get('link') if j.find('parent') is not None else None
            child = j.find('child').get('link') if j.find('child') is not None else None
            child_links.add(child)
            origin = j.find('origin')
            if origin is None:
                origin = j.find('{http://www.ros.org}origin')
            if origin is not None and origin.get('xyz'):
                xyz = [float(x) for x in origin.get('xyz').split()]
            else:
                xyz = [0.0, 0.0, 0.0]
            rpy = [0.0, 0.0, 0.0]
            if origin is not None and origin.get('rpy'):
                rpy = [float(x) for x in origin.get('rpy').split()]
            axis_tag = j.find('axis')
            axis = [1.0, 0.0, 0.0]
            if axis_tag is not None and axis_tag.get('xyz'):
                axis = [float(x) for x in axis_tag.get('xyz').split()]
            joints[name] = {'type': jtype, 'parent': parent, 'child': child, 'origin_xyz': np.array(xyz), 'origin_rpy': np.array(rpy), 'axis': np.array(axis)}

        # find root link (one that is not child)
        links = [l.get('name') for l in root.findall('link')]
        root_link = None
        for ln in links:
            if ln not in child_links:
                root_link = ln
                break

        return {'joints': joints, 'root': root_link}

    def _transform_from_origin(self, xyz, rpy):
        # build homogeneous transform from xyz and rpy
        rx, ry, rz = rpy
        # rotation matrices
        Rx = np.array([[1,0,0],[0,np.cos(rx),-np.sin(rx)],[0,np.sin(rx),np.cos(rx)]])
        Ry = np.array([[np.cos(ry),0,np.sin(ry)],[0,1,0],[-np.sin(ry),0,np.cos(ry)]])
        Rz = np.array([[np.cos(rz),-np.sin(rz),0],[np.sin(rz),np.cos(rz),0],[0,0,1]])
        R = Rz.dot(Ry).dot(Rx)
        T = np.eye(4)
        T[0:3,0:3] = R
        T[0:3,3] = xyz
        return T

    def _forward_kinematics_urdf(self, q_map):
        """Compute transforms for each link using parsed URDF kinematics and joint angles in q_map (name->value).

        Returns dict link_name->4x4 transform in world frame.
        """
        # ensure we have parsed joints
        if not hasattr(self, '_urdf_kin'):
            try:
                self._urdf_kin = self._parse_urdf_kinematics(self.urdf_path)
            except Exception:
                return {}
        kin = self._urdf_kin
        joints = kin['joints']
        root = kin['root']
        # build adjacency: parent->list of joints
        parent_map = {}
        for jn, j in joints.items():
            parent_map.setdefault(j['parent'], []).append((jn, j))

        transforms = {}
        transforms[root] = np.eye(4)

        # DFS stack
        stack = [root]
        while stack:
            link = stack.pop()
            if link not in parent_map:
                continue
            for jn, j in parent_map[link]:
                child = j['child']
                T_origin = self._transform_from_origin(j['origin_xyz'], j['origin_rpy'])
                # joint motion
                qval = q_map.get(jn, 0.0)
                if j['type'] == 'revolute' or j['type'] == 'continuous':
                    # rotation about axis
                    ux, uy, uz = j['axis']
                    theta = qval
                    c = np.cos(theta); s = np.sin(theta)
                    U = np.array([[c + ux*ux*(1-c), ux*uy*(1-c)-uz*s, ux*uz*(1-c)+uy*s],
                                  [uy*ux*(1-c)+uz*s, c+uy*uy*(1-c), uy*uz*(1-c)-ux*s],
                                  [uz*ux*(1-c)-uy*s, uz*uy*(1-c)+ux*s, c+uz*uz*(1-c)]])
                    T_joint = np.eye(4)
                    T_joint[0:3,0:3] = U
                elif j['type'] == 'prismatic':
                    d = q_map.get(jn, 0.0)
                    T_joint = np.eye(4)
                    T_joint[0:3,3] = j['axis'] * d
                else:
                    T_joint = np.eye(4)

                T_child = transforms[link].dot(T_origin).dot(T_joint)
                transforms[child] = T_child
                stack.append(child)

        return transforms

    def compute_theta_from_model(self, q=None, sensor_frame='delto_base_link', include_prefixes=('F', 'delto')):
        """Compute 10-vector theta as the equivalent inertial parameters of the tool
        expressed in the sensor_frame using current joint configuration `q`.

        If `include_prefixes` is provided, only links whose names start with any
        of those prefixes are included (useful to include only gripper links).
        """
        # If pinocchio available, use it for FK; otherwise use URDF-only FK
        if pin is not None and self.model is not None and self.data is not None:
            if q is None:
                q = self.current_q

            # run pinocchio kinematics
            try:
                pin.forwardKinematics(self.model, self.data, q)
                pin.updateFramePlacements(self.model, self.data)
            except Exception:
                try:
                    pin.forwardKinematics(self.model, self.data, q, np.zeros(self.model.nv), np.zeros(self.model.nv))
                    pin.updateFramePlacements(self.model, self.data)
                except Exception:
                    return self.theta

            # sensor frame pose in world
            try:
                sensor_id = self.model.getFrameId(sensor_frame)
            except Exception:
                sensor_id = None
                for i, f in enumerate(self.model.frames):
                    if f.name == sensor_frame:
                        sensor_id = i
                        break
            if sensor_id is None:
                return self.theta

            T_sensor = self.data.oMf[sensor_id]
            R_sensor = T_sensor.rotation
            t_sensor = T_sensor.translation

            m_sum = 0.0
            p_sum = np.zeros(3)
            I_sum = np.zeros((3, 3))

            for lname, inv in self.link_inertials.items():
                if include_prefixes is not None and not any(lname.startswith(pref) for pref in include_prefixes):
                    continue
                # find frame id for this link
                try:
                    fid = self.model.getFrameId(lname)
                except Exception:
                    continue
                T_link = self.data.oMf[fid]
                R_link = T_link.rotation
                t_link = T_link.translation

                # link COM in world: R_link * com_link + t_link
                com_link = inv['com']
                world_com = R_link.dot(com_link) + t_link

                # vector from sensor origin to link COM in sensor frame
                r_sensor = R_sensor.T.dot(world_com - t_sensor)

                m = float(inv['mass'])
                I_link = inv['I']

                # rotate inertia to sensor frame: R_ls = R_sensor.T * R_link
                R_ls = R_sensor.T.dot(R_link)
                I_rot = R_ls.dot(I_link).dot(R_ls.T)

                # parallel axis: I_sensor = I_rot + m*(||r||^2 I - r r^T)
                r = r_sensor
                I_pa = I_rot + m * ((np.dot(r, r) * np.eye(3)) - np.outer(r, r))

                m_sum += m
                p_sum += m * r
                I_sum += I_pa

        else:
            # URDF-only FK fallback: use parsed URDF kinematics and joint name->value map
            q_map = {}
            if isinstance(q, dict):
                q_map = q
            else:
                q_map = getattr(self, 'last_joint_positions', {}) or {}

            transforms = self._forward_kinematics_urdf(q_map)
            if sensor_frame not in transforms:
                # cannot compute
                return self.theta

            T_sensor = transforms[sensor_frame]
            R_sensor = T_sensor[0:3, 0:3]
            t_sensor = T_sensor[0:3, 3]

            m_sum = 0.0
            p_sum = np.zeros(3)
            I_sum = np.zeros((3, 3))

            for lname, inv in self.link_inertials.items():
                if include_prefixes is not None and not any(lname.startswith(pref) for pref in include_prefixes):
                    continue
                if lname not in transforms:
                    continue
                T_link = transforms[lname]
                R_link = T_link[0:3, 0:3]
                t_link = T_link[0:3, 3]

                com_link = inv['com']
                world_com = R_link.dot(com_link) + t_link

                r_sensor = R_sensor.T.dot(world_com - t_sensor)

                m = float(inv['mass'])
                I_link = inv['I']

                R_ls = R_sensor.T.dot(R_link)
                I_rot = R_ls.dot(I_link).dot(R_ls.T)
                r = r_sensor
                I_pa = I_rot + m * ((np.dot(r, r) * np.eye(3)) - np.outer(r, r))

                m_sum += m
                p_sum += m * r
                I_sum += I_pa

        if m_sum == 0:
            return self.theta

        theta = np.zeros(10)
        theta[0] = m_sum
        theta[1:4] = p_sum
        theta[4:10] = np.array([I_sum[0, 0], I_sum[1, 1], I_sum[2, 2], I_sum[0, 1], I_sum[0, 2], I_sum[1, 2]])
        self.theta = theta
        return theta


class JointStateKalman:
    """Vectorized Kalman filter estimating q, qdot, qddot per joint.

    State per joint: [q, qdot, qddot]. Measurement: [q_meas, qdot_meas].
    Uses constant-acceleration discrete model (A from paper).
    """
    def __init__(self, nq, dt=0.01, sigma_jerk=1e-3, R_pos=1e-6, R_vel=1e-6):
        self.nq = nq
        self.dt = dt
        # big state size
        self.nx = 3 * nq
        # build A block for single joint
        a = np.array([[1.0, dt, 0.5 * dt * dt], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])
        # build full A as kron(I_nq, a)
        self.A = np.kron(np.eye(nq), a)
        # process noise: assume jerk noise sigma_jerk^2 affecting third derivative
        # discrete covariance per joint (approx)
        q11 = (dt ** 5) / 20.0 * sigma_jerk
        q12 = (dt ** 4) / 8.0 * sigma_jerk
        q13 = (dt ** 3) / 6.0 * sigma_jerk
        q22 = (dt ** 3) / 3.0 * sigma_jerk
        q23 = (dt ** 2) / 2.0 * sigma_jerk
        q33 = dt * sigma_jerk
        Qjoint = np.array([[q11, q12, q13], [q12, q22, q23], [q13, q23, q33]])
        self.Q = np.kron(np.eye(nq), Qjoint)

        # measurement matrix C maps state to [q, qdot] measurements
        Csingle = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        self.C = np.kron(np.eye(nq), Csingle)

        # measurement noise
        Rsingle = np.diag([R_pos, R_vel])
        self.R = np.kron(np.eye(nq), Rsingle)

        # state and covariance
        self.x = np.zeros(self.nx)
        self.P = np.eye(self.nx) * 1e-3

    def predict(self):
        self.x = self.A.dot(self.x)
        self.P = self.A.dot(self.P).dot(self.A.T) + self.Q

    def update(self, q_meas, qdot_meas):
        z = np.zeros(2 * self.nq)
        npos = min(len(q_meas), self.nq)
        z[0::2][:npos] = q_meas[:npos]
        nvel = min(len(qdot_meas), self.nq)
        z[1::2][:nvel] = qdot_meas[:nvel]

        # innovation
        y = z - self.C.dot(self.x)
        S = self.C.dot(self.P).dot(self.C.T) + self.R
        K = self.P.dot(self.C.T).dot(np.linalg.inv(S))
        self.x = self.x + K.dot(y)
        self.P = (np.eye(self.nx) - K.dot(self.C)).dot(self.P)

    def set_dt(self, dt):
        # for simplicity, not updating Q/A dynamically here
        self.dt = dt


class BiasKalman:
    """Kalman filter estimating bias and bias drift for 6-axis wrench sensor.

    State x = [b (6), b_dot (6)] (12x1). Observation y = D_i theta - W_meas = b + noise.
    """
    def __init__(self, dt=0.01, sigma_drift=1e-6, R_wrench=None):
        self.dt = dt
        self.n = 6
        self.x = np.zeros(2 * self.n)
        # A = [[I, dt*I],[0,I]]
        A = np.zeros((2 * self.n, 2 * self.n))
        A[0:6, 0:6] = np.eye(6)
        A[0:6, 6:12] = dt * np.eye(6)
        A[6:12, 6:12] = np.eye(6)
        self.A = A
        # process noise Q
        Qc = (sigma_drift) * np.eye(6)
        Q = np.zeros((12, 12))
        Q[0:6, 0:6] = (dt ** 3) / 3.0 * Qc
        Q[0:6, 6:12] = (dt ** 2) / 2.0 * Qc
        Q[6:12, 0:6] = (dt ** 2) / 2.0 * Qc
        Q[6:12, 6:12] = dt * Qc
        self.Q = Q

        # measurement matrix C maps x to bias b (6)
        C = np.zeros((6, 12))
        C[:, 0:6] = np.eye(6)
        self.C = C

        if R_wrench is None:
            self.R = np.eye(6) * 1e-4
        else:
            self.R = R_wrench

        self.P = np.eye(12) * 1e-3

    def predict(self):
        self.x = self.A.dot(self.x)
        self.P = self.A.dot(self.P).dot(self.A.T) + self.Q

    def update(self, y):
        # y is 6x1 measurement: predicted_wrench - measured_wrench
        y = np.asarray(y).reshape(6,)
        S = self.C.dot(self.P).dot(self.C.T) + self.R
        K = self.P.dot(self.C.T).dot(np.linalg.inv(S))
        self.x = self.x + K.dot(y - self.C.dot(self.x))
        self.P = (np.eye(12) - K.dot(self.C)).dot(self.P)

    def get_bias(self):
        return self.x[0:6]

