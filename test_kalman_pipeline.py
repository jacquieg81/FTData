import numpy as np
from enhanced import ExtrinsicDexterityController, build_D_i, spatial_inertia_from_theta, pin

# Simple non-ROS test: instantiate controller, compute D_i, feed synthetic wrench

URDF = 'delto_gripper_3f.urdf'

if __name__ == '__main__':
    c = ExtrinsicDexterityController(URDF)
    # print pinocchio status
    try:
        print('pin variable in enhanced:', 'available' if pin is not None else 'None')
        if c.model is not None:
            print('model.nq=', getattr(c.model, 'nq', None), 'model.nv=', getattr(c.model, 'nv', None))
    except Exception:
        pass
    # compute theta using model or URDF-FK fallback
    theta = c.compute_theta_from_model()
    print('theta:', theta)

    # If build_D_i is available (Pinocchio), compute real D, otherwise use zero D
    D = None
    if c.model is not None and pin is not None:
        # Use a small nonzero synthetic state so D_i exercises the Pinocchio path.
        # With all-zero q/dq/ddq the numeric dynamics terms collapse to zero.
        q = np.linspace(0.01, 0.12, c.model.nq)
        dq = np.linspace(0.02, 0.24, c.model.nv)
        ddq = np.linspace(-0.03, 0.03, c.model.nv)
        try:
            frame_id = c.model.getFrameId('delto_base_link')
            D = build_D_i(c.model, c.data, frame_id, q=q, dq=dq, ddq=ddq)
            print('D_i shape:', D.shape)
            print('D_i:\n', D)
        except Exception as e:
            print('Failed to build D_i with pinocchio:', e)

    if D is None:
        # fallback D: numeric gravity-based columns using URDF-only FK
        try:
            q_map = getattr(c, 'last_joint_positions', {}) or {}
            transforms = c._forward_kinematics_urdf(q_map)
            if 'delto_base_link' in transforms:
                T_sensor = transforms['delto_base_link']
                R_sensor = T_sensor[0:3, 0:3]
                # gravity in world frame (m/s^2)
                g_world = np.array([0.0, 0.0, -9.81])
                # linear acceleration at sensor origin due to gravity (expressed in sensor frame)
                a_lin = R_sensor.T.dot(g_world)
                a_vec = np.hstack((np.zeros(3,), a_lin))
                D = np.zeros((6, 10))
                for j in range(10):
                    theta_j = np.zeros(10)
                    theta_j[j] = 1.0
                    S = spatial_inertia_from_theta(theta_j)
                    D[:, j] = S.dot(a_vec)
                print('Built fallback D_i from URDF + gravity')
            else:
                D = np.zeros((6, 10))
        except Exception as e:
            print('Failed to build URDF fallback D_i:', e)
            D = np.zeros((6, 10))

    # compute predicted wrench using theta
    if theta is None:
        print('theta not available in controller')
        exit(1)

    W_pred = D.dot(theta)
    print('Predicted wrench from D*theta:', W_pred)

    # simulate measured wrench as predicted + small noise + bias
    true_bias = np.array([0.05, -0.02, 0.01, 0.005, -0.003, 0.002])
    measured = W_pred + true_bias + np.random.normal(scale=1e-4, size=6)
    print('Measured wrench (sim):', measured)

    # run bias KF one step: predict then update with y = D*theta - measured
    c.bias_kf.predict()
    # use measured - predicted so the KF estimates the additive bias
    y = measured - D.dot(theta)
    c.bias_kf.update(y)
    print('Estimated bias after one update:', c.bias_kf.get_bias())

    # demonstrate joint KF with dummy measurements
    if c.joint_kf is not None:
        n = getattr(c.joint_kf, 'nq', None) or getattr(c.joint_kf, 'n', None) or 0
        q_meas = np.zeros(n)
        qdot_meas = np.zeros(n)
        c.joint_kf.predict()
        c.joint_kf.update(q_meas, qdot_meas)
        print('Joint KF state (first joint):', c.joint_kf.x[:3])
    else:
        print('Joint KF not instantiated (model.nq may be 0)')
