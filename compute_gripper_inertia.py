import numpy as np
import pinocchio as pin
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

urdf_path = "delto_gripper_3f.urdf"

# 1. Load the model with a Free-Flyer joint injected at the base link
# This breaks the root-lock and allows the entire robot to move freely.
root_joint = pin.JointModelFreeFlyer()
model = pin.buildModelFromUrdf(urdf_path, root_joint)
data = model.createData()

# 2. Build your configuration vector q
# Because of the free-flyer, model.nq is now larger:
# q[0:3]   -> Base Position Vector [X, Y, Z]
# q[3:7]   -> Base Orientation Quaternion [X, Y, Z, W]
# q[7:]    -> Your original finger joint positions
q = pin.neutral(model)

# ------------------------------------------------------------------------------
# 3. SPECIFY YOUR ROBOT'S POSITION AND ROTATION IN SPACE
# ------------------------------------------------------------------------------
# Define where you want the base link to be (e.g., X=0.5m, Y=0.2m, Z=0.3m)
target_position = np.array([0.5, 0.2, 0.3])

# Define how you want the base link to rotate (e.g., 90 degrees around X-axis)
target_rotation_matrix = pin.utils.rotate('y', np.pi / 2) @ pin.utils.rotate('x', np.pi / 2) 
target_quaternion = pin.Quaternion(target_rotation_matrix)

# Assign these directly into the moving base slots of the q vector
q[0:3] = target_position
q[3] = target_quaternion.x
q[4] = target_quaternion.y
q[5] = target_quaternion.z
q[6] = target_quaternion.w

# If you want to articulate the fingers while the robot is moved, change these:
# q[7:] = np.array([joint1_pos, joint2_pos, ...])

# ------------------------------------------------------------------------------
# 4. COMPUTE KINEMATICS & COMPOSITE INERTIA
# ------------------------------------------------------------------------------
# Pinocchio natively handles the moving base. Running forward kinematics now 
# cascades the global position and rotation down to every dependent finger link.
pin.forwardKinematics(model, data, q)
pin.updateFramePlacements(model, data)
pin.crba(model, data, q) 

# Extract the new composite spatial inertia matrix of the shifted robot
base_joint_id = 1  # Index 1 is now our moving Free-Flyer root joint
total_inertia_spatial = data.Ycrb[base_joint_id]

print(f"Total Combined Mass: {total_inertia_spatial.mass:.4f} kg")
print(f"Global Composite CoM Position: {total_inertia_spatial.lever.flatten()} (meters)")

# ------------------------------------------------------------------------------
# 5. 3D VISUALIZATION (Updated for Global Space)
# ------------------------------------------------------------------------------
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')
axis_length = 0.02
g_constant = 9.81
gravity_scale = 0.05

for i in range(model.njoints):
    # Skip the imaginary universe joint (0)
    if i == 0: continue
    
    joint_position = data.oMi[i].translation
    joint_rotation = data.oMi[i].rotation
    x0, y0, z0 = joint_position

    # Draw Kinematic Link to Parent
    parent_id = model.parents[i]
    if parent_id > 0: # Ensure we don't draw a line back to the static universe origin
        parent_position = data.oMi[parent_id].translation
        ax.plot([parent_position[0], x0], [parent_position[1], y0], [parent_position[2], z0], 
                color='gray', linestyle='--', linewidth=1.2)

    # Draw Coordinate Frames (XYZ -> RGB)
    x_axis, y_axis, z_axis = joint_rotation[:, 0], joint_rotation[:, 1], joint_rotation[:, 2]
    ax.scatter(x0, y0, z0, color='black', s=20, zorder=5)
    ax.text(x0, y0, z0, f"  {model.names[i]}", fontsize=8, color='black')
    ax.quiver(x0, y0, z0, x_axis, x_axis, x_axis, length=axis_length, color='r', normalize=True, linewidth=1.2)
    ax.quiver(x0, y0, z0, y_axis, y_axis, y_axis, length=axis_length, color='g', normalize=True, linewidth=1.2)
    ax.quiver(x0, y0, z0, z_axis, z_axis, z_axis, length=axis_length, color='b', normalize=True, linewidth=1.2)

    # Compute and Draw Gravity Force at Link CoM
    link_inertia = model.inertias[i]
    if link_inertia.mass > 0.001:
        world_com = data.oMi[i].act(link_inertia.lever)
        cx, cy, cz = world_com
        arrow_len = link_inertia.mass * g_constant * gravity_scale
        ax.scatter(cx, cy, cz, color='m', marker='o', s=25, zorder=6)
        ax.quiver(cx, cy, cz, 0, 0, -1, length=arrow_len, color='orange', linewidth=1.8, arrow_length_ratio=0.3)

# Center the plot bounds around where we moved the robot
ax.set_xlabel('X Axis (m)')
ax.set_ylabel('Y Axis (m)')
ax.set_zlabel('Z Axis (m)')
ax.set_xlim([target_position[0] - 0.15, target_position[0] + 0.15])
ax.set_ylim([target_position[1] - 0.15, target_position[1] + 0.15])
ax.set_zlim([target_position[2] - 0.10, target_position[2] + 0.20])
ax.set_title('Robot Floating in 3D Space (Free-Flyer Joint)')

plt.show()

# ==============================================================================
# APPENDIX: Compute and Print Gravitational Wrench at the Base Link
# Append this directly to the bottom of your existing script
# ==============================================================================

# 1. Compute the generalized gravity force vector
# This calculates forces and torques acting on all degrees of freedom (including the free-flyer base)
tau_gravity = pin.computeGeneralizedGravity(model, data, q)

# 2. Extract the base link wrench from the top of the vector
# For a Free-Flyer model, the first 6 elements of the velocity-space vector represent:
# [Linear Force X, Y, Z,  Angular Torque X, Y, Z]
base_wrench = tau_gravity[0:6]

# Split into force and torque components for readable output
base_force = base_wrench[0:3]
base_torque = base_wrench[3:6]

# 3. Print out the results formatted cleanly
print("\n" + "="*60)
print(f" GRAVITATIONAL WRENCH AT THE BASE LINK ORIGIN ({model.names[1]})")
print("="*60)
print(f"Linear Force Vector (Newtons):")
print(f"  X: {base_force[0]:10.4f} N")
print(f"  Y: {base_force[1]:10.4f} N")
print(f"  Z: {base_force[2]:10.4f} N")
print(f"  Total Force Magnitude: {np.linalg.norm(base_force):.4f} N")

print("\nAngular Torque Vector / Moment (Newton-meters):")
print(f"  X: {base_torque[0]:10.4f} Nm")
print(f"  Y: {base_torque[1]:10.4f} Nm")
print(f"  Z: {base_torque[2]:10.4f} Nm")
print(f"  Total Torque Magnitude: {np.linalg.norm(base_torque):.4f} Nm")
print("="*60)

