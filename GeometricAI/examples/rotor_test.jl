using GeometricAI
using .GeometricAI.LieGroups
using LinearAlgebra
println("=== Testing Rotor Representation ===")
# Test case 1: 90° rotation around Z axis
println("\nTest Case 1: 90° rotation around Z axis")
R_z90 = GeometricAI.LieGroups.rotation_from_axis_angle([0.0, 0.0, 1.0], π/2)
println("R_z90 = \n$(R_z90.matrix)")
# Expected matrix for 90° rotation around z-axis
R_z90_expected = [0.0 -1.0 0.0; 1.0 0.0 0.0; 0.0 0.0 1.0]
error_z90 = norm(R_z90.matrix - R_z90_expected)
println("Error for 90° Z rotation: $error_z90")
# Convert to quaternion and back (line 14)
quat_z90 = GeometricAI.LieGroups.quaternion_from_rotation(R_z90)
println("Quaternion for 90° Z rotation: $quat_z90")
R_z90_from_quat = GeometricAI.LieGroups.rotation_from_quaternion([-quat_z90[1], -quat_z90[2], -quat_z90[3], quat_z90[4]])
error_z90_quat = norm(R_z90.matrix - R_z90_from_quat.matrix)
println("Quaternion conversion error: $error_z90_quat")
# Convert to rotor and back (line 22)
rotor_z90 = GeometricAI.LieGroups.to_rotor(R_z90)
println("Rotor for 90° Z rotation: $rotor_z90")
R_z90_from_rotor = GeometricAI.LieGroups.from_rotor(rotor_z90)
error_z90_rotor = norm(R_z90.matrix - R_z90_from_rotor.matrix)
println("Rotor conversion error: $error_z90_rotor")
# Test case 2: 180° rotation around X axis
println("\nTest Case 2: 180° rotation around X axis")
R_x180 = GeometricAI.LieGroups.rotation_from_axis_angle([1.0, 0.0, 0.0], float(π))
println("R_x180 = \n$(R_x180.matrix)")
# Expected matrix
R_x180_expected = [1.0 0.0 0.0; 0.0 -1.0 0.0; 0.0 0.0 -1.0]
error_x180 = norm(R_x180.matrix - R_x180_expected)
println("Error for 180° X rotation: $error_x180")
# Convert to quaternion and back
quat_x180 = GeometricAI.LieGroups.quaternion_from_rotation(R_x180)
println("Quaternion for 180° X rotation: $quat_x180")
R_x180_from_quat = GeometricAI.LieGroups.rotation_from_quaternion(quat_x180)
error_x180_quat = norm(R_x180.matrix - R_x180_from_quat.matrix)
println("Quaternion conversion error: $error_x180_quat")
# Convert to rotor and back
rotor_x180 = GeometricAI.LieGroups.to_rotor(R_x180)
println("Rotor for 180° X rotation: $rotor_x180")
R_x180_from_rotor = GeometricAI.LieGroups.from_rotor(rotor_x180)
error_x180_rotor = norm(R_x180.matrix - R_x180_from_rotor.matrix)
println("Rotor conversion error: $error_x180_rotor")
# Fixed quaternion to rotation matrix conversion function for comparison
function quaternion_to_rotation_matrix_direct(q)
    x, y, z, w = q  # q = [x,y,z,w]
    # Direct computation using standard formula
    xx = x*x
    xy = x*y
    xz = x*z
    xw = x*w
    yy = y*y
    yz = y*z
    yw = y*w
    zz = z*z
    zw = z*w
    R = [
        1 - 2*(yy + zz)    2*(xy - zw)      2*(xz + yw);
        2*(xy + zw)        1 - 2*(xx + zz)  2*(yz - xw);
        2*(xz - yw)        2*(yz + xw)      1 - 2*(xx + yy)
    ]
    return R
end
# Test the direct quaternion conversion
println("\nTest case using direct quaternion conversion:")
R_direct = quaternion_to_rotation_matrix_direct(quat_z90)
error_direct = norm(R_z90.matrix - R_direct)
println("Direct quaternion conversion error: $error_direct")
# Print the direct conversion matrix for comparison
println("Direct conversion matrix: \n$R_direct")
println("Original matrix: \n$(R_z90.matrix)")
