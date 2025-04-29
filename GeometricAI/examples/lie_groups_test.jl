using GeometricAI
using .GeometricAI.LieGroups
using Plots
using LinearAlgebra
using StaticArrays

# Test basic SO(3) functionality
function test_so3()
    println("\n=== Testing SO(3) Operations ===")

    # Create rotations
    println("Creating rotations...")
    R_x = GeometricAI.LieGroups.rotation_from_axis_angle([1, 0, 0], π/4)  # 45° about x-axis
    R_y = GeometricAI.LieGroups.rotation_from_axis_angle([0, 1, 0], π/3)  # 60° about y-axis

    println("R_x = \n$(R_x.matrix)")
    println("R_y = \n$(R_y.matrix)")

    # Composition
    R_composition = R_x * R_y
    println("\nR_x * R_y = \n$(R_composition.matrix)")

    # Conversion to axis-angle
    axis, angle = GeometricAI.LieGroups.axis_angle_from_rotation(R_composition)
    println("\nComposed rotation as axis-angle:")
    println("Axis = $axis")
    println("Angle = $(angle * 180/π) degrees")

    # Logarithm and exponential maps
    ω = GeometricAI.LieGroups.log(R_composition)
    println("\nLog of composed rotation: $(ω.vector)")

    R_reconstructed = GeometricAI.LieGroups.exp(ω)
    println("\nExponential of log (should recover R_composition):")
    println("$(R_reconstructed.matrix)")

    # Check if reconstructed matrix equals original
    error = norm(R_composition.matrix - R_reconstructed.matrix)
    println("\nReconstruction error: $error")

    # Interpolation
    println("\nInterpolating between R_x and R_y...")
    for t in [0.0, 0.25, 0.5, 0.75, 1.0]
        R_interp = GeometricAI.LieGroups.slerp(R_x, R_y, t)
        axis_t, angle_t = GeometricAI.LieGroups.axis_angle_from_rotation(R_interp)
        println("t = $t: Angle = $(angle_t * 180/π) degrees around axis $axis_t")
    end

    # Conversion to Euler angles
    euler = GeometricAI.LieGroups.euler_zyx_from_rotation(R_composition)
    println("\nEuler angles (ZYX convention): $euler radians")
    println("                               = $(euler .* (180/π)) degrees")

    R_from_euler = GeometricAI.LieGroups.rotation_from_euler_zyx(euler[1], euler[2], euler[3])
    euler_error = norm(R_composition.matrix - R_from_euler.matrix)
    println("Euler conversion error: $euler_error")

    # Conversion to quaternion
    quat = GeometricAI.LieGroups.quaternion_from_rotation(R_composition)
    println("\nQuaternion: $quat")

    R_from_quat = GeometricAI.LieGroups.rotation_from_quaternion(quat)
    quat_error = norm(R_composition.matrix - R_from_quat.matrix)
    println("Quaternion conversion error: $quat_error")
    println("\nNote: Skipping rotor representation tests until multivector basis elements are properly defined.")
    
    # Conversion to/from rotor representation in Geometric Algebra
    println("\nTesting rotor representation...")
    rotor = GeometricAI.LieGroups.to_rotor(R_composition)
    println("Rotor representation: $rotor")

    R_from_rotor = GeometricAI.LieGroups.from_rotor(rotor)
    rotor_error = norm(R_composition.matrix - R_from_rotor.matrix)
    println("Rotor conversion error: $rotor_error")

    return R_composition  # Return for further testing
end

# Test basic SE(3) functionality
function test_se3()
    println("\n=== Testing SE(3) Operations ===")

    # Create SE(3) elements
    println("Creating rigid body transformations...")

    # Rotation + translation
    R1 = GeometricAI.LieGroups.rotation_from_axis_angle([0, 0, 1], π/4)  # 45° about z-axis
    t1 = SVector{3}(1.0, 0.0, 0.0)                # Translation along x
    g1 = GeometricAI.LieGroups.SE3(R1, t1)

    # Another transformation
    R2 = GeometricAI.LieGroups.rotation_from_axis_angle([0, 1, 0], π/6)  # 30° about y-axis
    t2 = SVector{3}(0.0, 1.0, 0.5)                # Translation along y and z
    g2 = GeometricAI.LieGroups.SE3(R2, t2)

    println("g1 rotation = \n$(g1.rotation.matrix)")
    println("g1 translation = $(g1.translation)")
    println("g2 rotation = \n$(g2.rotation.matrix)")
    println("g2 translation = $(g2.translation)")

    # Homogeneous representation
    function to_homogeneous(g::GeometricAI.LieGroups.SE3)
        H = zeros(4, 4)
        H[1:3, 1:3] = g.rotation.matrix
        H[1:3, 4] = g.translation
        H[4, 4] = 1.0
        return H
    end

    println("\nHomogeneous matrix for g1:")
    println(to_homogeneous(g1))

    # Composition
    g_composition = g1 * g2
    println("\ng1 * g2 rotation = \n$(g_composition.rotation.matrix)")
    println("g1 * g2 translation = $(g_composition.translation)")

    # Check via homogeneous matrices
    H1 = to_homogeneous(g1)
    H2 = to_homogeneous(g2)
    H_comp = H1 * H2
    println("\nComposition via homogeneous matrices:")
    println(H_comp)

    # Logarithm and exponential
    ξ = GeometricAI.LieGroups.log(g_composition)
    println("\nLog of composed transformation:")
    println("Angular component: $(ξ.angular)")
    println("Linear component: $(ξ.linear)")

    g_reconstructed = GeometricAI.LieGroups.exp(ξ)
    println("\nExponential of log (should recover g_composition):")
    println("Rotation = \n$(g_reconstructed.rotation.matrix)")
    println("Translation = $(g_reconstructed.translation)")

    # Check reconstruction error
    rotation_error = norm(g_composition.rotation.matrix - g_reconstructed.rotation.matrix)
    translation_error = norm(g_composition.translation - g_reconstructed.translation)
    println("\nReconstruction errors:")
    println("Rotation error: $rotation_error")
    println("Translation error: $translation_error")

    # Screw linear interpolation
    println("\nInterpolating between g1 and g2...")
    for t in [0.0, 0.25, 0.5, 0.75, 1.0]
        g_interp = GeometricAI.LieGroups.sclerp(g1, g2, t)
        println("t = $t: Translation = $(g_interp.translation)")
    end

    return g_composition  # Return for further testing
end

# Visualize SO(3) geodesics
function visualize_so3_geodesics()
    println("\n=== Visualizing SO(3) Geodesics ===")

    # Create two rotations
    R1 = GeometricAI.LieGroups.rotation_from_euler_zyx(0.0, 0.0, 0.0)      # Identity
    R2 = GeometricAI.LieGroups.rotation_from_euler_zyx(π/2, π/3, π/4)     # Some arbitrary rotation

    # Create a set of points to visualize
    function create_coordinate_frame()
        # Create axes of a coordinate frame
        x_axis = SVector{3}(1.0, 0.0, 0.0)
        y_axis = SVector{3}(0.0, 1.0, 0.0)
        z_axis = SVector{3}(0.0, 0.0, 1.0)

        return [x_axis, y_axis, z_axis]
    end

    # Apply rotation to a set of points
    function apply_rotation(R::GeometricAI.LieGroups.SO3, points)
        return [R.matrix * p for p in points]
    end

    # Plot the geodesic path
    n_steps = 30
    frame_points = create_coordinate_frame()

    # Colors for each axis
    colors = [:red, :green, :blue]

    # Create an animation
    anim = @animate for i in 0:n_steps
        t = i / n_steps
        R_t = GeometricAI.LieGroups.slerp(R1, R2, t)

        rotated_points = apply_rotation(R_t, frame_points)

        # Create plot
        plt = plot(
            title = "SO(3) Geodesic (t = $t)",
            xlabel = "X", ylabel = "Y", zlabel = "Z",
            xlim = (-1.5, 1.5), ylim = (-1.5, 1.5), zlim = (-1.5, 1.5),
            aspect_ratio = :equal,
            legend = false,
            size = (800, 600)
        )

        # Plot origin
        scatter!(plt, [0], [0], [0], color = :black, markersize = 5)

        # Plot coordinate frame
        for (i, p) in enumerate(rotated_points)
            plot!(plt, [0, p[1]], [0, p[2]], [0, p[3]], color = colors[i], linewidth = 3)
        end
    end

    # Save animation
    gif(anim, "so3_geodesic.gif", fps = 15)
    println("Animation saved as 'so3_geodesic.gif'")
end

# Visualize SE(3) geodesics
function visualize_se3_geodesics()
    println("\n=== Visualizing SE(3) Geodesics ===")

    # Create two transformations
    R1 = GeometricAI.LieGroups.rotation_from_euler_zyx(0.0, 0.0, 0.0)
    t1 = SVector{3}(0.0, 0.0, 0.0)
    g1 = GeometricAI.LieGroups.SE3(R1, t1)  # Identity

    R2 = GeometricAI.LieGroups.rotation_from_euler_zyx(π/2, π/3, π/4)
    t2 = SVector{3}(1.0, 1.0, 1.0)
    g2 = GeometricAI.LieGroups.SE3(R2, t2)  # Arbitrary transformation

    # Create a set of points to visualize
    function create_coordinate_frame()
        # Create axes of a coordinate frame
        x_axis = SVector{3}(1.0, 0.0, 0.0)
        y_axis = SVector{3}(0.0, 1.0, 0.0)
        z_axis = SVector{3}(0.0, 0.0, 1.0)

        return [x_axis, y_axis, z_axis]
    end

    # Apply transformation to a set of points
    function apply_transformation(g::GeometricAI.LieGroups.SE3, points)
        return [g.rotation.matrix * p + g.translation for p in points]
    end

    # Colors for each axis
    colors = [:red, :green, :blue]

    # Plot the geodesic path
    n_steps = 30
    frame_points = create_coordinate_frame()

    # Create an animation
    anim = @animate for i in 0:n_steps
        t = i / n_steps
        g_t = GeometricAI.LieGroups.sclerp(g1, g2, t)

        transformed_points = apply_transformation(g_t, frame_points)

        # Create plot
        plt = plot(
            title = "SE(3) Geodesic (t = $t)",
            xlabel = "X", ylabel = "Y", zlabel = "Z",
            xlim = (-1.5, 2.5), ylim = (-1.5, 2.5), zlim = (-1.5, 2.5),
            aspect_ratio = :equal,
            legend = false,
            size = (800, 600)
        )

        # Plot origin
        scatter!(plt, [g_t.translation[1]], [g_t.translation[2]], [g_t.translation[3]],
                color = :black, markersize = 5)

        # Plot coordinate frame
        for (i, p) in enumerate(transformed_points)
            plot!(plt, [g_t.translation[1], p[1]], [g_t.translation[2], p[2]],
                  [g_t.translation[3], p[3]], color = colors[i], linewidth = 3)
        end
    end

    # Save animation
    gif(anim, "se3_geodesic.gif", fps = 15)
    println("Animation saved as 'se3_geodesic.gif'")
end

# Test integration of velocity
function test_integration()
    println("\n=== Testing Velocity Integration ===")

    # Create initial rotation
    R0 = GeometricAI.LieGroups.SO3()  # Identity

    # Constant angular velocity (rotation around z-axis)
    ω = SVector{3}(0.0, 0.0, 1.0)  # 1 rad/s around z

    # Integrate for one full circle
    dt = 0.1  # Time step (seconds)
    total_time = 2π  # Total integration time (one full rotation)
    n_steps = ceil(Int, total_time / dt)

    # Trajectory array
    trajectory = [R0]

    # Integrate motion
    R_current = R0
    for i in 1:n_steps
        R_current = GeometricAI.LieGroups.integrate(R_current, ω, dt)
        push!(trajectory, R_current)
    end

    # Check final rotation (should be close to identity after 2π rotation)
    println("Initial rotation: \n$(R0.matrix)")
    println("Final rotation: \n$(trajectory[end].matrix)")

    error = norm(R0.matrix - trajectory[end].matrix)
    println("Error after full rotation: $error")

    # Visualize integration
    function create_arrow()
        return SVector{3}(1.0, 0.0, 0.0)  # Unit vector along x-axis
    end

    # Apply rotation
    arrow = create_arrow()
    positions = []

    for R in trajectory
        push!(positions, R.matrix * arrow)
    end

    # Plot trajectory
    plt = plot(
        title = "Integration of Angular Velocity",
        xlabel = "X", ylabel = "Y", zlabel = "Z",
        xlim = (-1.5, 1.5), ylim = (-1.5, 1.5), zlim = (-1.5, 1.5),
        aspect_ratio = :equal,
        legend = false
    )

    # Plot trajectory
    xs = [p[1] for p in positions]
    ys = [p[2] for p in positions]
    zs = [p[3] for p in positions]

    plot!(plt, xs, ys, zs, linewidth = 2, color = :blue)

    # Plot coordinate axes
    plot!(plt, [0, 1], [0, 0], [0, 0], color = :red, linewidth = 1)
    plot!(plt, [0, 0], [0, 1], [0, 0], color = :green, linewidth = 1)
    plot!(plt, [0, 0], [0, 0], [0, 1], color = :blue, linewidth = 1)

    # Show plot
    display(plt)

    # SE(3) integration test
    println("\nTesting SE(3) integration...")

    # Initial pose
    g0 = GeometricAI.LieGroups.SE3()

    # Constant twist (rotation + translation)
    ω_se3 = SVector{3}(0.0, 0.0, 1.0)  # Rotation around z-axis (1 rad/s)
    v = SVector{3}(0.5, 0.0, 0.0)     # Translation along x-axis (0.5 m/s)

    twist = GeometricAI.LieGroups.se3(ω_se3, v)

    # Integrate for one full circle
    g_trajectory = [g0]

    # Integrate motion
    g_current = g0
    for i in 1:n_steps
        g_current = GeometricAI.LieGroups.integrate(g_current, twist, dt)
        push!(g_trajectory, g_current)
    end

    # Check final pose
    println("Initial pose: Translation = $(g0.translation), Rotation = \n$(g0.rotation.matrix)")
    println("Final pose: Translation = $(g_trajectory[end].translation), Rotation = \n$(g_trajectory[end].rotation.matrix)")

    # Visualize SE(3) integration
    se3_positions = []

    for g in g_trajectory
        push!(se3_positions, g.translation)
    end

    # Plot trajectory
    plt_se3 = plot(
        title = "Integration of Twist (Screw Motion)",
        xlabel = "X", ylabel = "Y", zlabel = "Z",
        aspect_ratio = :equal,
        legend = false
    )

    # Plot trajectory
    xs = [p[1] for p in se3_positions]
    ys = [p[2] for p in se3_positions]
    zs = [p[3] for p in se3_positions]

    plot!(plt_se3, xs, ys, zs, linewidth = 2, color = :blue)

    # Show plot
    display(plt_se3)

    return trajectory, g_trajectory
end

# Run all tests
function run_all_tests()
    println("=== Running Lie Group Tests ===")

    R = test_so3()
    g = test_se3()
    visualize_so3_geodesics()
    visualize_se3_geodesics()
    trajectory, g_trajectory = test_integration()

    println("\n=== All Tests Completed ===")
    return R, g, trajectory, g_trajectory
end

# Execute tests
R, g, trajectory, g_trajectory = run_all_tests()
