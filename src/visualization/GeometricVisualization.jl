# Basic visualization module for GeometricAI
module GeometricVisualization

using ..GeometricAI
using Plots
using LinearAlgebra

# Visualize a multivector as geometric objects
"""
    visualize_multivector(mv::Multivector{N}; title="Multivector Visualization")

Plot a multivector's grade structure (scalar / vector / bivector / … components)
with Plots.jl. Returns the plot object.
"""
function visualize_multivector(mv::Multivector{N}; title="Multivector Visualization") where N
    if N != 3
        error("Visualization currently only supports 3D multivectors")
    end

    # Extract components
    scalar_comp = mv.components[1]
    vector_comp = mv.components[2:4]
    bivector_comp = mv.components[5:7]
    trivector_comp = mv.components[8]

    # Create the plot
    plt = plot(
        xlabel="X", ylabel="Y", zlabel="Z",
        title=title,
        aspect_ratio=:equal,
        legend=:topright,
        camera=(45, 30),
        projection=:perspective
    )

    # Plot vector component
    if any(!isapprox(v, 0, atol=1e-10) for v in vector_comp)
        quiver!(plt, [0], [0], [0], 
                quiver=([vector_comp[1]], [vector_comp[2]], [vector_comp[3]]),
                color=:red, linewidth=3, label="Vector")
    end

    # Plot bivector component as oriented planes
    if any(!isapprox(b, 0, atol=1e-10) for b in bivector_comp)
        # e23 component - plane perpendicular to x-axis
        if !isapprox(bivector_comp[1], 0, atol=1e-10)
            plot_plane!(plt, [1, 0, 0], bivector_comp[1], :blue, "Bivector e23")
        end

        # e31 component - plane perpendicular to y-axis
        if !isapprox(bivector_comp[2], 0, atol=1e-10)
            plot_plane!(plt, [0, 1, 0], bivector_comp[2], :green, "Bivector e31")
        end

        # e12 component - plane perpendicular to z-axis
        if !isapprox(bivector_comp[3], 0, atol=1e-10)
            plot_plane!(plt, [0, 0, 1], bivector_comp[3], :orange, "Bivector e12")
        end
    end

    # Add scalar component as text
    if !isapprox(scalar_comp, 0, atol=1e-10)
        annotate!(plt, 0, 0, 0, text("Scalar: $scalar_comp", :black, 10))
    end

    # Add trivector component as text
    if !isapprox(trivector_comp, 0, atol=1e-10)
        annotate!(plt, 0, 0, 1, text("Trivector: $trivector_comp", :purple, 10))
    end

    return plt
end

# Helper function to plot an oriented plane
function plot_plane!(plt, normal, scale, color, label)
    # Create two perpendicular vectors in the plane
    v1 = normalize(cross(normal, [0, 0, 1]))
    if norm(v1) < 1e-10
        v1 = normalize(cross(normal, [0, 1, 0]))
    end
    v2 = normalize(cross(normal, v1))

    # Scale by the magnitude of the bivector component
    v1 *= abs(scale) * 0.5
    v2 *= abs(scale) * 0.5

    # Create plane vertices
    vertices = [
        v1 + v2,
        v1 - v2,
        -v1 - v2,
        -v1 + v2,
        v1 + v2  # Close the loop
    ]

    # Plot the plane
    xs = [v[1] for v in vertices]
    ys = [v[2] for v in vertices]
    zs = [v[3] for v in vertices]

    plot!(plt, xs, ys, zs, 
          color=color, alpha=0.3, fillalpha=0.2,
          seriestype=:path3d,
          label=label * (scale > 0 ? " +" : " -"))
end

# Visualize transformation of a vector by a rotor (simplified for 2D/3D plotting)
"""
    visualize_rotation(v::Multivector{3}, rotor::Multivector{3})

Plot the action of a `rotor` on a vector `v` in Cl(3,0) — the original and rotated
vectors — with Plots.jl. Returns the plot object.
"""
function visualize_rotation(v::Multivector{3}, rotor::Multivector{3})
    # Apply rotation: v' = R v ~R
    rotated_v = geometric_product(geometric_product(rotor, v), reverse(rotor))

    # Extract vector components
    v_comp = v.components[2:4]
    rotated_comp = rotated_v.components[2:4]

    plt = plot(
        xlabel="X", ylabel="Y", zlabel="Z",
        title="Rotation Visualization",
        aspect_ratio=:equal,
        legend=:topright,
        camera=(45, 30),
        projection=:perspective
    )

    # Original vector
    quiver!(plt, [0], [0], [0], 
            quiver=([v_comp[1]], [v_comp[2]], [v_comp[3]]),
            color=:red, linewidth=3, label="Original")

    # Rotated vector
    quiver!(plt, [0], [0], [0], 
            quiver=([rotated_comp[1]], [rotated_comp[2]], [rotated_comp[3]]),
            color=:blue, linewidth=3, label="Rotated")

    return plt
end

# Export functions
export visualize_multivector, visualize_rotation

end # module
