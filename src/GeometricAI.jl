# Update the main GeometricAI.jl file to include proper exports:

module GeometricAI
# Core geometric algebra functionality
include("core.jl")

# Generic functions unified across submodules. Each submodule adds methods to
# these (via `import ..GeometricAI: ...`), so `using GeometricAI` exposes one
# `geodesic` / `distance` / `forward` / `backward` that dispatches on type.
"""
    geodesic(g1::LieGroup, g2::LieGroup, t)     -> LieGroup element
    geodesic(M::StatisticalManifold, p1, p2, t) -> Multivector

The point a fraction `t ∈ [0,1]` of the way along the shortest-path geodesic from the
first argument (`t = 0`) to the second (`t = 1`). On SO(3)/SE(3) this is slerp/sclerp;
on a [`StatisticalManifold`](@ref) it is `expₚ₁(t · logₚ₁(p2))`.

# Example
```julia
R1 = exp(so3([0.2,-0.1,0.3])); R2 = exp(so3([-0.15,0.25,0.1]))
geodesic(R1, R2, 0.5)   # midpoint rotation
```
"""
function geodesic end

"""
    distance(g1::SO3, g2::SO3)               -> Float64
    distance(g1::SE3, g2::SE3)               -> Float64
    distance(M::StatisticalManifold, p1, p2) -> Float64

Geodesic (shortest-path) distance. On SO(3)/SE(3) it is the bi-invariant distance
`‖log(g1·g2⁻¹)‖`; on a [`StatisticalManifold`](@ref) it is the metric length of the
log-map tangent between the two points. It is zero iff the arguments coincide, and
is symmetric.
"""
function distance end
function forward end
function backward end

# Include submodules in the correct dependency order
include("visualization/GeometricVisualization.jl")
include("manifolds/ManifoldLearning.jl")
include("manifolds/GeometricManifolds.jl")
include("manifolds/LieGroups.jl")
include("neural/GeometricNeuralNetwork.jl")
include("neural/GeometricBackprop.jl")
include("neural/GeometricOptimizers.jl")
include("neural/GeometricClifford.jl")
include("neural/RiemannianOptimization.jl")

# Core geometric-algebra names are exported from core.jl itself. Here we export
# the unified generics and re-export the most common top-level entry points.
# Submodules (LieGroups, GeometricManifolds, ...) are reachable as
# GeometricAI.LieGroups etc.; they are intentionally NOT re-exported here.
export geodesic, distance, forward, backward

using .ManifoldLearning: embed_intrinsic, isomap, diffusion_map, pca_embed
export embed_intrinsic, isomap, diffusion_map, pca_embed
using .RiemannianOptimization: riemannian_minimize, optimize_hyperplane_normal
export riemannian_minimize, optimize_hyperplane_normal
using .GeometricClifford: GeometricProductLayer, fit!, gp_mse_loss
export GeometricProductLayer, fit!, gp_mse_loss

end # module
