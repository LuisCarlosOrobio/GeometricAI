# Update the main GeometricAI.jl file to include proper exports:

module GeometricAI
# Core geometric algebra functionality
include("core.jl")

# Generic functions unified across submodules. Each submodule adds methods to
# these (via `import ..GeometricAI: ...`), so `using GeometricAI` exposes one
# `geodesic` / `distance` / `forward` / `backward` that dispatches on type.
function geodesic end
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
