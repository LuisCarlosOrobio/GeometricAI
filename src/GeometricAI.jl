# Update the main GeometricAI.jl file to include proper exports:

module GeometricAI
# Core geometric algebra functionality
include("core.jl")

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

# Export everything from core
export Multivector, scalar, vector
export geometric_product, wedge_product, inner_product
export reverse, grade

# Export submodules
export GeometricVisualization, GeometricManifolds
export GeometricNeuralNetwork, GeometricBackprop, GeometricOptimizers, LieGroups
export GeometricClifford, GeometricProductLayer
using .ManifoldLearning: embed_intrinsic, isomap, diffusion_map, pca_embed
export ManifoldLearning, embed_intrinsic, isomap, diffusion_map, pca_embed
using .RiemannianOptimization: riemannian_minimize, optimize_hyperplane_normal
export RiemannianOptimization, riemannian_minimize, optimize_hyperplane_normal

# Export key types from neural networks
export ManifoldLinearLayer, GeometricReLU, RiemannianBatchNorm
export ExponentialMapLayer, LogarithmicMapLayer, ParallelTransportLayer

end # module
