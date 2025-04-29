# examples/simple_optimizer_test.jl
using GeometricAI
using GeometricAI.GeometricManifolds
using GeometricAI.LieGroups
using GeometricAI.GeometricNeuralNetwork
using GeometricAI.GeometricBackprop
using GeometricAI.GeometricOptimizers

# Create a basic test
println("Testing Riemannian GD...")
sgd_optimizer = RiemannianGD(0.01)
println("Created optimizer successfully!")
