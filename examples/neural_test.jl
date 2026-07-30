using GeometricAI
using .GeometricAI.GeometricNeuralNetwork
using .GeometricAI.GeometricManifolds
using Plots
using LinearAlgebra

# Test manifold-aware neural network
println("Testing Geometric Neural Network layers...")

# Create some test data
dim = 3
n_points = 20
input_data = [vector(randn(dim)) for _ in 1:n_points]

# Test ManifoldLinearLayer
println("\n1. Testing ManifoldLinearLayer")
linear_layer = ManifoldLinearLayer(dim, dim)
output = forward(linear_layer, input_data[1])
println("Input: ", input_data[1])
println("Output: ", output)

# Test GeometricReLU
println("\n2. Testing GeometricReLU")
relu_layer = GeometricReLU()
relu_output = forward(relu_layer, output)
println("ReLU output: ", relu_output)

# Test ExponentialMapLayer
println("\n3. Testing Exponential Map Layer")
base_point = vector(ones(dim))
exp_layer = ExponentialMapLayer(base_point)
tangent_vector = vector(randn(dim) * 0.1)
manifold_point = forward(exp_layer, tangent_vector)
println("Base point: ", base_point)
println("Tangent vector: ", tangent_vector)
println("Mapped to manifold: ", manifold_point)

# Test LogarithmicMapLayer
println("\n4. Testing Logarithmic Map Layer")
log_layer = LogarithmicMapLayer(base_point)
recovered_tangent = forward(log_layer, manifold_point)
println("Recovered tangent vector: ", recovered_tangent)

# Test GeometricAttentionLayer
println("\n5. Testing Geometric Attention Layer")
attention_layer = GeometricAttentionLayer(dim, 1)
attention_output = forward(attention_layer, input_data[1:5])
println("Attention input length: ", length(input_data[1:5]))
println("Attention output length: ", length(attention_output))

# Visualize the transformation
println("\n6. Visualizing geometric transformation")
data_matrix = zeros(n_points, dim)
for i in 1:n_points
    data_matrix[i, :] = input_data[i].components[2:dim+1]
end

transformed_data = zeros(n_points, dim)
for i in 1:n_points
    output = forward(linear_layer, input_data[i])
    transformed_data[i, :] = output.components[2:dim+1]
end

plt = scatter(data_matrix[:, 1], data_matrix[:, 2], data_matrix[:, 3],
             label="Original", marker=:circle,
             xlabel="X", ylabel="Y", zlabel="Z",
             title="Geometric Neural Network Transformation")
             
scatter!(plt, transformed_data[:, 1], transformed_data[:, 2], transformed_data[:, 3],
         label="Transformed", marker=:star)
display(plt)

# Test a simple neural network pipeline
println("\n7. Testing neural network pipeline")
function geometric_network(x::Multivector{3})
    x = forward(linear_layer, x)
    x = forward(relu_layer, x)
    x = forward(linear_layer, x)
    return x
end

pipeline_output = [geometric_network(input_data[i]) for i in 1:n_points]
println("Pipeline processed ", n_points, " points successfully")
