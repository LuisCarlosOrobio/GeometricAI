using GeometricAI
using .GeometricAI.GeometricNeuralNetwork
using .GeometricAI.GeometricBackprop
using Plots
using LinearAlgebra
using Random

# Set random seed for reproducibility
Random.seed!(42)

# Create a simple geometric neural network
println("Creating geometric neural network with backpropagation...")

# Network architecture
dim = 3
model = [
    ManifoldLinearLayer(dim, dim),
    GeometricReLU(),
    ManifoldLinearLayer(dim, dim)
]

# Create synthetic training data
n_samples = 50
train_data = [vector(randn(dim)) for _ in 1:n_samples]  # Fixed: _ instead of *

# Create simple targets (e.g., rotating the vectors)
θ = π/4
rotation_matrix = [cos(θ) -sin(θ) 0; sin(θ) cos(θ) 0; 0 0 1]
train_targets = [vector(rotation_matrix * v.components[2:dim+1]) for v in train_data]

# Create optimizer
learning_rate = 0.001  # Reduced learning rate for stability
optimizer = ManifoldSGD(learning_rate)

# Register parameters
for (i, layer) in enumerate(model)
    if isa(layer, ManifoldLinearLayer)
        register_parameters!(optimizer, layer, "layer_$i")
    end
end

# Train the network
println("\nTraining geometric neural network...")
train!(model, optimizer, train_data, train_targets, 100)

# Test the trained network
println("\nTesting trained network...")
test_input = vector([1.0, 0.0, 0.0])

# Define a function to encapsulate the forward pass
function test_network(model, input)
    current_output = input
    for layer in model
        current_output = forward(layer, current_output)
    end
    return current_output
end

# Run the test
network_output = test_network(model, test_input)

println("Input: ", test_input)
println("Expected output: ", vector(rotation_matrix * test_input.components[2:dim+1]))
println("Network output: ", network_output)
# Visualize training progress
println("\nVisualizing network performance...")

# Generate test points on a unit sphere
n_test = 100
test_points = []
for i in 1:n_test
    θ_test = 2π * i / n_test
    φ_test = π * i / n_test
    x = sin(φ_test) * cos(θ_test)
    y = sin(φ_test) * sin(θ_test)
    z = cos(φ_test)
    push!(test_points, vector([x, y, z]))
end

# Transform through the network
transformed_points = []
for point in test_points
    output = point
    for layer in model
        output = forward(layer, output)
    end
    push!(transformed_points, output)
end

# Plot original and transformed points
original_coords = [p.components[2:4] for p in test_points]
transformed_coords = [p.components[2:4] for p in transformed_points]

plt = scatter(
    [p[1] for p in original_coords],
    [p[2] for p in original_coords],
    [p[3] for p in original_coords],
    label="Original",
    marker=:circle,
    markersize=3,
    xlabel="X", ylabel="Y", zlabel="Z",
    title="Geometric Neural Network Transformation"
)

scatter!(plt,
    [p[1] for p in transformed_coords],
    [p[2] for p in transformed_coords],
    [p[3] for p in transformed_coords],
    label="Transformed",
    marker=:star,
    markersize=3
)

display(plt)

# Plot loss curve
println("\nTraining another network to show loss curve...")
model2 = [
    ManifoldLinearLayer(dim, dim),
    GeometricReLU(),
    ManifoldLinearLayer(dim, dim)
]

optimizer2 = ManifoldSGD(learning_rate)
for (i, layer) in enumerate(model2)
    if isa(layer, ManifoldLinearLayer)
        register_parameters!(optimizer2, layer, "layer_$i")
    end
end

# Track losses during training
losses = []
epochs = 200

for epoch in 1:epochs
    total_loss = 0.0
    
    for (input, target) in zip(train_data, train_targets)
        # Forward pass
        x = input
        for layer in model2
            x = forward(layer, x)
        end
        
        # Compute loss
        loss, _ = geometric_mse_loss(x, target)  # Fixed: _ instead of *
        total_loss += loss
    end
    
    push!(losses, total_loss)
    
    # Perform one training step
    train!(model2, optimizer2, train_data, train_targets, 1)
end

# Plot loss curve
plt_loss = plot(
    1:epochs,
    losses,
    xlabel="Epoch",
    ylabel="Loss",
    title="Training Loss Curve",
    label="Geometric MSE Loss",
    linewidth=2
)
display(plt_loss)
