using GeometricAI
using .GeometricAI.GeometricNeuralNetwork
using .GeometricAI.GeometricBackprop
using .GeometricAI.GeometricOptimizers
using Plots
using LinearAlgebra
using Random
using Statistics

# Set random seed for reproducibility
Random.seed!(42)

# Create a synthetic rotation task
function create_rotation_dataset(n_samples, angle)
    dim = 3
    data = [vector(normalize(randn(dim))) for _ in 1:n_samples]
    
    # Create rotation matrix
    rotation_matrix = [
        cos(angle) -sin(angle) 0;
        sin(angle) cos(angle) 0;
        0 0 1
    ]
    
    targets = [vector(rotation_matrix * v.components[2:dim+1]) for v in data]
    
    return data, targets
end

# Create dataset
n_samples = 100
θ = π/4  # 45-degree rotation
train_data, train_targets = create_rotation_dataset(n_samples, θ)

# Create model
dim = 3
model = [
    ManifoldLinearLayer(dim, dim),
    GeometricReLU(),
    ManifoldLinearLayer(dim, dim)
]

# Test multiple optimizers
function test_optimizer(name, optimizer_constructor, epochs=100)
    println("\nTesting $name optimizer...")
    
    # Reset model
    model = [
        ManifoldLinearLayer(dim, dim),
        GeometricReLU(),
        ManifoldLinearLayer(dim, dim)
    ]
    
    # Create optimizer
    optimizer = optimizer_constructor()
    
    # Register parameters
    for (i, layer) in enumerate(model)
        if isa(layer, ManifoldLinearLayer)
		GeometricOptimizers.register_parameters!(optimizer, layer, "layer_$i")
        end
    end
    
    # Train with optimizer
    losses = GeometricOptimizers.train_with_optimizer!(model, optimizer, train_data, train_targets, epochs)   
 
    # Test accuracy
    function test_accuracy(model, test_data, test_targets)
        total_error = 0.0
        for (input, target) in zip(test_data, test_targets)
            output = input
            for layer in model
                output = forward(layer, output)
            end
            
            # Compute Euclidean distance between output and target
            output_vec = output.components[2:dim+1]
            target_vec = target.components[2:dim+1]
            error = norm(output_vec - target_vec)
            total_error += error
        end
        
        return total_error / length(test_data)
    end
    
    accuracy = test_accuracy(model, train_data, train_targets)
    println("Final average error: $accuracy")
    
    return losses, accuracy
end

# Test SGD
sgd_losses, sgd_accuracy = test_optimizer("SGD", 
    () -> RiemannianSGD(0.001))

# Test Adam
adam_losses, adam_accuracy = test_optimizer("Adam", 
    () -> RiemannianAdam(0.001))

# Test Geodesic SGD
geo_sgd_losses, geo_sgd_accuracy = test_optimizer("Geodesic SGD", 
    () -> GeodesicSGD(0.01, line_search=true))

# Plot loss comparison
plt = plot(
    1:length(sgd_losses), sgd_losses,
    label="Riemannian SGD",
    linewidth=2,
    xlabel="Epoch",
    ylabel="Loss",
    title="Optimizer Comparison",
    legend=:topright
)

plot!(plt,
    1:length(adam_losses), adam_losses,
    label="Riemannian Adam",
    linewidth=2
)

plot!(plt,
    1:length(geo_sgd_losses), geo_sgd_losses,
    label="Geodesic SGD",
    linewidth=2
)

display(plt)

# Compare metrics
println("\nOptimizer Comparison:")
println("Riemannian SGD - Final Loss: $(sgd_losses[end]), Avg Error: $sgd_accuracy")
println("Riemannian Adam - Final Loss: $(adam_losses[end]), Avg Error: $adam_accuracy")
println("Geodesic SGD - Final Loss: $(geo_sgd_losses[end]), Avg Error: $geo_sgd_accuracy")

# Visualize the learned transformation
function visualize_transformation(model, name)
    # Generate points on a unit sphere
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
    
    # Ground truth rotation matrix
    rotation_matrix = [
        cos(θ) -sin(θ) 0;
        sin(θ) cos(θ) 0;
        0 0 1
    ]
    
    # Generate transformed points
    transformed_points = []
    ground_truth_points = []
    
    for point in test_points
        # Network output
        output = point
        for layer in model
            output = forward(layer, output)
        end
        push!(transformed_points, output)
        
        # Ground truth
        gt_coords = rotation_matrix * point.components[2:dim+1]
        push!(ground_truth_points, vector(gt_coords))
    end
    
    # Plot
    original_coords = [p.components[2:4] for p in test_points]
    transformed_coords = [p.components[2:4] for p in transformed_points]
    gt_coords = [p.components[2:4] for p in ground_truth_points]
    
    plt = scatter(
        [p[1] for p in original_coords],
        [p[2] for p in original_coords],
        [p[3] for p in original_coords],
        label="Original",
        marker=:circle,
        markersize=3,
        xlabel="X", ylabel="Y", zlabel="Z",
        title="$name Transformation"
    )
    
    scatter!(plt,
        [p[1] for p in transformed_coords],
        [p[2] for p in transformed_coords],
        [p[3] for p in transformed_coords],
        label="Network Output",
        marker=:star,
        markersize=3
    )
    
    scatter!(plt,
        [p[1] for p in gt_coords],
        [p[2] for p in gt_coords],
        [p[3] for p in gt_coords],
        label="Ground Truth",
        marker=:diamond,
        markersize=3
    )
    
    display(plt)
end

# Choose the best optimizer's model to visualize
best_optimizer = "Riemannian Adam"
visualize_transformation(model, best_optimizer)
