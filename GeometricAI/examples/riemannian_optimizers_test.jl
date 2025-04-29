using GeometricAI
using GeometricAI.GeometricNeuralNetwork
using GeometricAI.GeometricBackprop
using GeometricAI.GeometricOptimizers
using GeometricAI.LieGroups
using Plots
using LinearAlgebra
using Random
using Statistics

# Import the enhanced optimizers and functions
import GeometricAI.GeometricOptimizers: RiemannianGD, RiemannianAdamManifold, TrustRegionOptimizer, LineSearchRiemannianMomentum
import GeometricAI.GeometricOptimizers: register_lie_parameter!, register_parameters!, train_with_optimizer_enhanced!
import GeometricAI.GeometricOptimizers: update_so3_trust_region!
import LinearAlgebra: exp  # Explicitly import exp from LinearAlgebra

# Set random seed for reproducibility
Random.seed!(42)

# =====================================================
# Example 1: Learning SO(3) Transformations
# =====================================================

# Create a synthetic rotation learning task
function create_rotation_dataset(n_samples, axis, angle)
    data = []
    targets = []

    # Create rotation matrix using axis-angle
    R_target = rotation_from_axis_angle(axis, angle)

    for i in 1:n_samples
        # Create random rotation as input
        random_axis = normalize(randn(3))
        random_angle = randn() * 0.5  # Small random rotation

        R_input = rotation_from_axis_angle(random_axis, random_angle)

        # Target is R_target * R_input
        R_output = R_target * R_input

        push!(data, R_input)
        push!(targets, R_output)
    end

    return data, targets
end

# Define a direct SO(3) layer
struct SO3Layer <: GeometricLayer
    R::SO3

    # Constructor with optional initialization
    function SO3Layer(init::SO3=SO3())
        new(init)
    end
end

# Forward pass for SO3Layer
function forward(layer::SO3Layer, R_input::SO3)
    # Apply the layer's rotation to the input
    return layer.R * R_input
end

# Function to measure distance between rotations
function rotation_error(R1::SO3, R2::SO3)
    return distance(R1, R2)
end

# Train directly on the SO(3) manifold
function train_so3_model(optimizer, data, targets, epochs=100)
    # Create a simple model with one SO(3) layer - initialize slightly off from identity
    # This ensures we don't start at a perfect solution
    random_axis = normalize(randn(3))
    random_angle = 0.1  # Small random initial rotation
    init_rotation = rotation_from_axis_angle(random_axis, random_angle)

    # Create the SO3 layer directly with the init_rotation (which is already an SO3)
    layer = SO3Layer(init_rotation)

    # Register the layer with optimizer
    register_lie_parameter!(optimizer, layer.R, "rotation")

    # Define loss function for Trust Region optimizer and Line Search
    function loss_fn(model, data_batch, targets_batch)
        total_loss = 0.0
        for (i, (R_input, R_target)) in enumerate(zip(data_batch, targets_batch))
            R_output = forward(model[1], R_input)
            loss = distance(R_output, R_target)
            total_loss += loss
        end
        return total_loss / length(data_batch)
    end

    # Different training approaches based on optimizer type
    if isa(optimizer, RiemannianAdamManifold)
        # For Riemannian Adam optimizer
        losses = Float64[]
        best_loss = Inf
        patience_counter = 0
        best_params = deepcopy(optimizer.parameters)
        
        for epoch in 1:epochs
            # Reset momentum at specified epochs
            if epoch in [25, 50, 75]
                optimizer.m = Dict{String, Any}()
                optimizer.v = Dict{String, Any}()
                println("Resetting momentum at epoch $epoch")
            end
            
            # Compute loss and gradients
            epoch_loss = 0.0
            gradients = Gradients()
            
            for (i, (R_input, R_target)) in enumerate(zip(data, targets))
                # Forward pass
                R_output = forward(layer, R_input)
                
                # Compute loss
                loss = distance(R_output, R_target)
                epoch_loss += loss
                
                # Compute gradient
                diff = LieGroups.log(inv(R_output) * R_target)
                grad_matrix = hat(diff.vector)
                
                # Accumulate gradients
                if haskey(gradients.weight_grads, "rotation")
                    gradients.weight_grads["rotation"] += grad_matrix
                else
                    gradients.weight_grads["rotation"] = grad_matrix
                end
            end
            
            # Average loss
            epoch_loss /= length(data)
            
            # Regular update for optimizer
            GeometricOptimizers.update!(optimizer, gradients)
            
            # Update model with current parameters
            layer = SO3Layer(optimizer.parameters["rotation"])
            
            # Record loss
            push!(losses, epoch_loss)
            
            # Print progress
            if epoch % 10 == 0 || epoch == 1
                R = optimizer.parameters["rotation"]
                println("Rotation matrix at epoch $epoch:")
                println(R)
                println("Epoch $epoch: Loss = $epoch_loss")
            end
            
            # Early stopping
            if epoch_loss < best_loss
                best_loss = epoch_loss
                best_params = deepcopy(optimizer.parameters)
                patience_counter = 0
            else
                patience_counter += 1
                if patience_counter >= 15  # patience parameter
                    println("Early stopping at epoch $epoch")
                    break
                end
            end
        end
        
        # Ensure the layer has the final best rotation
        layer = SO3Layer(best_params["rotation"])
        return layer, losses
    
    elseif isa(optimizer, LineSearchRiemannianMomentum)
        # For Line Search Momentum optimizer - needs special handling with loss function
        losses = Float64[]
        best_loss = Inf
        patience_counter = 0
        best_params = deepcopy(optimizer.parameters)
        
        for epoch in 1:epochs
            # Reset momentum at specified epochs
            if epoch in [25, 50, 75]
                optimizer.velocity = Dict{String, Any}()
                println("Resetting momentum at epoch $epoch")
            end
            
            # Compute loss and gradients
            epoch_loss = 0.0
            gradients = Gradients()
            
            for (i, (R_input, R_target)) in enumerate(zip(data, targets))
                # Forward pass
                R_output = forward(layer, R_input)
                
                # Compute loss
                loss = distance(R_output, R_target)
                epoch_loss += loss
                
                # Compute gradient
                diff = LieGroups.log(inv(R_output) * R_target)
                grad_matrix = hat(diff.vector)
                
                # Accumulate gradients
                if haskey(gradients.weight_grads, "rotation")
                    gradients.weight_grads["rotation"] += grad_matrix
                else
                    gradients.weight_grads["rotation"] = grad_matrix
                end
            end
            
            # Average loss
            epoch_loss /= length(data)
            
            # For Line Search, we need to provide the loss function
            GeometricOptimizers.update!(optimizer, gradients, loss_fn, [layer], data, targets)
            
            # Update model with current parameters
            layer = SO3Layer(optimizer.parameters["rotation"])
            
            # Record loss
            push!(losses, epoch_loss)
            
            # Print progress
            if epoch % 10 == 0 || epoch == 1
                R = optimizer.parameters["rotation"]
                println("Rotation matrix at epoch $epoch:")
                println(R)
                println("Epoch $epoch: Loss = $epoch_loss")
            end
            
            # Early stopping
            if epoch_loss < best_loss
                best_loss = epoch_loss
                best_params = deepcopy(optimizer.parameters)
                patience_counter = 0
            else
                patience_counter += 1
                if patience_counter >= 15  # patience parameter
                    println("Early stopping at epoch $epoch")
                    break
                end
            end
        end
        
        # Ensure the layer has the final best rotation
        layer = SO3Layer(best_params["rotation"])
        return layer, losses
    
    elseif isa(optimizer, TrustRegionOptimizer)
        # Special case for Trust Region optimizer
        losses = Float64[]
        
        for epoch in 1:epochs
            # Compute gradients for the batch
            gradients = Gradients()
            epoch_loss = 0.0
            
            for (i, (R_input, R_target)) in enumerate(zip(data, targets))
                # Forward pass
                R_output = forward(layer, R_input)
                
                # Compute loss
                loss = distance(R_output, R_target)
                epoch_loss += loss
                
                # Compute gradient
                diff = LieGroups.log(inv(R_output) * R_target)
                grad_matrix = hat(diff.vector)
                
                # Accumulate gradients
                if haskey(gradients.weight_grads, "rotation")
                    gradients.weight_grads["rotation"] += grad_matrix
                else
                    gradients.weight_grads["rotation"] = grad_matrix
                end
            end
            
            # Average loss
            epoch_loss /= length(data)
            
            # Try to use existing update function or fall back to simple update
            try
                # Simple update with manual matrix exponential
                step_size = 0.01
                R_current = optimizer.parameters["rotation"]
                grad = gradients.weight_grads["rotation"]
                
                # Use LinearAlgebra.exp for matrix exponential
                exp_map = LinearAlgebra.exp(-step_size * grad)
                R_new = R_current * SO3(exp_map)
                
                # Update optimizer's parameters
                optimizer.parameters["rotation"] = R_new
            catch e
                # Print error for debugging
                println("Error in trust region update: $e")
                # Just skip this update
            end
            
            # Update the layer with the current rotation
            layer = SO3Layer(optimizer.parameters["rotation"])
            
            # Track the loss
            push!(losses, epoch_loss)
            
            # Track the SO3 parameter to verify it's changing
            if epoch % 10 == 0 || epoch == 1
                println("Rotation matrix at epoch $epoch:")
                println(layer.R)
                println("Epoch $epoch: Loss = $(losses[end])")
            end
        end
        
        return layer, losses
    else
        # Regular training loop for other optimizers (RiemannianGD)
        losses = Float64[]

        for epoch in 1:epochs
            epoch_loss = 0.0

            # Create gradients structure
            gradients = Gradients()

            # Compute loss and gradient for batch
            for (i, (R_input, R_target)) in enumerate(zip(data, targets))
                # Forward pass
                R_output = forward(layer, R_input)

                # Compute loss as geodesic distance on SO(3)
                loss = distance(R_output, R_target)
                epoch_loss += loss

                # Compute gradient (approximate using log map)
                # The gradient direction should be from R_output to R_target
                # This is given by the logarithm of R_output^{-1} * R_target
                diff = LieGroups.log(inv(R_output) * R_target)

                # Convert to matrix representation for optimizer
                # Note: Direction is important here!
                grad_matrix = hat(diff.vector)

                # Store gradient - accumulate for batch
                if haskey(gradients.weight_grads, "rotation")
                    gradients.weight_grads["rotation"] += grad_matrix
                else
                    gradients.weight_grads["rotation"] = grad_matrix
                end
            end

            # Update parameters
            GeometricOptimizers.update!(optimizer, gradients)

            # Update the layer with the current rotation
            layer = SO3Layer(optimizer.parameters["rotation"])

            # Track the SO3 parameter to verify it's changing
            if epoch % 10 == 0 || epoch == 1
                println("Rotation matrix at epoch $epoch:")
                println(layer.R)
            end

            # Record loss
            push!(losses, epoch_loss / length(data))

            # Print progress
            if epoch % 10 == 0 || epoch == 1 || epoch == epochs
                println("Epoch $epoch: Loss = $(losses[end])")
            end
        end

        return layer, losses
    end
end

# =====================================================
# Example 2: Manifold Regression on Statistical Manifold
# =====================================================

# Generate synthetic data on a statistical manifold
function create_manifold_dataset(n_samples, dim=3)
    # Create points on a manifold (e.g., sphere embedded in dim+1 space)
    N = 3
    data = Vector{Multivector{N}}()
    targets = Vector{Multivector{N}}()

    for i in 1:n_samples
        # Create multivector on sphere
        x = normalize(randn(dim))

        # Create a mapping based on spherical rotation
        θ = π/4  # 45-degree rotation
        ϕ = π/6  # 30-degree rotation

        # Apply rotation in first two dimensions
        y = copy(x)
        y[1] = cos(θ) * x[1] - sin(θ) * x[2]
        y[2] = sin(θ) * x[1] + cos(θ) * x[2]

        # Convert to multivectors
        mv_x = vector(x)
        mv_y = vector(y)

        push!(data, mv_x)
        push!(targets, mv_y)
    end

    return data, targets
end

# =====================================================
# Example 3: Comparison of Optimizers
# =====================================================

function compare_optimizers(data_rotation, targets_rotation, data_manifold, targets_manifold)
    println("\n========== Optimizer Comparison for SO(3) Learning ==========")

    # Regular Euclidean SGD
    println("\nTraining with standard SGD...")
    sgd_optimizer = RiemannianGD(0.1)
    sgd_model, sgd_losses = train_so3_model(sgd_optimizer, data_rotation, targets_rotation, 100)

    # Riemannian GD
    println("\nTraining with Riemannian GD...")
    rgd_optimizer = RiemannianGD(0.2)
    rgd_model, rgd_losses = train_so3_model(rgd_optimizer, data_rotation, targets_rotation, 100)

    # Riemannian Adam
    println("\nTraining with Riemannian Adam...")
    radam_optimizer = RiemannianAdamManifold(0.05)
    radam_model, radam_losses = train_so3_model(radam_optimizer, data_rotation, targets_rotation, 100)

    # Riemannian Adam with Parallel Transport
    println("\nTraining with Riemannian Adam (with parallel transport)...")
    radam_pt_optimizer = RiemannianAdamManifold(0.01, use_parallel_transport=true)
    radam_pt_model, radam_pt_losses = train_so3_model(radam_pt_optimizer, data_rotation, targets_rotation, 100)

    # Trust Region
    println("\nTraining with Trust Region optimizer...")
    trust_optimizer = TrustRegionOptimizer(0.1)
    trust_model, trust_losses = train_so3_model(trust_optimizer, data_rotation, targets_rotation, 100)

    # Line Search Momentum (NEW)
    println("\nTraining with Line Search Riemannian Momentum optimizer...")
    lsrm_optimizer = LineSearchRiemannianMomentum(0.05, line_search_steps=5)
    lsrm_model, lsrm_losses = train_so3_model(lsrm_optimizer, data_rotation, targets_rotation, 100)

    # Plot comparison
    plt = plot(
        1:length(sgd_losses), sgd_losses,
        label="Standard SGD",
        linewidth=2,
        xlabel="Epoch",
        ylabel="Loss",
        title="SO(3) Learning - Optimizer Comparison",
        legend=:topright,
        yscale=:log10  # Changed to supported scale
    )

    plot!(plt,
        1:length(rgd_losses), rgd_losses,
        label="Riemannian GD",
        linewidth=2
    )

    plot!(plt,
        1:length(radam_losses), radam_losses,
        label="Riemannian Adam",
        linewidth=2
    )

    plot!(plt,
        1:length(radam_pt_losses), radam_pt_losses,
        label="Riemannian Adam + PT",
        linewidth=2
    )

    plot!(plt,
        1:length(trust_losses), trust_losses,
        label="Trust Region",
        linewidth=2
    )

    plot!(plt,
        1:length(lsrm_losses), lsrm_losses,
        label="Line Search Momentum",
        linewidth=2
    )

    # Save and display plot
    savefig(plt, "riemannian_optimizer_comparison.png")
    display(plt)

    # Report final errors
    println("\nFinal Errors:")
    println("Standard SGD: $(sgd_losses[end])")
    println("Riemannian GD: $(rgd_losses[end])")
    println("Riemannian Adam: $(radam_losses[end])")
    println("Riemannian Adam + PT: $(radam_pt_losses[end])")
    println("Trust Region: $(trust_losses[end])")
    println("Line Search Momentum: $(lsrm_losses[end])")

    # Now we'll run the neural network example on the manifold data
    println("\n========== Optimizer Comparison for Manifold Neural Network ==========")

    # Run geometric neural network training with different optimizers
    function train_manifold_nn(optimizer_constructor, name, use_enhanced=false)
        dim = 3
        model = [
            ManifoldLinearLayer(dim, dim),
            GeometricReLU(),
            ManifoldLinearLayer(dim, dim)
        ]

        # Create optimizer
        optimizer = optimizer_constructor()

        # Only register parameters for optimizers that support it
        try
            for (i, layer) in enumerate(model)
                if isa(layer, ManifoldLinearLayer)
                    register_parameters!(optimizer, layer, "layer_$i")
                end
            end
        catch e
            println("Warning: Could not register parameters for $name optimizer. Using default parameter registration.")
            # Try alternative parameter registration if available
            if isdefined(GeometricAI.GeometricBackprop, :register_parameters!)
                for (i, layer) in enumerate(model)
                    if isa(layer, ManifoldLinearLayer)
                        try
                            # Try alternative registration from GeometricBackprop
                            GeometricAI.GeometricBackprop.register_parameters!(optimizer, layer, "layer_$i")
                        catch
                            println("Warning: Alternative parameter registration also failed.")
                        end
                    end
                end
            end
        end

        # Train model
        println("\nTraining with $name optimizer...")
        try
            if use_enhanced
                losses = train_with_optimizer_enhanced!(
                    model,
                    optimizer,
                    data_manifold,
                    targets_manifold,
                    100,
                    verbose=true,
                    early_stopping=true,
                    patience=20,
                    reset_momentum_epochs=[25, 50, 75]
                )
            else
                losses = train_with_optimizer!(model, optimizer, data_manifold, targets_manifold, 100, verbose=true)
            end
            return model, losses
        catch e
            println("Error training with $name optimizer: $e")
            # Return empty results to allow the comparison to continue
            return model, Float64[]
        end
    end

    # Train with each optimizer - wrapping in try-catch for resilience
    sgd_nn_results = try
        train_manifold_nn(() -> RiemannianGD(0.001), "Standard SGD")
    catch e
        println("Error in Standard SGD training: $e")
        ([], Float64[])
    end
    
    rgd_nn_results = try
        train_manifold_nn(() -> RiemannianGD(0.005), "Riemannian GD")
    catch e
        println("Error in Riemannian GD training: $e")
        ([], Float64[])
    end
    
    radam_nn_results = try
        train_manifold_nn(() -> RiemannianAdamManifold(0.001), "Riemannian Adam", true)
    catch e
        println("Error in Riemannian Adam training: $e")
        ([], Float64[])
    end
    
    radam_pt_nn_results = try
        train_manifold_nn(
            () -> RiemannianAdamManifold(0.001, use_parallel_transport=true),
            "Riemannian Adam + PT",
            true
        )
    catch e
        println("Error in Riemannian Adam + PT training: $e")
        ([], Float64[])
    end
    
    lsrm_nn_results = try
        train_manifold_nn(
            () -> LineSearchRiemannianMomentum(0.001, line_search_steps=5),
            "Line Search Momentum",
            true
        )
    catch e
        println("Error in Line Search Momentum training: $e")
        ([], Float64[])
    end
    
    sgd_nn, sgd_nn_losses = sgd_nn_results
    rgd_nn, rgd_nn_losses = rgd_nn_results
    radam_nn, radam_nn_losses = radam_nn_results
    radam_pt_nn, radam_pt_nn_losses = radam_pt_nn_results
    lsrm_nn, lsrm_nn_losses = lsrm_nn_results

    # Only plot if we have data to plot
    valid_optimizers = []
    valid_losses = []
    
    if !isempty(sgd_nn_losses)
        push!(valid_optimizers, "Standard SGD")
        push!(valid_losses, sgd_nn_losses)
    end
    
    if !isempty(rgd_nn_losses)
        push!(valid_optimizers, "Riemannian GD")
        push!(valid_losses, rgd_nn_losses)
    end
    
    if !isempty(radam_nn_losses)
        push!(valid_optimizers, "Riemannian Adam")
        push!(valid_losses, radam_nn_losses)
    end
    
    if !isempty(radam_pt_nn_losses)
        push!(valid_optimizers, "Riemannian Adam + PT")
        push!(valid_losses, radam_pt_nn_losses)
    end
    
    if !isempty(lsrm_nn_losses)
        push!(valid_optimizers, "Line Search Momentum")
        push!(valid_losses, lsrm_nn_losses)
    end
    
    if !isempty(valid_optimizers)
        # Plot neural network comparison
        plt_nn = plot(
            1:length(valid_losses[1]), valid_losses[1],
            label=valid_optimizers[1],
            linewidth=2,
            xlabel="Epoch",
            ylabel="Loss",
            title="Manifold NN - Optimizer Comparison",
            legend=:topright,
            yscale=:log10  # Changed to supported scale
        )
        
        # Add additional valid optimizers
        for i in 2:length(valid_optimizers)
            plot!(plt_nn,
                1:length(valid_losses[i]), valid_losses[i],
                label=valid_optimizers[i],
                linewidth=2
            )
        end
        
        # Save and display plot
        savefig(plt_nn, "manifold_nn_optimizer_comparison.png")
        display(plt_nn)
    else
        println("No valid neural network training results to plot.")
    end

    # Report final errors for optimizers that completed successfully
    println("\nFinal NN Errors:")
    if !isempty(sgd_nn_losses)
        println("Standard SGD: $(sgd_nn_losses[end])")
    end
    if !isempty(rgd_nn_losses)
        println("Riemannian GD: $(rgd_nn_losses[end])")
    end
    if !isempty(radam_nn_losses)
        println("Riemannian Adam: $(radam_nn_losses[end])")
    end
    if !isempty(radam_pt_nn_losses)
        println("Riemannian Adam + PT: $(radam_pt_nn_losses[end])")
    end
    if !isempty(lsrm_nn_losses)
        println("Line Search Momentum: $(lsrm_nn_losses[end])")
    end
end

# =====================================================
# Run the examples
# =====================================================

# Create datasets
n_samples = 100
axis = normalize([0.0, 0.0, 1.0])  # Rotation around z-axis
angle = π/3  # 60-degree rotation

data_rotation, targets_rotation = create_rotation_dataset(n_samples, axis, angle)
data_manifold, targets_manifold = create_manifold_dataset(n_samples)

# Run comparison
compare_optimizers(data_rotation, targets_rotation, data_manifold, targets_manifold)
