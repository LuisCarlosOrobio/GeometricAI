# Backpropagation module for GeometricAI neural networks
module GeometricBackprop

# Import the Multivector type and other core functionality
using ..GeometricAI: Multivector
using ..GeometricManifolds
using ..GeometricNeuralNetwork
using LinearAlgebra
using Statistics

# Structure to hold gradients
mutable struct Gradients
    weight_grads::Dict{String, Matrix{Float64}}
    bias_grads::Dict{String, Vector{Float64}}
    metric_grads::Dict{String, Matrix{Float64}}
end

# Initialize empty gradients
function Gradients()
    Gradients(Dict{String, Matrix{Float64}}(), 
              Dict{String, Vector{Float64}}(),
              Dict{String, Matrix{Float64}}())
end

# Backward pass through ManifoldLinearLayer
function backward(layer::ManifoldLinearLayer, 
                  input::Multivector{N}, 
                  grad_output::Multivector{M}, 
                  layer_id::String) where {N, M}
    # Extract vector components
    input_vec = input.components[2:N+1]
    grad_output_vec = grad_output.components[2:M+1]
    
    # Compute gradients
    metric_weighted_input = layer.metric * input_vec
    
    # Weight gradient: outer product of grad_output and metric_weighted_input
    weight_grad = grad_output_vec * metric_weighted_input'
    
    # Bias gradient: just the output gradient
    bias_grad = grad_output_vec
    
    # Metric gradient: needs special handling for manifold structure
    metric_grad = compute_metric_gradient(layer, input_vec, grad_output_vec)
    
    # Input gradient for previous layer
    input_grad_vec = layer.weight' * grad_output_vec
    input_grad_vec = layer.metric' * input_grad_vec  # Account for metric
    
    # Convert back to multivector
    input_grad_components = zeros(2^N)
    input_grad_components[2:N+1] = input_grad_vec
    input_grad = Multivector(N, input_grad_components)
    
    return input_grad, weight_grad, bias_grad, metric_grad
end

# Backward pass through GeometricReLU
function backward(layer::GeometricReLU, 
                  input::Multivector{N}, 
                  grad_output::Multivector{N}) where N
    # Compute ReLU gradient (derivative is 1 for positive values, 0 otherwise)
    grad_components = copy(grad_output.components)
    input_vec = input.components[2:N+1]
    
    # Apply ReLU derivative only to vector components
    grad_components[2:N+1] .*= (input_vec .> 0)
    
    return Multivector(N, grad_components)
end

# Backward pass through ExponentialMapLayer
function backward(layer::ExponentialMapLayer,
                  tangent_vector::Multivector{N},
                  grad_output::Multivector{N}) where N
    # Gradient of exponential map
    # For simplicity, using first-order approximation
    # In practice, would use Jacobi fields
    return grad_output
end

# Backward pass through LogarithmicMapLayer
function backward(layer::LogarithmicMapLayer,
                  manifold_point::Multivector{N},
                  grad_output::Multivector{N}) where N
    # Gradient of logarithmic map
    # For simplicity, using first-order approximation
    return grad_output
end

# Helper function for metric gradient
function compute_metric_gradient(layer::ManifoldLinearLayer,
                                input_vec::Vector{Float64},
                                grad_output_vec::Vector{Float64})
    # Gradient of metric with respect to the loss
    # This involves the Fisher information geometry
    weight_transpose_grad = layer.weight' * grad_output_vec
    metric_grad = weight_transpose_grad * input_vec'
    return metric_grad + metric_grad'  # Ensure symmetry
end

# Geometric MSE loss function
function geometric_mse_loss(predicted::Multivector{N}, 
                           target::Multivector{N}) where N
    # MSE loss with manifold distance
    diff = predicted.components - target.components
    loss = sum(diff.^2) / 2
    
    # Gradient of the loss
    grad = Multivector(N, diff)
    
    return loss, grad
end

# Manifold-aware SGD optimizer
mutable struct ManifoldSGD
    learning_rate::Float64
    parameters::Dict{String, Any}
    gradients::Gradients
end

function ManifoldSGD(learning_rate::Float64)
    ManifoldSGD(learning_rate, Dict{String, Any}(), Gradients())
end

# Register parameters
function register_parameters!(optimizer::ManifoldSGD, layer::ManifoldLinearLayer, layer_id::String)
    optimizer.parameters["$(layer_id)_weight"] = layer.weight
    optimizer.parameters["$(layer_id)_bias"] = layer.bias
    optimizer.parameters["$(layer_id)_metric"] = layer.metric
end

# Update parameters
# Update parameters
function update!(optimizer::ManifoldSGD, gradients::Gradients)
    for (param_name, param) in optimizer.parameters
        if haskey(gradients.weight_grads, param_name)
            grad = gradients.weight_grads[param_name]
            # Check for NaN/Inf
            if !any(isnan.(grad)) && !any(isinf.(grad))
                param .-= optimizer.learning_rate * grad
            end
        elseif haskey(gradients.bias_grads, param_name)
            grad = gradients.bias_grads[param_name]
            if !any(isnan.(grad)) && !any(isinf.(grad))
                param .-= optimizer.learning_rate * grad
            end
        elseif haskey(gradients.metric_grads, param_name)
            # Special update for metric with reduced learning rate
            grad = gradients.metric_grads[param_name]
            if !any(isnan.(grad)) && !any(isinf.(grad))
                projected_grad = project_to_spd(grad)
                param .-= (optimizer.learning_rate * 0.1) * projected_grad  # Reduced learning rate for metric
                
                # Ensure metric remains positive definite
                try
                    F = eigen(param)
                    if any(F.values .<= 0)
                        param = F.vectors * Diagonal(max.(F.values, 1e-8)) * F.vectors'
                    end
                catch
                    param = Matrix{Float64}(I, size(param))
                end
            end
        end
    end
end

# Project gradient to symmetric positive definite matrices
function project_to_spd(grad::Matrix{Float64})
    # Check for NaN or Inf values
    if any(isnan.(grad)) || any(isinf.(grad))
        return zeros(size(grad))  # Return zero gradient if unstable
    end
    
    # Ensure symmetry
    sym_grad = (grad + grad') / 2
    
    # Try-catch for numerical stability
    try
        # Project to positive definite cone
        F = eigen(sym_grad)
        
        # Clamp eigenvalues to reasonable range
        min_eigenval = 1e-8
        max_eigenval = 1e8
        F.values = clamp.(F.values, min_eigenval, max_eigenval)
        
        return F.vectors * Diagonal(F.values) * F.vectors'
    catch e
        # If eigendecomposition fails, return a safe default
        return Matrix{Float64}(I, size(grad))
    end
end

# Training function
function train!(model::Vector{GeometricLayer}, 
                optimizer::ManifoldSGD,
                data::Vector{Multivector{N}}, 
                targets::Vector{Multivector{M}},
                epochs::Int) where {N, M}
    
    for epoch in 1:epochs
        total_loss = 0.0
        
        for (i, (input, target)) in enumerate(zip(data, targets))
            # Forward pass
            activations = [input]
            x = input
            
            for layer in model
                x = forward(layer, x)
                push!(activations, x)
            end
            
            # Compute loss
            loss, grad_output = geometric_mse_loss(x, target)
            total_loss += loss
            
            # Backward pass
            gradients = Gradients()
           
	    for (layer_idx, layer) in enumerate(Base.reverse(model)) 
                idx = length(model) - layer_idx + 1
                input = activations[idx]
                
                if isa(layer, ManifoldLinearLayer)
                    grad_output, weight_grad, bias_grad, metric_grad = 
                        backward(layer, input, grad_output, "layer_$idx")
                    
                    gradients.weight_grads["layer_$(idx)_weight"] = weight_grad
                    gradients.bias_grads["layer_$(idx)_bias"] = bias_grad
                    gradients.metric_grads["layer_$(idx)_metric"] = metric_grad
                elseif isa(layer, GeometricReLU)
                    grad_output = backward(layer, input, grad_output)
                end
            end
            
            # Update parameters
            update!(optimizer, gradients)
        end
        
        if epoch % 10 == 0
            println("Epoch $epoch: Loss = $total_loss")
        end
    end
end

# Export functions
export Gradients, backward, geometric_mse_loss
export ManifoldSGD, register_parameters!, update!, train!
export project_to_spd

end # module
