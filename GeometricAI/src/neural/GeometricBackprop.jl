# Enhanced Backpropagation module for GeometricAI neural networks
module GeometricBackprop

using ..GeometricAI: Multivector, grade1_indices
using ..GeometricManifolds
using ..GeometricNeuralNetwork
using LinearAlgebra
using Statistics
using Random

import ..GeometricNeuralNetwork: ManifoldLinearLayer, GeometricReLU, ExponentialMapLayer, 
                                LogarithmicMapLayer, ParallelTransportLayer, RiemannianBatchNorm,
                                GeometricLayer, forward

# Enhanced structure to hold gradients with manifold information
mutable struct RiemannianGradients
    weight_grads::Dict{String, Matrix{Float64}}
    bias_grads::Dict{String, Vector{Float64}}
    metric_grads::Dict{String, Matrix{Float64}}
    tangent_grads::Dict{String, Vector{Float64}}  # Gradients in tangent spaces
    manifold_info::Dict{String, Any}  # Store manifold-specific gradient info
    scale_grads::Dict{String, Vector{Float64}}    # For batch norm scale parameters
    shift_grads::Dict{String, Vector{Float64}}    # For batch norm shift parameters
end

# Initialize empty Riemannian gradients
function RiemannianGradients()
    RiemannianGradients(
        Dict{String, Matrix{Float64}}(), 
        Dict{String, Vector{Float64}}(),
        Dict{String, Matrix{Float64}}(),
        Dict{String, Vector{Float64}}(),
        Dict{String, Any}(),
        Dict{String, Vector{Float64}}(),
        Dict{String, Vector{Float64}}()
    )
end

# Riemannian optimizer structure
mutable struct RiemannianSGD
    learning_rate::Float64
    momentum::Float64
    weight_decay::Float64
    velocity_weights::Dict{String, Matrix{Float64}}
    velocity_biases::Dict{String, Vector{Float64}}
    velocity_metrics::Dict{String, Matrix{Float64}}
    adaptive_lr_weights::Dict{String, Float64}
    adaptive_lr_metrics::Dict{String, Float64}
end

function RiemannianSGD(learning_rate::Float64=0.01; 
                      momentum::Float64=0.9,
                      weight_decay::Float64=1e-4)
    RiemannianSGD(learning_rate, momentum, weight_decay,
                  Dict{String, Matrix{Float64}}(),
                  Dict{String, Vector{Float64}}(),
                  Dict{String, Matrix{Float64}}(),
                  Dict{String, Float64}(),
                  Dict{String, Float64}())
end

# Riemannian Adam optimizer
mutable struct RiemannianAdam
    learning_rate::Float64
    β1::Float64
    β2::Float64
    ε::Float64
    weight_decay::Float64
    m_weights::Dict{String, Matrix{Float64}}    # First moment weights
    v_weights::Dict{String, Matrix{Float64}}    # Second moment weights
    m_biases::Dict{String, Vector{Float64}}     # First moment biases
    v_biases::Dict{String, Vector{Float64}}     # Second moment biases
    m_metrics::Dict{String, Matrix{Float64}}    # First moment metrics
    v_metrics::Dict{String, Matrix{Float64}}    # Second moment metrics
    t::Int                                      # Time step
end

function RiemannianAdam(learning_rate::Float64=0.001;
                       β1::Float64=0.9,
                       β2::Float64=0.999,
                       ε::Float64=1e-8,
                       weight_decay::Float64=1e-4)
    RiemannianAdam(learning_rate, β1, β2, ε, weight_decay,
                   Dict{String, Matrix{Float64}}(),
                   Dict{String, Matrix{Float64}}(),
                   Dict{String, Vector{Float64}}(),
                   Dict{String, Vector{Float64}}(),
                   Dict{String, Matrix{Float64}}(),
                   Dict{String, Matrix{Float64}}(),
                   0)
end

# Enhanced backward pass through ManifoldLinearLayer with proper Riemannian gradients
function backward(layer::ManifoldLinearLayer, 
                  input::Multivector{N}, 
                  grad_output::Multivector{M}, 
                  layer_id::String) where {N, M}
    
    # Extract grade-1 (vector) components in the GA basis (matches forward).
    input_vec = input.components[grade1_indices(N)]
    grad_output_vec = grad_output.components[grade1_indices(M)]
    
    # Pad vectors to match layer dimensions
    if length(input_vec) < layer.input_dim
        padded_input = zeros(layer.input_dim)
        padded_input[1:length(input_vec)] = input_vec
        input_vec = padded_input
    end
    
    if length(grad_output_vec) < layer.output_dim
        padded_grad = zeros(layer.output_dim)
        padded_grad[1:length(grad_output_vec)] = grad_output_vec
        grad_output_vec = padded_grad
    end
    
    # Apply metric transformation for gradient computation
    try
        metric_sqrt = sqrt_matrix(layer.metric)
        metric_weighted_input = metric_sqrt * input_vec
        
        # Standard gradients
        weight_grad = grad_output_vec * metric_weighted_input'
        bias_grad = grad_output_vec
        
        # Enhanced metric gradient using Riemannian geometry
        metric_grad = compute_riemannian_metric_gradient(layer, input_vec, grad_output_vec)
        
        # Input gradient (pullback through metric)
        input_grad_vec = metric_sqrt' * (layer.weight' * grad_output_vec)
        
        # Convert back to multivector
        input_grad_components = zeros(2^N)
        input_grad_components[1] = grad_output.components[1]  # Preserve scalar gradient
        gidx = grade1_indices(N)
        n_fill = min(length(input_grad_vec), length(gidx))
        for k in 1:n_fill
            input_grad_components[gidx[k]] = input_grad_vec[k]
        end
        input_grad = Multivector(N, input_grad_components)
        
        return input_grad, weight_grad, bias_grad, metric_grad
        
    catch e
        # Fallback to standard computation
        weight_grad = grad_output_vec * input_vec'
        bias_grad = grad_output_vec
        metric_grad = compute_simple_metric_gradient(input_vec, grad_output_vec)
        
        input_grad_vec = layer.weight' * grad_output_vec
        input_grad_components = zeros(2^N)
        input_grad_components[1] = grad_output.components[1]
        gidx = grade1_indices(N)
        n_fill = min(length(input_grad_vec), length(gidx))
        for k in 1:n_fill
            input_grad_components[gidx[k]] = input_grad_vec[k]
        end
        input_grad = Multivector(N, input_grad_components)
        
        return input_grad, weight_grad, bias_grad, metric_grad
    end
end

# Proper Riemannian metric gradient computation
function compute_riemannian_metric_gradient(layer::ManifoldLinearLayer,
                                          input_vec::Vector{Float64},
                                          grad_output_vec::Vector{Float64})
    
    # For a Riemannian metric g, the gradient involves the derivative of:
    # f(x) = W * g^{1/2} * x + b
    # ∂f/∂g = W * (∂g^{1/2}/∂g) * x
    
    # Compute derivative of matrix square root
    metric_sqrt = sqrt_matrix(layer.metric)
    
    try
        # Compute metric inverse square root
        metric_inv_sqrt = inv(metric_sqrt)
        
        # Intermediate computation: W^T * grad_output
        weight_grad_intermediate = layer.weight' * grad_output_vec
        
        # The metric gradient using the chain rule for matrix square root
        n = size(layer.metric, 1)
        metric_grad = zeros(n, n)
        
        for i in 1:n, j in 1:n
            grad_value = 0.0
            for k in 1:min(length(weight_grad_intermediate), length(input_vec))
                grad_value += 0.5 * weight_grad_intermediate[k] * input_vec[k] * 
                             (metric_inv_sqrt[k,i] * metric_inv_sqrt[j,k] + 
                              metric_inv_sqrt[k,j] * metric_inv_sqrt[i,k])
            end
            metric_grad[i,j] = grad_value
        end
        
        # Ensure symmetry
        metric_grad = (metric_grad + metric_grad') / 2
        
        return metric_grad
        
    catch e
        # Fallback computation
        return compute_simple_metric_gradient(input_vec, grad_output_vec)
    end
end

# Fallback simple metric gradient
function compute_simple_metric_gradient(input_vec::Vector{Float64},
                                      grad_output_vec::Vector{Float64})
    n = length(input_vec)
    metric_grad = zeros(n, n)
    
    # Simple outer product-based gradient
    for i in 1:n, j in 1:n
        if i <= length(grad_output_vec) && j <= length(input_vec)
            metric_grad[i,j] = grad_output_vec[i] * input_vec[j]
        end
    end
    
    # Ensure symmetry
    return (metric_grad + metric_grad') / 2
end

# Matrix square root helper
function sqrt_matrix(A::Matrix{Float64})
    try
        F = eigen(A)
        eigenvals = max.(F.values, 1e-8)
        return F.vectors * Diagonal(sqrt.(eigenvals)) * F.vectors'
    catch
        return Matrix{Float64}(I, size(A))
    end
end

# Enhanced backward pass through ExponentialMapLayer using Jacobi fields
function backward(layer::ExponentialMapLayer,
                  tangent_vector::Multivector{N},
                  grad_output::Multivector{N}) where N
    
    if layer.manifold === nothing
        return grad_output  # Fallback
    end
    
    # Compute Jacobi field along the geodesic
    jacobi_matrix = compute_jacobi_field_differential(layer.manifold, layer.base_point, tangent_vector)
    
    # Apply the pullback: (d exp)^* grad_output
    pulled_back_grad = jacobi_matrix' * grad_output.components
    
    return Multivector(N, pulled_back_grad)
end

# Compute Jacobi field differential for exponential map
function compute_jacobi_field_differential(manifold::StatisticalManifold{N},
                                         base_point::Multivector{N},
                                         tangent_vector::Multivector{N}) where N
    
    n = length(base_point.components)
    h = 1e-6
    jacobi_matrix = zeros(n, n)
    
    for i in 1:n
        # Compute partial derivative in i-th direction
        e_i = zeros(n)
        e_i[i] = h
        
        # exp_p(v + h*e_i)
        exp_plus = exponential_map(manifold, base_point, 
                                 Multivector(N, tangent_vector.components + e_i))
        
        # exp_p(v - h*e_i) 
        exp_minus = exponential_map(manifold, base_point,
                                  Multivector(N, tangent_vector.components - e_i))
        
        # Finite difference approximation
        jacobi_matrix[:, i] = (exp_plus.components - exp_minus.components) / (2*h)
    end
    
    return jacobi_matrix
end

# Enhanced backward pass through LogarithmicMapLayer
function backward(layer::LogarithmicMapLayer,
                  manifold_point::Multivector{N},
                  grad_output::Multivector{N}) where N
    
    if layer.manifold === nothing
        return grad_output  # Fallback
    end
    
    # Compute the tangent vector from base to manifold point
    tangent_vec_components = logarithmic_map(layer.manifold, layer.base_point, manifold_point)
    tangent_vec = Multivector(N, tangent_vec_components)
    
    # Get the differential of the exponential map at this tangent vector
    jacobi_matrix = compute_jacobi_field_differential(layer.manifold, layer.base_point, tangent_vec)
    
    # The differential of log is the inverse of the differential of exp
    try
        inv_jacobi = inv(jacobi_matrix)
        pulled_back_grad = inv_jacobi' * grad_output.components
        return Multivector(N, pulled_back_grad)
    catch
        pinv_jacobi = pinv(jacobi_matrix)
        pulled_back_grad = pinv_jacobi' * grad_output.components
        return Multivector(N, pulled_back_grad)
    end
end

# Enhanced backward pass through ParallelTransportLayer
function backward(layer::ParallelTransportLayer,
                  input_vector::Multivector{N},
                  grad_output::Multivector{N}) where N
    
    if layer.manifold === nothing
        return grad_output  # Fallback
    end
    
    transport_differential = compute_parallel_transport_differential(
        layer.manifold, layer.start_point, layer.end_point, input_vector)
    
    # Apply pullback
    pulled_back_grad = transport_differential' * grad_output.components
    
    return Multivector(N, pulled_back_grad)
end

# Compute differential of parallel transport
function compute_parallel_transport_differential(manifold::StatisticalManifold{N},
                                               start_point::Multivector{N},
                                               end_point::Multivector{N},
                                               vector::Multivector{N}) where N
    
    n = length(vector.components)
    h = 1e-6
    differential_matrix = zeros(n, n)
    
    for i in 1:n
        # Perturb input vector in i-th direction
        e_i = zeros(n)
        e_i[i] = h
        
        perturbed_vector = Multivector(N, vector.components + e_i)
        
        # Parallel transport perturbed vector
        transported_plus = parallel_transport(manifold, start_point, end_point, perturbed_vector)
        
        # Parallel transport original vector
        transported_orig = parallel_transport(manifold, start_point, end_point, vector)
        
        # Finite difference
        differential_matrix[:, i] = (transported_plus.components - transported_orig.components) / h
    end
    
    return differential_matrix
end

# Enhanced backward pass through GeometricReLU
function backward(layer::GeometricReLU, 
                  input::Multivector{N}, 
                  grad_output::Multivector{N}) where N
    
    grad_components = copy(grad_output.components)

    # Recompute the same per-grade magnitudes the forward pass used, so the
    # backward derivative matches the forward's coupling_factor / negative_slope
    # scaling (the previous version applied a plain ReLU mask that ignored both).
    grade_magnitudes = Dict{Int, Float64}()
    for grade in 0:N
        gc = [input.components[i] for i in 1:length(input.components)
              if count_ones(i-1) == grade]
        grade_magnitudes[grade] = isempty(gc) ? 0.0 : sqrt(sum(abs2, gc))
    end

    for i in 1:length(grad_components)
        current_grade = count_ones(i-1)

        if current_grade ∈ layer.preserve_grades
            # Forward passes these through unchanged ⇒ derivative 1.
            continue
        end

        # coupling_factor identical to forward (depends only on current_grade)
        coupling_factor = 1.0
        for (coupled_grade, strength) in layer.grade_coupling
            if coupled_grade != current_grade && haskey(grade_magnitudes, coupled_grade)
                coupling_factor += strength * grade_magnitudes[coupled_grade]
            end
        end

        # d(out_i)/d(in_i): coupling_factor on the positive side,
        # negative_slope·coupling_factor on the negative side.
        local_deriv = input.components[i] >= 0 ? coupling_factor :
                                                 layer.negative_slope * coupling_factor
        grad_components[i] *= local_deriv
    end

    return Multivector(N, grad_components)
end

# Enhanced backward pass through RiemannianBatchNorm
function backward(layer::RiemannianBatchNorm,
                  input_batch::Vector{Multivector{N}},
                  grad_output_batch::Vector{Multivector{N}}) where N
    
    batch_size = length(input_batch)
    
    if batch_size == 1
        return grad_output_batch
    end
    
    # Extract feature matrices
    input_features = zeros(batch_size, layer.num_features)
    grad_features = zeros(batch_size, layer.num_features)
    
    for i in 1:batch_size
        vec_comp = input_batch[i].components[2:min(layer.num_features+1, length(input_batch[i].components))]
        input_features[i, 1:length(vec_comp)] = vec_comp
        
        grad_comp = grad_output_batch[i].components[2:min(layer.num_features+1, length(grad_output_batch[i].components))]
        grad_features[i, 1:length(grad_comp)] = grad_comp
    end
    
    # Compute batch normalization gradients
    if layer.training
        batch_mean = mean(input_features, dims=1)[:]
        batch_var = var(input_features, dims=1, corrected=false)[:]
    else
        batch_mean = layer.running_mean
        batch_var = layer.running_var
    end
    
    # Standard batch norm gradient computation
    grad_input_features = zeros(size(input_features))
    
    for j in 1:layer.num_features
        x_j = input_features[:, j]
        grad_y_j = grad_features[:, j]
        
        μ_j = batch_mean[j]
        σ²_j = batch_var[j] + layer.eps
        σ_j = sqrt(σ²_j)
        
        # Normalized values
        x_hat_j = (x_j .- μ_j) / σ_j
        
        # Gradients w.r.t. normalized input
        grad_x_hat_j = grad_y_j
        
        # Gradients w.r.t. variance
        grad_var_j = sum(grad_x_hat_j .* (x_j .- μ_j)) * (-0.5) * σ²_j^(-1.5)
        
        # Gradients w.r.t. mean
        grad_mean_j = sum(grad_x_hat_j) * (-1/σ_j) + grad_var_j * sum(-2 * (x_j .- μ_j)) / batch_size
        
        # Gradients w.r.t. input
        grad_input_features[:, j] = (grad_x_hat_j / σ_j) + 
                                   (grad_var_j * 2 * (x_j .- μ_j) / batch_size) + 
                                   (grad_mean_j / batch_size)
    end
    
    # Convert back to multivectors
    result = Vector{Multivector{N}}()
    for i in 1:batch_size
        components = copy(input_batch[i].components)
        n_update = min(layer.num_features, length(components)-1)
        components[2:n_update+1] = grad_input_features[i, 1:n_update]
        push!(result, Multivector(N, components))
    end
    
    return result
end

# Enhanced geometric MSE loss with manifold distance
function geometric_mse_loss(predicted::Multivector{N}, 
                           target::Multivector{N};
                           manifold::Union{StatisticalManifold{N}, Nothing}=nothing) where N
    
    if manifold !== nothing
        # Use proper manifold distance
        distance = manifold_distance(manifold, predicted, target)
        loss = 0.5 * distance^2
        
        # Riemannian gradient of 0.5·d(pred,target)² w.r.t. pred is
        # -log_pred(target) (steepest ASCENT is +log; descent needs the minus).
        # This matches the Euclidean branch's sign (pred - target ≈ -log_pred(target)).
        grad_components = -logarithmic_map(manifold, predicted, target)
        grad = Multivector(N, grad_components)

        return loss, grad
    else
        # Standard Euclidean MSE
        diff = predicted.components - target.components
        loss = sum(diff.^2) / 2
        
        grad = Multivector(N, diff)
        return loss, grad
    end
end

# Cross-entropy loss for classification on manifolds
function geometric_cross_entropy_loss(predicted::Multivector{N},
                                     target_class::Int,
                                     num_classes::Int;
                                     manifold::Union{StatisticalManifold{N}, Nothing}=nothing) where N
    
    # Extract probability-like components
    logits = predicted.components[2:min(num_classes+1, length(predicted.components))]
    
    if length(logits) < num_classes
        # Pad with zeros if needed
        padded_logits = zeros(num_classes)
        padded_logits[1:length(logits)] = logits
        logits = padded_logits
    end
    
    # Softmax for probabilities
    max_logit = maximum(logits)
    exp_logits = exp.(logits .- max_logit)
    probabilities = exp_logits ./ sum(exp_logits)
    
    # Cross-entropy loss
    loss = -log(probabilities[target_class] + 1e-8)
    
    # Gradient
    grad_logits = copy(probabilities)
    grad_logits[target_class] -= 1.0
    
    # Convert back to multivector gradient
    grad_components = zeros(2^N)
    n_fill = min(length(grad_logits), length(grad_components)-1)
    grad_components[2:n_fill+1] = grad_logits[1:n_fill]
    
    grad = Multivector(N, grad_components)
    
    return loss, grad
end

# Regularization losses for manifold parameters
function manifold_regularization_loss(layer::ManifoldLinearLayer, 
                                    λ_metric::Float64=1e-4,
                                    λ_weights::Float64=1e-4)
    
    # Metric regularization: encourage metrics to stay close to identity
    metric_deviation = layer.metric - Matrix{Float64}(I, size(layer.metric))
    metric_reg = λ_metric * sum(metric_deviation.^2)
    
    # Weight regularization: standard L2
    weight_reg = λ_weights * sum(layer.weight.^2)
    
    total_reg = metric_reg + weight_reg
    
    # Gradients
    metric_grad = 2 * λ_metric * metric_deviation
    weight_grad = 2 * λ_weights * layer.weight
    
    return total_reg, metric_grad, weight_grad
end

# Riemannian SGD update
function update!(optimizer::RiemannianSGD, gradients::RiemannianGradients)
    # Update weights with momentum
    for (key, grad) in gradients.weight_grads
        if !haskey(optimizer.velocity_weights, key)
            optimizer.velocity_weights[key] = zeros(size(grad))
        end
        
        # Momentum update
        optimizer.velocity_weights[key] = optimizer.momentum * optimizer.velocity_weights[key] - 
                                         optimizer.learning_rate * (grad + optimizer.weight_decay * grad)
    end
    
    # Update biases
    for (key, grad) in gradients.bias_grads
        if !haskey(optimizer.velocity_biases, key)
            optimizer.velocity_biases[key] = zeros(size(grad))
        end
        
        optimizer.velocity_biases[key] = optimizer.momentum * optimizer.velocity_biases[key] - 
                                        optimizer.learning_rate * grad
    end
    
    # Update metrics with special Riemannian treatment
    for (key, grad) in gradients.metric_grads
        if !haskey(optimizer.velocity_metrics, key)
            optimizer.velocity_metrics[key] = zeros(size(grad))
        end
        
        # Adaptive learning rate for metrics (usually smaller)
        if !haskey(optimizer.adaptive_lr_metrics, key)
            optimizer.adaptive_lr_metrics[key] = optimizer.learning_rate * 0.1
        end
        
        # Project gradient to symmetric part (metrics must be symmetric)
        symmetric_grad = (grad + grad') / 2
        
        optimizer.velocity_metrics[key] = optimizer.momentum * optimizer.velocity_metrics[key] - 
                                         optimizer.adaptive_lr_metrics[key] * symmetric_grad
    end
end

# Riemannian Adam update
function update!(optimizer::RiemannianAdam, gradients::RiemannianGradients)
    optimizer.t += 1
    
    # Bias correction terms
    bias_correction1 = 1 - optimizer.β1^optimizer.t
    bias_correction2 = 1 - optimizer.β2^optimizer.t
    
    # Update weights
    for (key, grad) in gradients.weight_grads
        if !haskey(optimizer.m_weights, key)
            optimizer.m_weights[key] = zeros(size(grad))
            optimizer.v_weights[key] = zeros(size(grad))
        end
        
        # First moment
        optimizer.m_weights[key] = optimizer.β1 * optimizer.m_weights[key] + 
                                  (1 - optimizer.β1) * (grad + optimizer.weight_decay * grad)
        
        # Second moment
        optimizer.v_weights[key] = optimizer.β2 * optimizer.v_weights[key] + 
                                  (1 - optimizer.β2) * (grad + optimizer.weight_decay * grad).^2
        
        # Bias-corrected moments
        m_hat = optimizer.m_weights[key] / bias_correction1
        v_hat = optimizer.v_weights[key] / bias_correction2
    end
    
    # Update biases
    for (key, grad) in gradients.bias_grads
        if !haskey(optimizer.m_biases, key)
            optimizer.m_biases[key] = zeros(size(grad))
            optimizer.v_biases[key] = zeros(size(grad))
        end
        
        optimizer.m_biases[key] = optimizer.β1 * optimizer.m_biases[key] + (1 - optimizer.β1) * grad
        optimizer.v_biases[key] = optimizer.β2 * optimizer.v_biases[key] + (1 - optimizer.β2) * grad.^2
        
        m_hat = optimizer.m_biases[key] / bias_correction1
        v_hat = optimizer.v_biases[key] / bias_correction2
    end
    
    # Update metrics
    for (key, grad) in gradients.metric_grads
        if !haskey(optimizer.m_metrics, key)
            optimizer.m_metrics[key] = zeros(size(grad))
            optimizer.v_metrics[key] = zeros(size(grad))
        end
        
        # Project gradient to symmetric part
        symmetric_grad = (grad + grad') / 2
        
        optimizer.m_metrics[key] = optimizer.β1 * optimizer.m_metrics[key] + (1 - optimizer.β1) * symmetric_grad
        optimizer.v_metrics[key] = optimizer.β2 * optimizer.v_metrics[key] + (1 - optimizer.β2) * symmetric_grad.^2
        
        m_hat = optimizer.m_metrics[key] / bias_correction1
        v_hat = optimizer.v_metrics[key] / bias_correction2
    end
end

# Apply gradients to model parameters
function apply_gradients!(model::Vector{GeometricLayer}, optimizer::Union{RiemannianSGD, RiemannianAdam})
    layer_idx = 1
    
    for layer in model
        if isa(layer, ManifoldLinearLayer)
            weight_key = "layer_$(layer_idx)_weight"
            bias_key = "layer_$(layer_idx)_bias"
            metric_key = "layer_$(layer_idx)_metric"
            
            if isa(optimizer, RiemannianSGD)
                if haskey(optimizer.velocity_weights, weight_key)
                    layer.weight += optimizer.velocity_weights[weight_key]
                end
                if haskey(optimizer.velocity_biases, bias_key)
                    layer.bias += optimizer.velocity_biases[bias_key]
                end
                if haskey(optimizer.velocity_metrics, metric_key)
                    layer.metric += optimizer.velocity_metrics[metric_key]
                    # Ensure metric stays positive definite
                    layer.metric = ensure_positive_definite(layer.metric)
                end
                
            elseif isa(optimizer, RiemannianAdam)
                # Apply Adam updates
                bias_correction1 = 1 - optimizer.β1^optimizer.t
                bias_correction2 = 1 - optimizer.β2^optimizer.t
                
                if haskey(optimizer.m_weights, weight_key)
                    m_hat = optimizer.m_weights[weight_key] / bias_correction1
                    v_hat = optimizer.v_weights[weight_key] / bias_correction2
                    layer.weight -= optimizer.learning_rate * m_hat ./ (sqrt.(v_hat) .+ optimizer.ε)
                end
                
                if haskey(optimizer.m_biases, bias_key)
                    m_hat = optimizer.m_biases[bias_key] / bias_correction1
                    v_hat = optimizer.v_biases[bias_key] / bias_correction2
                    layer.bias -= optimizer.learning_rate * m_hat ./ (sqrt.(v_hat) .+ optimizer.ε)
                end
                
                if haskey(optimizer.m_metrics, metric_key)
                    m_hat = optimizer.m_metrics[metric_key] / bias_correction1
                    v_hat = optimizer.v_metrics[metric_key] / bias_correction2
                    metric_update = optimizer.learning_rate * 0.1 * m_hat ./ (sqrt.(v_hat) .+ optimizer.ε)
                    layer.metric -= metric_update
                    layer.metric = ensure_positive_definite(layer.metric)
                end
            end
            
            layer_idx += 1
        end
    end
end

# Ensure matrix remains positive definite
function ensure_positive_definite(A::Matrix{Float64}, regularization::Float64=1e-6)
    try
        # Symmetrize
        A_sym = (A + A') / 2
        
        # Eigenvalue decomposition
        F = eigen(A_sym)
        
        # Clamp eigenvalues to be positive
        eigenvals_clamped = max.(F.values, regularization)
        
        # Reconstruct matrix
        return F.vectors * Diagonal(eigenvals_clamped) * F.vectors'
    catch
        return Matrix{Float64}(I, size(A)) * regularization
    end
end

# Complete training function with proper manifold-aware backpropagation
function train_manifold_aware!(model::Vector{GeometricLayer}, 
                              optimizer::Union{RiemannianSGD, RiemannianAdam},
                              data::Vector{Multivector{N}}, 
                              targets::Vector,
                              epochs::Int;
                              manifold::Union{StatisticalManifold, Nothing}=nothing,
                              regularization::Bool=false,
                              verbose::Bool=true,
                              batch_size::Int=1) where N
    
    losses = Float64[]
    n_samples = length(data)
    
    # Create batches
    batches = create_batches(data, targets, batch_size)
    
    for epoch in 1:epochs
        total_loss = 0.0
        total_reg_loss = 0.0
        
        # Shuffle batches each epoch
        shuffled_batches = shuffle(batches)
        
        for (batch_data, batch_targets) in shuffled_batches
            # Initialize gradients
            gradients = RiemannianGradients()
            batch_loss = 0.0
            batch_reg_loss = 0.0
            
            # Process each sample in the batch
            for (input, target) in zip(batch_data, batch_targets)
                # Forward pass with activation storage
                activations = [input]
                x = input
                
                for layer in model
                    x = forward(layer, x)
                    push!(activations, x)
                end
                
                # Compute primary loss
                if isa(target, Multivector)
                    loss, grad_output = geometric_mse_loss(x, target, manifold=manifold)
                elseif isa(target, Int)
                    # Classification case - determine number of classes from output
                    output_dim = length(x.components) - 1  # Exclude scalar component
                    num_classes = min(output_dim, 10)  # Cap at reasonable number
                    loss, grad_output = geometric_cross_entropy_loss(x, target, num_classes, manifold=manifold)
                else
                    error("Unsupported target type: $(typeof(target))")
                end
                
                batch_loss += loss
                
                # Add regularization if requested
                if regularization
                    for (i, layer) in enumerate(model)
                        if isa(layer, ManifoldLinearLayer)
                            reg, reg_metric_grad, reg_weight_grad = manifold_regularization_loss(layer)
                            batch_reg_loss += reg
                            
                            # Accumulate regularization gradients
                            layer_key_weight = "layer_$(i)_weight"
                            layer_key_metric = "layer_$(i)_metric"
                            
                            if haskey(gradients.weight_grads, layer_key_weight)
                                gradients.weight_grads[layer_key_weight] += reg_weight_grad
                            else
                                gradients.weight_grads[layer_key_weight] = copy(reg_weight_grad)
                            end
                            
                            if haskey(gradients.metric_grads, layer_key_metric)
                                gradients.metric_grads[layer_key_metric] += reg_metric_grad
                            else
                                gradients.metric_grads[layer_key_metric] = copy(reg_metric_grad)
                            end
                        end
                    end
                end
                
                # Backward pass through layers
                for (layer_idx, layer) in enumerate(reverse(model))
                    idx = length(model) - layer_idx + 1
                    layer_input = activations[idx]
                    
                    if isa(layer, ManifoldLinearLayer)
                        grad_output, weight_grad, bias_grad, metric_grad = 
                            backward(layer, layer_input, grad_output, "layer_$idx")
                        
                        # Accumulate gradients
                        accumulate_gradient!(gradients.weight_grads, "layer_$(idx)_weight", weight_grad)
                        accumulate_gradient!(gradients.bias_grads, "layer_$(idx)_bias", bias_grad)
                        accumulate_gradient!(gradients.metric_grads, "layer_$(idx)_metric", metric_grad)
                        
                    elseif isa(layer, GeometricReLU)
                        grad_output = backward(layer, layer_input, grad_output)
                        
                    elseif isa(layer, ExponentialMapLayer)
                        grad_output = backward(layer, layer_input, grad_output)
                        
                    elseif isa(layer, LogarithmicMapLayer)
                        grad_output = backward(layer, layer_input, grad_output)
                        
                    elseif isa(layer, ParallelTransportLayer)
                        grad_output = backward(layer, layer_input, grad_output)
                        
                    elseif isa(layer, RiemannianBatchNorm)
                        # Skip batch norm for single sample case
                        continue
                    end
                end
            end
            
            # Average gradients over batch
            average_gradients!(gradients, length(batch_data))
            
            # Clip gradients for numerical stability
            clip_gradients!(gradients, 5.0)
            
            # Update parameters using optimizer
            update!(optimizer, gradients)
            
            total_loss += batch_loss / length(batch_data)
            total_reg_loss += batch_reg_loss / length(batch_data)
        end
        
        # Apply gradients to model
        apply_gradients!(model, optimizer)
        
        total_loss += total_reg_loss
        push!(losses, total_loss)
        
        if verbose && (epoch % max(1, epochs ÷ 10) == 0 || epoch == 1 || epoch == epochs)
            println("Epoch $epoch/$epochs: Loss = $(round(total_loss, digits=6))")
            if regularization && total_reg_loss > 0
                println("  (Regularization: $(round(total_reg_loss, digits=6)))")
            end
        end
    end
    
    return losses
end

# Helper function to create batches
function create_batches(data::Vector{Multivector{N}}, targets::Vector, batch_size::Int) where N
    n_samples = length(data)
    batches = []
    
    for i in 1:batch_size:n_samples
        end_idx = min(i + batch_size - 1, n_samples)
        batch_data = data[i:end_idx]
        batch_targets = targets[i:end_idx]
        push!(batches, (batch_data, batch_targets))
    end
    
    return batches
end

# Helper function to accumulate gradients
function accumulate_gradient!(grad_dict::Dict{String, T}, key::String, grad::T) where T
    if haskey(grad_dict, key)
        grad_dict[key] += grad
    else
        grad_dict[key] = copy(grad)
    end
end

# Helper function to average gradients over batch
function average_gradients!(gradients::RiemannianGradients, batch_size::Int)
    for (key, grad) in gradients.weight_grads
        gradients.weight_grads[key] ./= batch_size
    end
    
    for (key, grad) in gradients.bias_grads
        gradients.bias_grads[key] ./= batch_size
    end
    
    for (key, grad) in gradients.metric_grads
        gradients.metric_grads[key] ./= batch_size
    end
    
    for (key, grad) in gradients.tangent_grads
        gradients.tangent_grads[key] ./= batch_size
    end
end

# Model evaluation function
function evaluate_model(model::Vector{GeometricLayer}, 
                       data::Vector{Multivector{N}}, 
                       targets::Vector;
                       manifold::Union{StatisticalManifold, Nothing}=nothing) where N
    
    total_loss = 0.0
    correct_predictions = 0
    n_samples = length(data)
    
    for (input, target) in zip(data, targets)
        # Forward pass
        x = input
        for layer in model
            x = forward(layer, x)
        end
        
        # Compute loss
        if isa(target, Multivector)
            loss, _ = geometric_mse_loss(x, target, manifold=manifold)
            total_loss += loss
        elseif isa(target, Int)
            # Classification
            output_dim = length(x.components) - 1
            num_classes = min(output_dim, 10)
            loss, _ = geometric_cross_entropy_loss(x, target, num_classes, manifold=manifold)
            total_loss += loss
            
            # Check accuracy
            logits = x.components[2:min(num_classes+1, length(x.components))]
            predicted_class = argmax(logits)
            if predicted_class == target
                correct_predictions += 1
            end
        end
    end
    
    avg_loss = total_loss / n_samples
    accuracy = isa(targets[1], Int) ? correct_predictions / n_samples : nothing
    
    return avg_loss, accuracy
end

# Learning rate scheduling
function adjust_learning_rate!(optimizer::Union{RiemannianSGD, RiemannianAdam}, 
                              factor::Float64)
    optimizer.learning_rate *= factor
    
    # Also adjust adaptive learning rates for metrics if using SGD
    if isa(optimizer, RiemannianSGD)
        for key in keys(optimizer.adaptive_lr_metrics)
            optimizer.adaptive_lr_metrics[key] *= factor
        end
    end
end

# Exponential learning rate decay
function exponential_lr_decay!(optimizer::Union{RiemannianSGD, RiemannianAdam},
                              decay_rate::Float64,
                              epoch::Int,
                              decay_steps::Int)
    if epoch % decay_steps == 0
        decay_factor = decay_rate^(epoch ÷ decay_steps)
        adjust_learning_rate!(optimizer, decay_factor)
    end
end

# Step learning rate decay
function step_lr_decay!(optimizer::Union{RiemannianSGD, RiemannianAdam},
                       decay_factor::Float64,
                       step_size::Int,
                       epoch::Int)
    if epoch % step_size == 0
        adjust_learning_rate!(optimizer, decay_factor)
    end
end

# Helper function for counting bits
function count_ones(n::Int)
    count = 0
    while n > 0
        count += n & 1
        n >>= 1
    end
    return count
end

# Gradient clipping for numerical stability
function clip_gradients!(gradients::RiemannianGradients, max_norm::Float64=1.0)
    # Clip weight gradients
    for (key, grad) in gradients.weight_grads
        grad_norm = norm(grad)
        if grad_norm > max_norm
            gradients.weight_grads[key] = grad * (max_norm / grad_norm)
        end
    end
    
    # Clip bias gradients
    for (key, grad) in gradients.bias_grads
        grad_norm = norm(grad)
        if grad_norm > max_norm
            gradients.bias_grads[key] = grad * (max_norm / grad_norm)
        end
    end
    
    # Clip metric gradients (more conservatively)
    for (key, grad) in gradients.metric_grads
        grad_norm = norm(grad)
        if grad_norm > max_norm * 0.1  # More conservative for metrics
            gradients.metric_grads[key] = grad * (max_norm * 0.1 / grad_norm)
        end
    end
    
    # Clip tangent gradients
    for (key, grad) in gradients.tangent_grads
        grad_norm = norm(grad)
        if grad_norm > max_norm
            gradients.tangent_grads[key] = grad * (max_norm / grad_norm)
        end
    end
end

# Save and load model functions
function save_model_state(model::Vector{GeometricLayer}, filename::String)
    model_state = Dict{String, Any}()
    
    for (i, layer) in enumerate(model)
        layer_key = "layer_$i"
        if isa(layer, ManifoldLinearLayer)
            model_state[layer_key] = Dict(
                "type" => "ManifoldLinearLayer",
                "weight" => layer.weight,
                "bias" => layer.bias,
                "metric" => layer.metric,
                "input_dim" => layer.input_dim,
                "output_dim" => layer.output_dim
            )
        elseif isa(layer, GeometricReLU)
            model_state[layer_key] = Dict(
                "type" => "GeometricReLU",
                "preserve_grades" => layer.preserve_grades
            )
        # Add other layer types as needed
        end
    end
    
    # In a real implementation, you'd use a proper serialization library
    # For now, this is a conceptual framework
    println("Model state would be saved to $filename")
    return model_state
end

function load_model_state!(model::Vector{GeometricLayer}, filename::String, model_state::Dict{String, Any})
    for (i, layer) in enumerate(model)
        layer_key = "layer_$i"
        if haskey(model_state, layer_key)
            layer_data = model_state[layer_key]
            
            if isa(layer, ManifoldLinearLayer) && layer_data["type"] == "ManifoldLinearLayer"
                layer.weight = layer_data["weight"]
                layer.bias = layer_data["bias"] 
                layer.metric = layer_data["metric"]
            end
            # Handle other layer types
        end
    end
    
    println("Model state loaded from $filename")
end

# Export all functions and types
export RiemannianGradients, RiemannianSGD, RiemannianAdam
export backward, geometric_mse_loss, geometric_cross_entropy_loss
export manifold_regularization_loss, train_manifold_aware!, clip_gradients!
export compute_jacobi_field_differential, compute_parallel_transport_differential
export update!, apply_gradients!, ensure_positive_definite
export evaluate_model, adjust_learning_rate!, exponential_lr_decay!, step_lr_decay!
export save_model_state, load_model_state!

end # module
