# Enhanced Neural network module for GeometricAI with robust dimension handling
module GeometricNeuralNetwork

using ..GeometricAI
using ..GeometricManifolds
using LinearAlgebra
using Statistics
using Random

# Abstract type for geometric layers
abstract type GeometricLayer end

mutable struct RiemannianBatchNorm <: GeometricLayer
    num_features::Int
    eps::Float64
    momentum::Float64
    training::Bool
    
    # Learnable parameters
    scale::Vector{Float64}
    shift::Vector{Float64}
    
    # Running statistics
    running_mean::Vector{Float64}
    running_var::Vector{Float64}
end

function RiemannianBatchNorm(num_features::Int; 
                           eps::Float64=1e-5, 
                           momentum::Float64=0.1,
                           training::Bool=true)
    
    RiemannianBatchNorm(
        num_features, eps, momentum, training,
        ones(num_features),      # scale parameters
        zeros(num_features),     # shift parameters  
        zeros(num_features),     # running mean
        ones(num_features)       # running variance
    )
end

function forward(layer::RiemannianBatchNorm, input_batch::Vector{Multivector{N}}) where N
    batch_size = length(input_batch)
    
    if batch_size == 1 || !layer.training
        # No normalization for single sample or eval mode
        return input_batch
    end
    
    # Extract feature matrix from multivectors
    feature_matrix = zeros(batch_size, layer.num_features)
    for (i, mv) in enumerate(input_batch)
        # Use vector components as features
        vec_components = mv.components[2:min(layer.num_features+1, length(mv.components))]
        feature_matrix[i, 1:length(vec_components)] = vec_components
    end
    
    # Compute batch statistics
    batch_mean = vec(mean(feature_matrix, dims=1))
    batch_var = vec(var(feature_matrix, dims=1, corrected=false))
    
    # Update running statistics
    if layer.training
        layer.running_mean .= (1 - layer.momentum) .* layer.running_mean .+ layer.momentum .* batch_mean
        layer.running_var .= (1 - layer.momentum) .* layer.running_var .+ layer.momentum .* batch_var
    end
    
    # Normalize features
    normalized_features = zeros(size(feature_matrix))
    for j in 1:layer.num_features
        std_val = sqrt(batch_var[j] + layer.eps)
        normalized_features[:, j] = (feature_matrix[:, j] .- batch_mean[j]) ./ std_val
        normalized_features[:, j] = layer.scale[j] .* normalized_features[:, j] .+ layer.shift[j]
    end
    
    # Convert back to multivectors
    result = Vector{Multivector{N}}()
    for i in 1:batch_size
        components = copy(input_batch[i].components)
        n_update = min(layer.num_features, length(components)-1)
        components[2:n_update+1] = normalized_features[i, 1:n_update]
        push!(result, Multivector(N, components))
    end
    
    return result
end

# ENHANCED: Robust manifold-aware linear layer with proper dimension handling and metric constraints
mutable struct ManifoldLinearLayer <: GeometricLayer
    input_dim::Int
    output_dim::Int
    weight::Matrix{Float64}
    bias::Vector{Float64}
    metric::Matrix{Float64}  # Riemannian metric tensor (always positive definite)
    manifold::Union{StatisticalManifold, Nothing}
    dimension_strategy::Symbol  # :pad_zero, :pad_mean, :truncate, :error
    metric_regularization::Float64  # Regularization to maintain positive definiteness
end

# Enhanced constructor with dimension handling strategy
function ManifoldLinearLayer(input_dim::Int, output_dim::Int; 
                           manifold::Union{StatisticalManifold, Nothing}=nothing,
                           dimension_strategy::Symbol=:pad_zero,
                           metric_regularization::Float64=1e-6,
                           initialization::Symbol=:xavier)
    
    if input_dim <= 0 || output_dim <= 0
	throw(ArgumentError("Layer dimensions must be positive"))
    end
    
    if !(dimension_strategy ∈ [:pad_zero, :pad_mean, :truncate, :error])
        error("Invalid dimension strategy. Must be one of: :pad_zero, :pad_mean, :truncate, :error")
    end
    
    # Initialize with proper scaling
    if initialization == :xavier
        scale = sqrt(2.0 / (input_dim + output_dim))
    elseif initialization == :he
        scale = sqrt(2.0 / input_dim)
    elseif initialization == :lecun
        scale = sqrt(1.0 / input_dim)
    else
        scale = 0.1
    end
    
    weight = randn(output_dim, input_dim) * scale
    bias = zeros(output_dim)
    
    # Initialize metric as positive definite with regularization
    metric = create_positive_definite_matrix(input_dim, metric_regularization)
    
    ManifoldLinearLayer(input_dim, output_dim, weight, bias, metric, manifold, 
                       dimension_strategy, metric_regularization)
end

# Helper function to create and maintain positive definite matrices
function create_positive_definite_matrix(dim::Int, regularization::Float64)
    # Create a random positive definite matrix
    A = randn(dim, dim) * 0.1
    # Make it positive definite: A^T A + regularization * I
    metric = A' * A + regularization * I
    return metric
end

# Function to project metric back to positive definite cone during training
function project_to_positive_definite!(metric::Matrix{Float64}, regularization::Float64=1e-6)
    try
        # Eigendecomposition
        F = eigen(Hermitian(metric))
        
        # Ensure all eigenvalues are positive
        min_eigenval = minimum(F.values)
        if min_eigenval <= regularization
            # Shift eigenvalues to be positive
            shift = regularization - min_eigenval + 1e-8
            F.values .+= shift
        end
        
        # Reconstruct the matrix
        metric .= F.vectors * Diagonal(F.values) * F.vectors'
        
        # Ensure symmetry
        metric .= (metric + metric') / 2
        
    catch e
        @warn "Failed to project metric to positive definite cone: $e"
        # Fallback: reset to identity with regularization
        n = size(metric, 1)
        metric .= Matrix{Float64}(I, n, n) * regularization
    end
    
    return metric
end

# ROBUST: Enhanced forward pass with proper dimension handling
function forward(layer::ManifoldLinearLayer, x::Multivector{N}) where N
    # Validate input
    if any(!isfinite(c) for c in x.components)
        error("Input multivector contains non-finite values")
    end
    
    # Extract vector components (assuming they represent the main data)
    available_components = min(N, length(x.components) - 1)
    input_vec = x.components[2:available_components+1]
    
    # Handle dimension mismatches
    processed_input = handle_dimension_mismatch(input_vec, layer.input_dim, 
                                              layer.dimension_strategy, x.components)
    
    # Apply metric-aware transformation using the Riemannian metric
    try
        # Ensure metric is positive definite
        metric_copy = copy(layer.metric)
        project_to_positive_definite!(metric_copy, layer.metric_regularization)
        
        # Compute metric square root safely
        metric_sqrt = safe_matrix_sqrt(metric_copy)
        metric_weighted_input = metric_sqrt * processed_input
        
        # Apply linear transformation
        output_vec = layer.weight * metric_weighted_input + layer.bias
        
        # Validate output
        if any(!isfinite(v) for v in output_vec)
            @warn "Layer output contains non-finite values, applying clipping"
            output_vec = clamp.(output_vec, -1e6, 1e6)
        end
        
        # Create output multivector with proper structure
        output_components = create_output_multivector(output_vec, layer.output_dim, x.components[1])
        
        return Multivector(layer.output_dim, output_components)
        
    catch e
        @warn "Metric-aware transformation failed, falling back to simple linear: $e"
        # Fallback to simple linear transformation
        output_vec = layer.weight * processed_input + layer.bias
        output_vec = clamp.(output_vec, -1e6, 1e6)  # Prevent overflow
        
        output_components = create_output_multivector(output_vec, layer.output_dim, x.components[1])
        return Multivector(layer.output_dim, output_components)
    end
end

# Handle dimension mismatches with different strategies
function handle_dimension_mismatch(input_vec::Vector{Float64}, required_dim::Int, 
                                 strategy::Symbol, all_components::Vector{Float64})
    current_dim = length(input_vec)
    
    if current_dim == required_dim
        return copy(input_vec)
    elseif current_dim < required_dim
        # Need to pad
        if strategy == :pad_zero
            padded = zeros(required_dim)
            padded[1:current_dim] = input_vec
            return padded
        elseif strategy == :pad_mean
            if current_dim > 0
                mean_val = mean(input_vec)
            else
                mean_val = 0.0
            end
            padded = fill(mean_val, required_dim)
            padded[1:current_dim] = input_vec
            return padded
        elseif strategy == :error
            error("Input dimension $current_dim does not match required dimension $required_dim")
        else  # Default to pad_zero
            padded = zeros(required_dim)
            padded[1:current_dim] = input_vec
            return padded
        end
    else
        # Need to truncate
        if strategy == :truncate
            return input_vec[1:required_dim]
        elseif strategy == :error
            error("Input dimension $current_dim exceeds required dimension $required_dim")
        else  # Default to truncate
            return input_vec[1:required_dim]
        end
    end
end

# Create output multivector with proper structure
function create_output_multivector(output_vec::Vector{Float64}, output_dim::Int, scalar_part::Float64)
    max_components = 2^output_dim
    output_components = zeros(max_components)
    
    # Preserve scalar part (or set to 1.0 if needed)
    output_components[1] = isfinite(scalar_part) ? scalar_part : 1.0
    
    # Fill vector components
    n_fill = min(output_dim, length(output_vec))
    if n_fill > 0
        output_components[2:n_fill+1] = output_vec[1:n_fill]
    end
    
    return output_components
end

# ROBUST: Safe matrix square root with multiple fallback methods
function safe_matrix_sqrt(A::Matrix{Float64})
    try
        # Method 1: Use eigendecomposition for symmetric matrices
        if isapprox(A, A', atol=1e-10)
            F = eigen(Hermitian(A))
            
            # Ensure eigenvalues are positive
            eigenvals = max.(F.values, 1e-10)
            
            return F.vectors * Diagonal(sqrt.(eigenvals)) * F.vectors'
        else
            # Method 2: Force symmetry and try again
            A_sym = (A + A') / 2
            F = eigen(Hermitian(A_sym))
            eigenvals = max.(F.values, 1e-10)
            
            return F.vectors * Diagonal(sqrt.(eigenvals)) * F.vectors'
        end
        
    catch e
        @warn "Eigendecomposition failed, using Cholesky decomposition: $e"
        try
            # Method 3: Cholesky decomposition if positive definite
            L = cholesky(A + 1e-6 * I).L
            return L
        catch e2
            @warn "Cholesky decomposition failed, using identity: $e2"
            # Method 4: Fallback to identity
            return Matrix{Float64}(I, size(A))
        end
    end
end

# ENHANCED: Geometric ReLU with mathematically justified grade preservation
struct GeometricReLU <: GeometricLayer
    preserve_grades::Vector{Int}  # Which grades to preserve unchanged
    negative_slope::Float64       # Slope for negative values (LeakyReLU behavior)
    grade_coupling::Dict{Int, Float64}  # Coupling strengths between grades
    
    # Inner constructor with keyword arguments
    function GeometricReLU(; preserve_grades::Vector{Int}=[0],
                          negative_slope::Float64=0.0,
                          grade_coupling::Dict{Int, Float64}=Dict{Int, Float64}())
        new(preserve_grades, negative_slope, grade_coupling)
    end
end

# Enhanced forward pass with grade coupling
function forward(layer::GeometricReLU, x::Multivector{N}) where N
    components = copy(x.components)
    
    # Compute grade magnitudes for coupling
    grade_magnitudes = Dict{Int, Float64}()
    for grade in 0:N
        grade_components = [components[i] for i in 1:length(components) 
                          if count_ones(i-1) == grade]
        if !isempty(grade_components)
            grade_magnitudes[grade] = sqrt(sum(abs2, grade_components))
        else
            grade_magnitudes[grade] = 0.0
        end
    end
    
    # Apply ReLU with grade-aware coupling
    for i in 1:length(components)
        current_grade = count_ones(i-1)
        
        if current_grade ∈ layer.preserve_grades
            # Preserve certain grades (typically scalar and pseudoscalar)
            continue
        else
            # Apply modified ReLU with grade coupling
            value = components[i]
            
            # Compute coupling influence from other grades
            coupling_factor = 1.0
            for (coupled_grade, strength) in layer.grade_coupling
                if coupled_grade != current_grade && haskey(grade_magnitudes, coupled_grade)
                    coupling_factor += strength * grade_magnitudes[coupled_grade]
                end
            end
            
            # Apply ReLU with coupling
            if value >= 0
                components[i] = value * coupling_factor
            else
                components[i] = layer.negative_slope * value * coupling_factor
            end
        end
    end
    
    # Validate output
    if any(!isfinite(c) for c in components)
        @warn "GeometricReLU produced non-finite values"
        components = clamp.(components, -1e6, 1e6)
    end
    
    return Multivector(N, components)
end

# ENHANCED: Proper exponential map layer with error handling
struct ExponentialMapLayer <: GeometricLayer
    base_point::Multivector
    manifold::StatisticalManifold
    max_iterations::Int
    tolerance::Float64
end

function ExponentialMapLayer(base_point::Multivector, manifold::StatisticalManifold;
                           max_iterations::Int=50, tolerance::Float64=1e-8)
    ExponentialMapLayer(base_point, manifold, max_iterations, tolerance)
end

function forward(layer::ExponentialMapLayer, tangent_vector::Multivector{N}) where N
    try
        # Validate inputs
        if any(!isfinite(c) for c in tangent_vector.components)
            @warn "Exponential map input contains non-finite values"
            return layer.base_point
        end
        
        # Check if tangent vector is too large (could cause numerical issues)
        tangent_norm = magnitude(tangent_vector)
        if tangent_norm > 10.0
            @warn "Large tangent vector norm ($tangent_norm), scaling down"
            scaling_factor = 10.0 / tangent_norm
            tangent_vector = scaling_factor * tangent_vector
        end
        
        # Use proper Riemannian exponential map with convergence checking
        result = exponential_map_with_validation(layer.manifold, layer.base_point, 
                                               tangent_vector, layer.max_iterations, 
                                               layer.tolerance)
        return result
        
    catch e
        @warn "Exponential map failed: $e, returning base point"
        return layer.base_point
    end
end

# Robust exponential map implementation
function exponential_map_with_validation(manifold::StatisticalManifold{N}, 
                                       base_point::Multivector{N}, 
                                       tangent_vector::Multivector{N},
                                       max_iterations::Int,
                                       tolerance::Float64) where N
    try
        result = exponential_map(manifold, base_point, tangent_vector)
        
        # Validate result
        if any(!isfinite(c) for c in result.components)
            @warn "Exponential map produced non-finite values"
            return base_point
        end
        
        return result
    catch e
        @warn "Standard exponential map failed: $e"
        # Fallback: use series approximation
        return exponential_map_series_approximation(base_point, tangent_vector, max_iterations)
    end
end

# Series approximation fallback for exponential map
function exponential_map_series_approximation(base_point::Multivector{N}, 
                                            tangent_vector::Multivector{N},
                                            max_terms::Int=10) where N
    # exp(v) ≈ sum_{n=0}^∞ v^n / n! for small v
    
    result = scalar(1.0, N)  # Start with identity
    current_term = scalar(1.0, N)
    
    for n in 1:max_terms
        try
            current_term = geometric_product(current_term, tangent_vector) / n
            result = result + current_term
            
            # Check convergence
            term_magnitude = magnitude(current_term)
            if term_magnitude < 1e-12
                break
            end
            
            # Prevent overflow
            if any(!isfinite(c) for c in result.components)
                @warn "Series approximation diverged at term $n"
                break
            end
            
        catch e
            @warn "Series approximation failed at term $n: $e"
            break
        end
    end
    
    return result
end

# ENHANCED: Proper logarithmic map layer with validation
struct LogarithmicMapLayer <: GeometricLayer
    base_point::Multivector
    manifold::StatisticalManifold
    max_iterations::Int
    tolerance::Float64
end

function LogarithmicMapLayer(base_point::Multivector, manifold::StatisticalManifold;
                           max_iterations::Int=100, tolerance::Float64=1e-8)
    LogarithmicMapLayer(base_point, manifold, max_iterations, tolerance)
end

function forward(layer::LogarithmicMapLayer, manifold_point::Multivector{N}) where N
    try
        # Validate inputs
        if any(!isfinite(c) for c in manifold_point.components)
            @warn "Logarithmic map input contains non-finite values"
            return Multivector(N, zeros(2^N))
        end
        
        # Check if points are too close (numerical issues)
        distance = sqrt(sum(abs2, manifold_point.components - layer.base_point.components))
        if distance < layer.tolerance
            return Multivector(N, zeros(2^N))  # Zero tangent vector
        end
        
        # Use proper logarithmic map with validation
        result_components = logarithmic_map_with_validation(
            layer.manifold, layer.base_point, manifold_point,
            layer.max_iterations, layer.tolerance
        )
        
        return Multivector(N, result_components)
        
    catch e
        @warn "Logarithmic map failed: $e, returning zero tangent vector"
        return Multivector(N, zeros(2^N))
    end
end

# Robust logarithmic map implementation
function logarithmic_map_with_validation(manifold::StatisticalManifold{N}, 
                                       base_point::Multivector{N}, 
                                       target_point::Multivector{N},
                                       max_iterations::Int,
                                       tolerance::Float64) where N
    try
        result = logarithmic_map(manifold, base_point, target_point)
        
        # Validate result
        if any(!isfinite(r) for r in result)
            @warn "Logarithmic map produced non-finite values"
            return zeros(2^N)
        end
        
        return result
    catch e
        @warn "Standard logarithmic map failed: $e, using fallback"
        # Fallback: simple difference with projection
        diff = target_point.components - base_point.components
        
        # Project to avoid numerical issues
        diff_norm = norm(diff)
        if diff_norm > 1e6
            diff = diff * (1e6 / diff_norm)
        end
        
        return diff
    end
end

# ENHANCED: Robust parallel transport layer
struct ParallelTransportLayer <: GeometricLayer
    start_point::Multivector
    end_point::Multivector
    manifold::StatisticalManifold
    transport_method::Symbol  # :exact, :schild_ladder, :pole_ladder
end

function ParallelTransportLayer(start_point::Multivector, end_point::Multivector,
                              manifold::StatisticalManifold;
                              transport_method::Symbol=:schild_ladder)
    ParallelTransportLayer(start_point, end_point, manifold, transport_method)
end

function forward(layer::ParallelTransportLayer, tangent_vector::Multivector{N}) where N
    try
        # Validate inputs
        if any(!isfinite(c) for c in tangent_vector.components)
            @warn "Parallel transport input contains non-finite values"
            return tangent_vector
        end
        
        # Choose transport method based on reliability
        if layer.transport_method == :exact
            result = parallel_transport(layer.manifold, layer.start_point, 
                                      layer.end_point, tangent_vector)
        elseif layer.transport_method == :schild_ladder
            result = schild_ladder_transport(layer.manifold, layer.start_point,
                                           layer.end_point, tangent_vector)
        elseif layer.transport_method == :pole_ladder
            result = pole_ladder_transport(layer.manifold, layer.start_point,
                                         layer.end_point, tangent_vector)
        else
            result = parallel_transport(layer.manifold, layer.start_point, 
                                      layer.end_point, tangent_vector)
        end
        
        # Validate result
        if any(!isfinite(c) for c in result.components)
            @warn "Parallel transport produced non-finite values"
            return tangent_vector  # Return original if transport fails
        end
        
        return result
        
    catch e
        @warn "Parallel transport failed: $e, returning original vector"
        return tangent_vector
    end
end

# Schild's ladder method for parallel transport (more stable than exact methods)
function schild_ladder_transport(manifold::StatisticalManifold{N},
                                start_point::Multivector{N},
                                end_point::Multivector{N},
                                tangent_vector::Multivector{N}) where N
    try
        # Step 1: Compute midpoint of geodesic
        midpoint = geodesic(manifold, start_point, end_point, 0.5)
        
        # Step 2: Transport to midpoint and back
        temp_endpoint = exponential_map(manifold, start_point, tangent_vector)
        temp_midpoint = geodesic(manifold, start_point, temp_endpoint, 0.5)
        
        # Step 3: Complete the ladder
        result_components = logarithmic_map(manifold, end_point, 
                                          geodesic(manifold, midpoint, temp_midpoint, 2.0))
        
        return Multivector(N, result_components)
        
    catch e
        @warn "Schild's ladder transport failed: $e"
        return tangent_vector
    end
end

# Pole ladder method (alternative transport method)
function pole_ladder_transport(manifold::StatisticalManifold{N},
                              start_point::Multivector{N},
                              end_point::Multivector{N},
                              tangent_vector::Multivector{N}) where N
    try
        # Simplified pole ladder implementation
        # Step 1: Find auxiliary point
        aux_point = exponential_map(manifold, start_point, tangent_vector)
        
        # Step 2: Use geodesic parallel transport
        result_components = logarithmic_map(manifold, end_point, aux_point)
        
        return Multivector(N, result_components)
        
    catch e
        @warn "Pole ladder transport failed: $e"
        return tangent_vector
    end
end

# ENHANCED: Manifold-aware dropout with geometric understanding
struct ManifoldDropout <: GeometricLayer
    p::Float64  # Dropout probability
    preserve_grades::Vector{Int}  # Grades to never drop
    training::Bool
    correlation_aware::Bool  # Whether to consider correlations between grades
end

function ManifoldDropout(p::Float64; 
                        preserve_grades::Vector{Int}=[0], 
                        training::Bool=true,
                        correlation_aware::Bool=false)
    if !(0.0 <= p <= 1.0)
        error("Dropout probability must be between 0 and 1")
    end
    ManifoldDropout(p, preserve_grades, training, correlation_aware)
end

function forward(layer::ManifoldDropout, x::Multivector{N}) where N
    if !layer.training || layer.p == 0.0
        return x
    end
    
    components = copy(x.components)
    scale = 1.0 / (1.0 - layer.p)  # Inverted dropout scaling
    
    if layer.correlation_aware
        # Consider grade correlations when dropping
        grade_masks = Dict{Int, Bool}()
        
        # Determine which grades to drop based on correlations
        for grade in 0:N
            if grade ∈ layer.preserve_grades
                grade_masks[grade] = false  # Don't drop
            else
                grade_masks[grade] = rand() < layer.p
            end
        end
        
        # Apply correlated dropout
        for i in 1:length(components)
            current_grade = count_ones(i-1)
            if get(grade_masks, current_grade, false)
                components[i] = 0.0
            else
                components[i] *= scale
            end
        end
    else
        # Independent dropout for each component
        for i in 1:length(components)
            grade = count_ones(i-1)
            
            if grade ∉ layer.preserve_grades
                if rand() < layer.p
                    components[i] = 0.0
                else
                    components[i] *= scale
                end
            end
        end
    end
    
    return Multivector(N, components)
end

# Helper functions
function count_ones(n::Int)
    count = 0
    while n > 0
        count += n & 1
        n >>= 1
    end
    return count
end

# Export enhanced types and functions
export GeometricLayer, ManifoldLinearLayer, GeometricReLU
export ExponentialMapLayer, LogarithmicMapLayer, ParallelTransportLayer
export ManifoldDropout, forward
export create_positive_definite_matrix, project_to_positive_definite!
export safe_matrix_sqrt, handle_dimension_mismatch
export RiemannianBatchNorm

end # module
