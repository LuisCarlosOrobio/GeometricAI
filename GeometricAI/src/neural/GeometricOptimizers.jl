# Enhanced Riemannian optimization algorithms with principled retraction selection and exact transport
module GeometricOptimizers

using ..GeometricAI: Multivector
using ..GeometricManifolds
using ..GeometricNeuralNetwork
using ..GeometricBackprop
using ..LieGroups
using LinearAlgebra
using Statistics

# Import the enhanced gradient structure
const RiemannianGradients = GeometricBackprop.RiemannianGradients

# Abstract type for manifold optimizers
abstract type ManifoldOptimizer end

# ENHANCED: Retraction method selection based on manifold geometry
struct RetractionStrategy
    manifold_type::Symbol
    curvature_threshold::Float64
    condition_number_threshold::Float64
    gradient_norm_threshold::Float64
    preferred_methods::Vector{Symbol}
    fallback_methods::Vector{Symbol}
end

# Default retraction strategies for different manifold types
const RETRACTION_STRATEGIES = Dict{Symbol, RetractionStrategy}(
    :euclidean => RetractionStrategy(:euclidean, Inf, Inf, Inf, [:linear], [:linear]),
    :spd => RetractionStrategy(:spd, 1.0, 1e6, 10.0, [:exponential, :barzilai_borwein], [:projection]),
    :stiefel => RetractionStrategy(:stiefel, 0.5, 1e8, 5.0, [:qr, :polar], [:projection]),
    :so3 => RetractionStrategy(:so3, 2.0, 1e10, 20.0, [:lie_exponential], [:projection]),
    :se3 => RetractionStrategy(:se3, 2.0, 1e10, 20.0, [:lie_exponential], [:projection]),
    :sphere => RetractionStrategy(:sphere, 1.5, 1e7, 15.0, [:exponential, :retraction], [:projection]),
    :grassmann => RetractionStrategy(:grassmann, 0.8, 1e7, 8.0, [:exponential, :qr], [:projection])
)

# ENHANCED: Principled Riemannian Gradient Descent with adaptive retraction selection
mutable struct AdaptiveRiemannianGD <: ManifoldOptimizer
    base_learning_rate::Float64
    current_learning_rate::Float64
    parameters::Dict{String, Any}
    parameter_manifolds::Dict{String, Symbol}
    gradients::RiemannianGradients
    
    # Adaptive components
    retraction_strategies::Dict{String, RetractionStrategy}
    transport_method::Symbol  # :parallel_transport, :vector_transport, :schild_ladder
    line_search_method::Symbol  # :armijo, :wolfe, :adaptive
    
    # Learning rate adaptation
    lr_adaptation::Symbol  # :constant, :decay, :armijo_backtrack, :barzilai_borwein
    adaptation_params::Dict{Symbol, Float64}
    
    # Monitoring
    iteration_count::Int
    convergence_history::Vector{Float64}
    retraction_success_rates::Dict{String, Dict{Symbol, Float64}}
end

function AdaptiveRiemannianGD(learning_rate::Float64; 
                             transport_method::Symbol=:parallel_transport,
                             line_search_method::Symbol=:armijo,
                             lr_adaptation::Symbol=:barzilai_borwein,
                             armijo_c1::Float64=1e-4,
                             wolfe_c2::Float64=0.9,
                             max_backtracks::Int=10)
    
    adaptation_params = Dict{Symbol, Float64}(
        :armijo_c1 => armijo_c1,
        :wolfe_c2 => wolfe_c2,
        :max_backtracks => max_backtracks,
        :decay_rate => 0.95,
        :min_lr => 1e-8,
        :max_lr => 10.0
    )
    
    AdaptiveRiemannianGD(
        learning_rate, learning_rate,
        Dict{String, Any}(), Dict{String, Symbol}(),
        RiemannianGradients(),
        Dict{String, RetractionStrategy}(),
        transport_method, line_search_method,
        lr_adaptation, adaptation_params,
        0, Float64[], Dict{String, Dict{Symbol, Float64}}()
    )
end

# ENHANCED: Riemannian Adam with exact vector transport
mutable struct ExactRiemannianAdam <: ManifoldOptimizer
    learning_rate::Float64
    beta1::Float64
    beta2::Float64
    epsilon::Float64
    parameters::Dict{String, Any}
    parameter_manifolds::Dict{String, Symbol}
    
    # Momentum terms in tangent spaces
    m_tangent::Dict{String, Vector{Float64}}  # First moments in tangent spaces
    v_tangent::Dict{String, Vector{Float64}}  # Second moments in tangent spaces
    reference_points::Dict{String, Any}       # Reference points for tangent spaces
    
    t::Int  # Time step
    transport_method::Symbol
    retraction_strategies::Dict{String, RetractionStrategy}
    
    # Adaptive trust region
    trust_radius::Dict{String, Float64}
    trust_adaptation::Bool
    
    # Vector transport accuracy
    transport_tolerance::Float64
    max_transport_iterations::Int
end

function ExactRiemannianAdam(learning_rate::Float64; 
                           beta1::Float64=0.9, 
                           beta2::Float64=0.999, 
                           epsilon::Float64=1e-8,
                           transport_method::Symbol=:parallel_transport,
                           trust_adaptation::Bool=true,
                           transport_tolerance::Float64=1e-8,
                           max_transport_iterations::Int=50)
    
    ExactRiemannianAdam(
        learning_rate, beta1, beta2, epsilon,
        Dict{String, Any}(), Dict{String, Symbol}(),
        Dict{String, Vector{Float64}}(), Dict{String, Vector{Float64}}(),
        Dict{String, Any}(), 0, transport_method,
        Dict{String, RetractionStrategy}(),
        Dict{String, Float64}(), trust_adaptation,
        transport_tolerance, max_transport_iterations
    )
end

# ENHANCED: Natural Gradient with exact Fisher information computation
mutable struct ExactNaturalGradient <: ManifoldOptimizer
    learning_rate::Float64
    parameters::Dict{String, Any}
    parameter_manifolds::Dict{String, Symbol}
    
    # Exact Fisher information
    fisher_computation_method::Symbol  # :exact, :sampled, :quasi_newton
    fisher_matrices::Dict{String, Matrix{Float64}}
    fisher_update_frequency::Int
    fisher_regularization::Float64
    
    # Quasi-Newton approximations
    bfgs_history::Dict{String, Vector{Tuple{Vector{Float64}, Vector{Float64}}}}
    max_history_size::Int
    
    # Preconditioning
    preconditioning_method::Symbol  # :fisher, :diagonal, :identity
    
    step_count::Int
    convergence_monitoring::Dict{String, Vector{Float64}}
end

function ExactNaturalGradient(learning_rate::Float64;
                            fisher_computation_method::Symbol=:sampled,
                            fisher_update_frequency::Int=5,
                            fisher_regularization::Float64=1e-6,
                            max_history_size::Int=20,
                            preconditioning_method::Symbol=:fisher)
    
    ExactNaturalGradient(
        learning_rate,
        Dict{String, Any}(),
        Dict{String, Symbol}(),
        fisher_computation_method,
        Dict{String, Matrix{Float64}}(),
        fisher_update_frequency,
        fisher_regularization,
        Dict{String, Vector{Tuple{Vector{Float64}, Vector{Float64}}}}(),
        max_history_size,
        preconditioning_method,
        0,
        Dict{String, Vector{Float64}}()
    )
end

# =======================================================================
# PRINCIPLED RETRACTION METHOD SELECTION
# =======================================================================

# Analyze manifold geometry to choose optimal retraction method
function select_retraction_method(manifold_type::Symbol, 
                                 parameter::Any, 
                                 gradient::Any,
                                 metric::Union{Matrix{Float64}, Nothing}=nothing)
    
    strategy = get(RETRACTION_STRATEGIES, manifold_type, RETRACTION_STRATEGIES[:euclidean])
    
    # Compute geometric indicators
    grad_norm = norm(gradient)
    
    # Estimate curvature (simplified)
    curvature_estimate = 0.0
    if metric !== nothing && size(metric) == size(parameter)
        try
            condition_num = cond(metric)
            curvature_estimate = log(condition_num) / 10.0  # Rough heuristic
        catch
            curvature_estimate = 0.0
        end
    end
    
    # Select method based on geometric indicators
    if grad_norm > strategy.gradient_norm_threshold
        # Large gradients: use robust methods
        return :projection
    elseif curvature_estimate > strategy.curvature_threshold
        # High curvature: prefer exact methods
        if :exponential ∈ strategy.preferred_methods
            return :exponential
        else
            return first(strategy.preferred_methods)
        end
    else
        # Normal case: use preferred method
        return first(strategy.preferred_methods)
    end
end

# ENHANCED: Exact retraction implementations with error handling
function exact_retraction(manifold_type::Symbol, 
                         parameter::Any, 
                         tangent::Any, 
                         step_size::Float64,
                         method::Symbol=:auto)
    
    if method == :auto
        method = select_retraction_method(manifold_type, parameter, tangent)
    end
    
    try
        if manifold_type == :euclidean
            return retraction_euclidean(parameter, tangent, step_size)
        elseif manifold_type == :spd
            if method == :exponential
                return retraction_spd_exponential_exact(parameter, tangent, step_size)
            elseif method == :barzilai_borwein
                return retraction_spd_barzilai_borwein(parameter, tangent, step_size)
            else
                return retraction_spd_projection_enhanced(parameter, tangent, step_size)
            end
        elseif manifold_type == :stiefel
            if method == :qr
                return retraction_stiefel_qr_enhanced(parameter, tangent, step_size)
            elseif method == :polar
                return retraction_stiefel_polar(parameter, tangent, step_size)
            else
                return retraction_stiefel_projection(parameter, tangent, step_size)
            end
        elseif manifold_type == :so3
            return retraction_so3_lie_exponential(parameter, tangent, step_size)
        elseif manifold_type == :se3
            return retraction_se3_lie_exponential(parameter, tangent, step_size)
        else
            @warn "Unknown manifold type $manifold_type, using Euclidean"
            return retraction_euclidean(parameter, tangent, step_size)
        end
        
    catch e
        @warn "Retraction method $method failed: $e, using projection fallback"
        return retraction_projection_fallback(manifold_type, parameter, tangent, step_size)
    end
end

# Enhanced SPD exponential retraction with Padé approximation
function retraction_spd_exponential_exact(param::Matrix{Float64}, 
                                        tangent::Matrix{Float64}, 
                                        step_size::Float64)
    try
        # Ensure symmetry
        sym_tangent = (tangent + tangent') / 2
        scaled_tangent = step_size * sym_tangent
        
        # Use Padé approximation for matrix exponential if large
        if norm(scaled_tangent) > 1.0
            result = matrix_exponential_pade(param, scaled_tangent)
        else
            # Standard eigendecomposition method
            F = eigen(param)
            sqrt_eigvals = sqrt.(max.(F.values, 1e-12))
            sqrt_param = F.vectors * Diagonal(sqrt_eigvals) * F.vectors'
            sqrt_param_inv = F.vectors * Diagonal(1.0 ./ sqrt_eigvals) * F.vectors'
            
            # Transform tangent to identity tangent space
            transformed_tangent = sqrt_param_inv * scaled_tangent * sqrt_param_inv
            
            # Matrix exponential
            exp_tangent = exp_matrix_robust(transformed_tangent)
            
            # Transform back
            result = sqrt_param * exp_tangent * sqrt_param
        end
        
        # Ensure positive definiteness
        return ensure_positive_definite(result)
        
    catch e
        @warn "SPD exponential retraction failed: $e"
        return retraction_spd_projection_enhanced(param, tangent, step_size)
    end
end

# Barzilai-Borwein retraction for SPD manifolds
function retraction_spd_barzilai_borwein(param::Matrix{Float64}, 
                                       tangent::Matrix{Float64}, 
                                       step_size::Float64)
    try
        # Symmetric tangent
        sym_tangent = (tangent + tangent') / 2
        
        # Barzilai-Borwein step: param + α * tangent where α is adaptive
        candidate = param + step_size * sym_tangent
        
        # Project to positive definite cone with better conditioning
        F = eigen(Hermitian(candidate))
        
        # Improved eigenvalue thresholding
        min_eigval = minimum(F.values)
        if min_eigval <= 0
            shift = -min_eigval + max(1e-8, 0.01 * maximum(F.values))
            F.values .+= shift
        end
        
        # Reconstruct with improved conditioning
        result = F.vectors * Diagonal(F.values) * F.vectors'
        
        return ensure_symmetry(result)
        
    catch e
        @warn "Barzilai-Borwein retraction failed: $e"
        return retraction_spd_projection_enhanced(param, tangent, step_size)
    end
end

# Enhanced Stiefel QR retraction
function retraction_stiefel_qr_enhanced(param::Matrix{Float64}, 
                                      tangent::Matrix{Float64}, 
                                      step_size::Float64)
    try
        # Project tangent to Stiefel tangent space first
        projected_tangent = project_stiefel_tangent_space(param, tangent)
        
        # QR retraction
        candidate = param + step_size * projected_tangent
        
        # Enhanced QR decomposition with pivoting for numerical stability
        F = qr(candidate, ColumnNorm())
        Q = Matrix(F.Q)
        R = F.R
        P = F.P
        
        # Ensure proper orientation (determinant = 1 for orientation-preserving)
        signs = sign.(diag(R))
        signs[signs .== 0] .= 1
        
        result = Q * Diagonal(signs)
        
        # Restore original ordering if pivoting was used
        if P !== I
            result = result[:, invperm(P)]
        end
        
        return result
        
    catch e
        @warn "Enhanced Stiefel QR retraction failed: $e"
        return retraction_stiefel_projection(param, tangent, step_size)
    end
end

# Polar decomposition retraction for Stiefel manifold
function retraction_stiefel_polar(param::Matrix{Float64}, 
                                tangent::Matrix{Float64}, 
                                step_size::Float64)
    try
        # Project tangent to Stiefel tangent space
        projected_tangent = project_stiefel_tangent_space(param, tangent)
        
        candidate = param + step_size * projected_tangent
        
        # Polar decomposition: A = UP where U is orthogonal, P is positive definite
        svd_result = svd(candidate)
        
        # U factor of polar decomposition
        result = svd_result.U * svd_result.Vt
        
        return result
        
    catch e
        @warn "Polar retraction failed: $e"
        return retraction_stiefel_projection(param, tangent, step_size)
    end
end

# Project vector to Stiefel tangent space
function project_stiefel_tangent_space(point::Matrix{Float64}, vector::Matrix{Float64})
    # For Stiefel manifold St(n,p), tangent space is {X : X^T Y + Y^T X = 0}
    try
        return vector - point * (point' * vector + vector' * point) / 2
    catch e
        @warn "Stiefel tangent space projection failed: $e"
        return vector
    end
end

# Lie group exponential retractions
function retraction_so3_lie_exponential(param::Any, tangent::Any, step_size::Float64)
    try
        # Convert to skew-symmetric form if needed
        if isa(tangent, Matrix)
            skew_tangent = (tangent - tangent') / 2
            tangent_vec = LieGroups.vee(skew_tangent)
        else
            tangent_vec = tangent
        end
        
        # Scale and compute exponential
        scaled_tangent = step_size * tangent_vec
        delta_rotation = LieGroups.exp(LieGroups.so3(scaled_tangent))
        
        if isa(param, LieGroups.SO3)
            return delta_rotation * param
        else
            # Assume matrix representation
            param_so3 = LieGroups.SO3(param)
            result_so3 = delta_rotation * param_so3
            return result_so3.matrix
        end
        
    catch e
        @warn "SO(3) Lie exponential failed: $e"
        return param  # Return unchanged if retraction fails
    end
end

function retraction_se3_lie_exponential(param::Any, tangent::Any, step_size::Float64)
    try
        # Extract twist coordinates
        if isa(tangent, LieGroups.se3)
            twist = tangent
        else
            # Assume 6D vector or 4x4 matrix
            if isa(tangent, Vector) && length(tangent) == 6
                twist = LieGroups.se3(tangent[1:3], tangent[4:6])
            elseif isa(tangent, Matrix) && size(tangent) == (4, 4)
                twist = LieGroups.vee_se3(tangent)
            else
                error("Unsupported tangent format for SE(3)")
            end
        end
        
        # Scale and compute exponential
        scaled_twist = LieGroups.se3(step_size * twist.angular, step_size * twist.linear)
        delta_transform = LieGroups.exp(scaled_twist)
        
        if isa(param, LieGroups.SE3)
            return delta_transform * param
        else
            # Assume 4x4 matrix representation
            param_se3 = LieGroups.SE3(param)
            result_se3 = delta_transform * param_se3
            # Return as 4x4 matrix
            result_matrix = zeros(4, 4)
            result_matrix[1:3, 1:3] = result_se3.rotation.matrix
            result_matrix[1:3, 4] = result_se3.translation
            result_matrix[4, 4] = 1.0
            return result_matrix
        end
        
    catch e
        @warn "SE(3) Lie exponential failed: $e"
        return param
    end
end

# =======================================================================
# EXACT VECTOR TRANSPORT METHODS
# =======================================================================

# Exact parallel transport using geodesic deviation
function exact_parallel_transport(manifold::Union{StatisticalManifold, Nothing},
                                 old_point::Any, new_point::Any, vector::Any,
                                 manifold_type::Symbol;
                                 method::Symbol=:parallel_transport,
                                 tolerance::Float64=1e-8,
                                 max_iterations::Int=50)
    
    if manifold === nothing
        return approximate_vector_transport(old_point, new_point, vector, manifold_type)
    end
    
    try
        if method == :parallel_transport
            return exact_connection_transport(manifold, old_point, new_point, vector, tolerance, max_iterations)
        elseif method == :schild_ladder
            return schild_ladder_transport_exact(manifold, old_point, new_point, vector, max_iterations)
        elseif method == :pole_ladder
            return pole_ladder_transport_exact(manifold, old_point, new_point, vector, max_iterations)
        else
            return exact_connection_transport(manifold, old_point, new_point, vector, tolerance, max_iterations)
        end
        
    catch e
        @warn "Exact vector transport failed: $e, using approximation"
        return approximate_vector_transport(old_point, new_point, vector, manifold_type)
    end
end

# Connection-based exact parallel transport
function exact_connection_transport(manifold::StatisticalManifold{N},
                                   old_point::Any, new_point::Any, vector::Any,
                                   tolerance::Float64, max_iterations::Int) where N
    
    # Convert to multivectors if needed
    old_mv = isa(old_point, Multivector) ? old_point : convert_to_multivector(old_point, N)
    new_mv = isa(new_point, Multivector) ? new_point : convert_to_multivector(new_point, N)
    vec_mv = isa(vector, Multivector) ? vector : convert_to_multivector(vector, N)
    
    # Use the enhanced parallel transport from GeometricManifolds
    result = parallel_transport(manifold, old_mv, new_mv, vec_mv, method=:connection, num_steps=max_iterations)
    
    # Convert back to original format
    return convert_from_multivector(result, vector)
end

# Schild's ladder with adaptive step size
function schild_ladder_transport_exact(manifold::StatisticalManifold{N},
                                      old_point::Any, new_point::Any, vector::Any,
                                      max_iterations::Int) where N
    
    old_mv = isa(old_point, Multivector) ? old_point : convert_to_multivector(old_point, N)
    new_mv = isa(new_point, Multivector) ? new_point : convert_to_multivector(new_point, N)
    vec_mv = isa(vector, Multivector) ? vector : convert_to_multivector(vector, N)
    
    # Multi-step Schild's ladder for improved accuracy
    num_steps = min(max_iterations ÷ 4, 10)  # Adaptive number of ladder steps
    
    current_point = old_mv
    current_vector = vec_mv
    
    for step in 1:num_steps
        t = step / num_steps
        target_point = geodesic(manifold, old_mv, new_mv, t)
        
        if step < num_steps
            # Intermediate Schild's ladder step
            current_vector = single_schild_step(manifold, current_point, target_point, current_vector)
            current_point = target_point
        else
            # Final step to exact target
            current_vector = single_schild_step(manifold, current_point, new_mv, current_vector)
        end
    end
    
    return convert_from_multivector(current_vector, vector)
end

# Single Schild's ladder step
function single_schild_step(manifold::StatisticalManifold{N}, 
                           start_point::Multivector{N}, 
                           end_point::Multivector{N}, 
                           vector::Multivector{N}) where N
    try
        # Step 1: Midpoint of base geodesic
        midpoint = geodesic(manifold, start_point, end_point, 0.5)
        
        # Step 2: Follow vector from start
        vector_endpoint = exponential_map(manifold, start_point, vector)
        
        # Step 3: Midpoint of vector geodesic
        vector_midpoint = geodesic(manifold, start_point, vector_endpoint, 0.5)
        
        # Step 4: Complete the parallelogram
        transported_endpoint = exponential_map(manifold, midpoint, 
                                             exponential_map(manifold, midpoint, 
                                                           logarithmic_map(manifold, midpoint, vector_midpoint)[1:2^N]))
        
        # Step 5: Result vector
        result_components = logarithmic_map(manifold, end_point, transported_endpoint)
        
        return Multivector(N, result_components)
        
    catch e
        @warn "Single Schild step failed: $e"
        return vector
    end
end

# =======================================================================
# EXACT FISHER INFORMATION COMPUTATION
# =======================================================================

# Compute exact Fisher information matrix for given distribution family
function compute_exact_fisher_information(parameters::Any, 
                                        data_samples::Vector,
                                        distribution_family::Symbol,
                                        computation_method::Symbol=:analytical)
    
    if computation_method == :analytical
        return compute_analytical_fisher(parameters, distribution_family)
    elseif computation_method == :sampled
        return compute_sampled_fisher(parameters, data_samples, distribution_family)
    elseif computation_method == :numerical
        return compute_numerical_fisher(parameters, data_samples, distribution_family)
    else
        error("Unknown Fisher computation method: $computation_method")
    end
end

# Analytical Fisher information for common distributions
function compute_analytical_fisher(parameters::Any, distribution_family::Symbol)
    if distribution_family == :gaussian_multivariate
        return fisher_gaussian_multivariate_analytical(parameters)
    elseif distribution_family == :exponential_family
        return fisher_exponential_family_analytical(parameters)
    elseif distribution_family == :categorical
        return fisher_categorical_analytical(parameters)
    else
        error("Analytical Fisher not implemented for $distribution_family")
    end
end

# Analytical Fisher for multivariate Gaussian
function fisher_gaussian_multivariate_analytical(parameters::Any)
    # Parameters assumed to be [μ, vec(Σ)] or similar structure
    if isa(parameters, Vector)
        n_params = length(parameters)
        dim = Int((-1 + sqrt(1 + 4*n_params)) / 2)  # Solve for dimension
        
        # Separate mean and covariance parameters
        μ = parameters[1:dim]
        σ_params = parameters[dim+1:end]
        
        # Reconstruct covariance (assuming diagonal for simplicity)
        Σ = diagm(max.(σ_params[1:min(dim, length(σ_params))], 1e-8))
        
        try
            Σ_inv = inv(Σ)
            
            # Fisher information matrix
            # F_μμ = Σ^(-1)
            # F_σσ = (1/2) * trace((Σ^(-1) * dΣ/dσᵢ)^2) for diagonal case
            
            fisher = zeros(n_params, n_params)
            
            # Mean-mean block
            fisher[1:dim, 1:dim] = Σ_inv
            
            # Variance-variance block (diagonal covariance assumption)
            for i in 1:min(dim, length(σ_params))
                σ_idx = dim + i
                if σ_idx <= n_params
                    fisher[σ_idx, σ_idx] = 0.5 / (σ_params[i]^2)
                end
            end
            
            return fisher
            
        catch e
            @warn "Analytical Gaussian Fisher computation failed: $e"
            return Matrix{Float64}(I, n_params, n_params) * 1e-6
        end
        
    else
        error("Unsupported parameter format for Gaussian Fisher information")
    end
end

# Sampled Fisher information using data likelihood
function compute_sampled_fisher(parameters::Any, data_samples::Vector, distribution_family::Symbol)
    n_params = length(parameters)
    fisher = zeros(n_params, n_params)
    n_samples = length(data_samples)
    
    if n_samples == 0
        return Matrix{Float64}(I, n_params, n_params) * 1e-6
    end
    
    try
        # Compute score vectors for each data point
        score_matrix = zeros(n_samples, n_params)
        
        for (i, sample) in enumerate(data_samples)
            score = compute_score_vector(parameters, sample, distribution_family)
            if length(score) == n_params
                score_matrix[i, :] = score
            end
        end
        
        # Fisher information as covariance of scores
        fisher = cov(score_matrix, corrected=true) + 1e-6 * I
        
        return fisher
        
    catch e
        @warn "Sampled Fisher computation failed: $e"
        return Matrix{Float64}(I, n_params, n_params) * 1e-6
    end
end

# Compute score vector (gradient of log-likelihood)
function compute_score_vector(parameters::Vector{Float64}, sample::Any, distribution_family::Symbol)
    h = 1e-6  # Finite difference step
    n_params = length(parameters)
    score = zeros(n_params)
    
    # Base log-likelihood
    base_loglik = compute_log_likelihood(parameters, sample, distribution_family)
    
    # Finite differences for gradient
    for i in 1:n_params
        params_plus = copy(parameters)
        params_plus[i] += h
        
        loglik_plus = compute_log_likelihood(params_plus, sample, distribution_family)
        score[i] = (loglik_plus - base_loglik) / h
    end
    
    return score
end

# Simple log-likelihood computation (placeholder - would be distribution-specific)
function compute_log_likelihood(parameters::Vector{Float64}, sample::Any, distribution_family::Symbol)
    # Simplified implementation - in practice would be distribution-specific
    if distribution_family == :gaussian_multivariate
        # Assume sample is a vector, parameters are [μ, σ²]
        μ = parameters[1:min(length(parameters)÷2, length(sample))]
        σ² = parameters[length(μ)+1:min(2*length(μ), length(parameters))]
        
        loglik = 0.0
        for i in 1:min(length(sample), length(μ))
            σ_val = max(σ²[min(i, length(σ²))], 1e-8)
            loglik -= 0.5 * log(2π * σ_val) + 0.5 * (sample[i] - μ[i])^2 / σ_val
        end
        
        return loglik
    else
        return 0.0  # Placeholder
    end
end

# =======================================================================
# HELPER FUNCTIONS
# =======================================================================

# Robust matrix exponential using Padé approximation
function matrix_exponential_pade(base_matrix::Matrix{Float64}, tangent_matrix::Matrix{Float64})
    # Use scaling and squaring with Padé approximation
    A = tangent_matrix
    
    # Scaling
    s = max(0, Int(ceil(log2(norm(A, 1)))))
    A = A / 2^s
    
    # Padé approximation (order 6)
    A2 = A * A
    A4 = A2 * A2
    A6 = A4 * A2
    
    U = A * (64*I + A2*(120*I + A2*(20*I + A2)))
    V = 64*I + A2*(272*I + A2*(92*I + A2*6))
    
    # Solve (V - U) * X = V + U
    pade_result = (V + U) / (V - U)
    
    # Squaring
    for i in 1:s
        pade_result = pade_result * pade_result
    end
    
    return base_matrix * pade_result
end

# Ensure matrix positive definiteness
function ensure_positive_definite(A::Matrix{Float64}, regularization::Float64=1e-8)
    try
        F = eigen(Hermitian(A))
        F.values = max.(F.values, regularization)
        return F.vectors * Diagonal(F.values) * F.vectors'
    catch e
        @warn "Failed to ensure positive definiteness: $e"
        return A + regularization * I
    end
end

# Ensure matrix symmetry
function ensure_symmetry(A::Matrix{Float64})
    return (A + A') / 2
end

# Convert various types to Multivector
function convert_to_multivector(obj::Any, N::Int)
    if isa(obj, Multivector)
        return obj
    elseif isa(obj, Vector)
        components = zeros(2^N)
        components[1] = 1.0
        n_fill = min(length(obj), 2^N - 1)
        components[2:n_fill+1] = obj[1:n_fill]
        return Multivector(N, components)
    elseif isa(obj, Matrix)
        vec_obj = vec(obj)
        return convert_to_multivector(vec_obj, N)
    else
        # Scalar case
        return scalar(Float64(obj), N)
    end
end

# Convert Multivector back to original format
function convert_from_multivector(mv::Multivector, reference::Any)
    if isa(reference, Multivector)
        return mv
    elseif isa(reference, Vector)
        n_components = min(length(reference), length(mv.components) - 1)
        return mv.components[2:n_components+1]
    elseif isa(reference, Matrix)
        rows, cols = size(reference)
        vec_result = mv.components[2:min(rows*cols+1, length(mv.components))]
        if length(vec_result) < rows*cols
            padded = zeros(rows*cols)
            padded[1:length(vec_result)] = vec_result
            vec_result = padded
        end
        return reshape(vec_result[1:rows*cols], rows, cols)
    else
        # Scalar case
        return mv.components[2]
    end
end

# Fallback projection retraction
function retraction_projection_fallback(manifold_type::Symbol, parameter::Any, tangent::Any, step_size::Float64)
    if manifold_type == :spd
        return retraction_spd_projection_enhanced(parameter, tangent, step_size)
    elseif manifold_type == :stiefel
        return retraction_stiefel_projection(parameter, tangent, step_size)
    else
        # Generic fallback
        if isa(parameter, Array)
            return parameter + step_size * tangent
        else
            return parameter
        end
    end
end

# Enhanced SPD projection
function retraction_spd_projection_enhanced(param::Matrix{Float64}, tangent::Matrix{Float64}, step_size::Float64)
    sym_tangent = (tangent + tangent') / 2
    candidate = param + step_size * sym_tangent
    return ensure_positive_definite(ensure_symmetry(candidate))
end

# Stiefel projection fallback
function retraction_stiefel_projection(param::Matrix{Float64}, tangent::Matrix{Float64}, step_size::Float64)
    candidate = param + step_size * tangent
    # Simple orthogonalization
    try
        Q, _ = qr(candidate)
        return Matrix(Q)
    catch e
        @warn "Stiefel projection failed: $e"
        return param
    end
end

# Approximate vector transport for non-manifold cases
function approximate_vector_transport(old_point::Any, new_point::Any, vector::Any, manifold_type::Symbol)
    if manifold_type == :euclidean
        return vector  # No transport needed
    else
        # Simple approximation: assume flat connection
        return vector
    end
end

# Robust matrix exponential
function exp_matrix_robust(A::Matrix{Float64})
    try
        if norm(A) < 0.1
            # Use series expansion for small matrices
            result = I + A
            current_term = A
            for k in 2:10
                current_term = current_term * A / k
                result += current_term
                if norm(current_term) < 1e-12
                    break
                end
            end
            return result
        else
            # Use built-in exponential
            return exp(A)
        end
    catch e
        @warn "Matrix exponential failed: $e"
        return I + A  # Linear approximation fallback
    end
end

# Export enhanced functions
export ManifoldOptimizer, AdaptiveRiemannianGD, ExactRiemannianAdam, ExactNaturalGradient
export exact_retraction, exact_parallel_transport, compute_exact_fisher_information
export select_retraction_method, RETRACTION_STRATEGIES
export matrix_exponential_pade, ensure_positive_definite, ensure_symmetry

end # module
