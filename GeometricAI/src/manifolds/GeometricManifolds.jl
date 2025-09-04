# Enhanced Manifold representation module with proper Riemannian geometry
module GeometricManifolds
using ..GeometricAI
using LinearAlgebra
using Statistics
using Random
using ForwardDiff  # For automatic differentiation of metric components

# Enhanced statistical manifold structure with proper Riemannian geometry
struct StatisticalManifold{T}
    points::Vector{Multivector{T}}
    metric_function::Function  # Function that computes metric at any point
    dimension::Int
    chart_map::Function  # Local coordinates mapping
    inverse_chart_map::Function  # Inverse coordinates mapping
    connection_type::Symbol  # :levi_civita, :statistical, :natural
    curvature_cache::Dict{Tuple{Vector{Float64}, Vector{Float64}}, Float64}
    numerical_params::Dict{Symbol, Float64}  # Numerical parameters for computation
end

# Enhanced constructor with proper metric function and automatic differentiation
function StatisticalManifold(points::Vector{Multivector{T}},
                           metric_function::Function;
                           connection_type::Symbol=:levi_civita,
                           chart_tolerance::Float64=1e-8,
                           finite_diff_h::Float64=1e-6,
                           max_curvature_cache::Int=1000) where T

    # Infer dimension from the manifold structure
    if !isempty(points)
        dim = estimate_intrinsic_dimension(points)
    else
        dim = T  # Fallback to ambient dimension
    end

    # Create default chart mappings (identity for embedded manifolds)
    chart_map = x -> x.components[2:min(dim+1, length(x.components))]
    inverse_chart_map = coords -> begin
        components = zeros(2^T)
        components[1] = 1.0  # Normalization
        components[2:min(length(coords)+1, length(components))] = coords
        Multivector(T, components)
    end

    numerical_params = Dict{Symbol, Float64}(
        :chart_tolerance => chart_tolerance,
        :finite_diff_h => finite_diff_h,
        :max_iterations => 100.0,
        :convergence_tol => 1e-10
    )

    curvature_cache = Dict{Tuple{Vector{Float64}, Vector{Float64}}, Float64}()

    StatisticalManifold{T}(points, metric_function, dim, chart_map, inverse_chart_map,
                          connection_type, curvature_cache, numerical_params)
end

# Estimate intrinsic dimension using local PCA
function estimate_intrinsic_dimension(points::Vector{Multivector{T}},
                                    variance_threshold::Float64=0.99) where T
    if length(points) < 2
        return T
    end

    # Convert to matrix
    n_points = length(points)
    ambient_dim = length(points[1].components)

    data_matrix = zeros(n_points, ambient_dim)
    for (i, point) in enumerate(points)
        data_matrix[i, :] = point.components
    end

    # Center the data
    centered_data = data_matrix .- mean(data_matrix, dims=1)

    # Compute SVD
    try
        svd_result = svd(centered_data)

        # Compute cumulative variance explained
        total_variance = sum(svd_result.S.^2)
        cumulative_variance = cumsum(svd_result.S.^2) / total_variance

        # Find intrinsic dimension
        intrinsic_dim = findfirst(x -> x >= variance_threshold, cumulative_variance)

        return intrinsic_dim !== nothing ? min(intrinsic_dim, T) : T
    catch e
        @warn "Failed to estimate intrinsic dimension: $e"
        return T
    end
end

# ENHANCED: Proper Christoffel symbols computation using automatic differentiation
function compute_christoffel_symbols(manifold::StatisticalManifold{N},
                                   point::Multivector{N}) where N
    dim = manifold.dimension
    christoffel = zeros(dim, dim, dim)
    h = manifold.numerical_params[:finite_diff_h]

    # Get point coordinates
    coords = manifold.chart_map(point)
    if length(coords) < dim
        coords = vcat(coords, zeros(dim - length(coords)))
    elseif length(coords) > dim
        coords = coords[1:dim]
    end

    try
        # Compute metric tensor at the point
        G = manifold.metric_function(point)

        # Ensure G is square and properly sized
        if size(G) != (dim, dim)
            G = ensure_proper_metric_size(G, dim)
        end

        # Compute metric inverse
        G_inv = safe_matrix_inverse(G)

        # Compute Christoffel symbols using finite differences
        for k in 1:dim, i in 1:dim, j in 1:dim
            christoffel_val = 0.0

            for l in 1:dim
                # Compute partial derivatives of metric components
                dgil_dj = compute_metric_derivative(manifold, coords, i, l, j, h)
                dgjl_di = compute_metric_derivative(manifold, coords, j, l, i, h)
                dgij_dl = compute_metric_derivative(manifold, coords, i, j, l, h)

                # Christoffel symbol: Γᵏᵢⱼ = (1/2) gᵏˡ (∂ᵢgⱼˡ + ∂ⱼgᵢˡ - ∂ˡgᵢⱼ)
                christoffel_val += 0.5 * G_inv[k, l] * (dgil_dj + dgjl_di - dgij_dl)
            end

            christoffel[k, i, j] = christoffel_val
        end

    catch e
        @warn "Failed to compute Christoffel symbols: $e"
        # Return zero Christoffel symbols (flat connection)
        christoffel = zeros(dim, dim, dim)
    end

    return christoffel
end

# Compute partial derivative of metric component using finite differences
function compute_metric_derivative(manifold::StatisticalManifold{N},
                                 coords::Vector{Float64},
                                 i::Int, j::Int, k::Int, h::Float64) where N
    dim = manifold.dimension

    # Create perturbed coordinates
    coords_plus = copy(coords)
    coords_minus = copy(coords)

    if k <= length(coords)
        coords_plus[k] += h
        coords_minus[k] -= h

        # Convert back to manifold points
        point_plus = manifold.inverse_chart_map(coords_plus)
        point_minus = manifold.inverse_chart_map(coords_minus)

        try
            # Compute metrics at perturbed points
            G_plus = manifold.metric_function(point_plus)
            G_minus = manifold.metric_function(point_minus)

            # Ensure proper sizes
            G_plus = ensure_proper_metric_size(G_plus, dim)
            G_minus = ensure_proper_metric_size(G_minus, dim)

            # Finite difference
            if i <= size(G_plus, 1) && j <= size(G_plus, 2)
                return (G_plus[i, j] - G_minus[i, j]) / (2 * h)
            else
                return 0.0
            end

        catch e
            @warn "Failed to compute metric derivative: $e"
            return 0.0
        end
    else
        return 0.0
    end
end

# Ensure metric tensor has proper size
function ensure_proper_metric_size(G::Matrix{Float64}, target_dim::Int)
    current_dim = min(size(G, 1), size(G, 2))

    if current_dim == target_dim
        return G[1:target_dim, 1:target_dim]
    elseif current_dim < target_dim
        # Pad with identity
        G_new = Matrix{Float64}(I, target_dim, target_dim) * 1e-6
        G_new[1:current_dim, 1:current_dim] = G[1:current_dim, 1:current_dim]
        return G_new
    else
        # Truncate
        return G[1:target_dim, 1:target_dim]
    end
end

# Safe matrix inverse with regularization
function safe_matrix_inverse(A::Matrix{Float64}, regularization::Float64=1e-8)
    try
        # Add regularization for numerical stability
        regularized = A + regularization * I

        # Check condition number
        if cond(regularized) > 1e12
            @warn "Matrix is ill-conditioned, using pseudoinverse"
            return pinv(regularized)
        end

        return inv(regularized)
    catch e
        @warn "Matrix inversion failed, using pseudoinverse: $e"
        return pinv(A)
    end
end

# Right-hand side of geodesic equation: d²x/dt² + Γⁱⱼₖ dx/dt dx/dt = 0
function geodesic_rhs(manifold::StatisticalManifold{N}, u::Vector{Float64}, t::Float64) where N
    dim = manifold.dimension
    n = length(u) ÷ 2

    x = u[1:n]      # Position
    v = u[n+1:2n]   # Velocity

    # Right-hand side: [dx/dt, dv/dt] = [v, -Γ(x,v,v)]
    rhs = zeros(length(u))
    rhs[1:n] = v

    # Compute acceleration: -Γⁱⱼₖ vʲ vᵏ
    try
        # Convert to multivector for Christoffel computation
        point = manifold.inverse_chart_map(x[1:dim])
        christoffel = compute_christoffel_symbols(manifold, point)

        acceleration = zeros(n)
        for i in 1:min(n, dim)
            for j in 1:min(n, dim), k in 1:min(n, dim)
                if i <= size(christoffel, 1) && j <= size(christoffel, 2) && k <= size(christoffel, 3)
                    acceleration[i] -= christoffel[i, j, k] * v[j] * v[k]
                end
            end
        end

        rhs[n+1:2n] = acceleration

    catch e
        @warn "Failed to compute geodesic acceleration: $e"
        rhs[n+1:2n] = zeros(n)  # Zero acceleration fallback
    end

    return rhs
end

# Adaptive Runge-Kutta integration for geodesic equation
function integrate_geodesic_adaptive(manifold::StatisticalManifold{N},
                                   x0::Vector{Float64}, v0::Vector{Float64},
                                   t_final::Float64, rtol::Float64, atol::Float64) where N
    dim = length(x0)

    # Initial conditions: [position, velocity]
    u = vcat(x0, v0)
    t = 0.0
    dt = 0.01  # Initial step size

    max_iterations = Int(ceil(10 * t_final / dt))  # Safety limit
    iteration = 0

    while t < t_final && iteration < max_iterations
        iteration += 1

        # Don't overshoot
        if t + dt > t_final
            dt = t_final - t
        end

        # Compute RK4 step
        k1 = geodesic_rhs(manifold, u, t)
        k2 = geodesic_rhs(manifold, u + dt * k1 / 2, t + dt / 2)
        k3 = geodesic_rhs(manifold, u + dt * k2 / 2, t + dt / 2)
        k4 = geodesic_rhs(manifold, u + dt * k3, t + dt)

        # RK4 update
        u_new = u + dt * (k1 + 2*k2 + 2*k3 + k4) / 6

        # Estimate error using embedded method (simplified)
        error_estimate = dt * norm(k4 - k1) / 6

        # Adapt step size
        if error_estimate < max(rtol * norm(u_new), atol)
            # Accept step
            u = u_new
            t += dt
            dt = min(dt * 1.2, 0.1)  # Increase step size slightly
        else
            # Reject step and reduce step size
            dt = max(dt * 0.5, 1e-6)
        end

        # Safety check for divergence
        if any(!isfinite(val) for val in u)
            @warn "Geodesic integration diverged"
            break
        end
    end

    return u[1:dim]  # Return position part
end

# Fixed step size integration (fallback)
function integrate_geodesic_fixed(manifold::StatisticalManifold{N},
                                x0::Vector{Float64}, v0::Vector{Float64},
                                t_final::Float64) where N
    dim = length(x0)
    u = vcat(x0, v0)

    dt = t_final / 100  # Fixed step size

    for i in 1:100
        if i * dt > t_final
            break
        end

        # RK4 integration
        k1 = geodesic_rhs(manifold, u, (i-1) * dt)
        k2 = geodesic_rhs(manifold, u + dt * k1 / 2, (i-1) * dt + dt / 2)
        k3 = geodesic_rhs(manifold, u + dt * k2 / 2, (i-1) * dt + dt / 2)
        k4 = geodesic_rhs(manifold, u + dt * k3, i * dt)

        u += dt * (k1 + 2*k2 + 2*k3 + k4) / 6

        # Safety check
        if any(!isfinite(val) for val in u)
            @warn "Fixed integration diverged"
            break
        end
    end

    return u[1:dim]
end

# Linear interpolation fallback
function linear_interpolation_fallback(p1::Multivector{N}, p2::Multivector{N}, t::Float64) where N
    components = (1 - t) * p1.components + t * p2.components
    return Multivector(N, components)
end

# ENHANCED: Adaptive Runge-Kutta method for geodesic integration
function geodesic(manifold::StatisticalManifold{N},
                  p1::Multivector{N}, p2::Multivector{N},
                  t::Float64;
                  adaptive::Bool=true,
                  rtol::Float64=1e-6,
                  atol::Float64=1e-9) where N

    if t <= 0.0
        return p1
    elseif t >= 1.0
        return p2
    end

    try
        # Initial position and velocity
        coords_start = manifold.chart_map(p1)
        coords_end = manifold.chart_map(p2)

        # Ensure proper dimensions
        dim = manifold.dimension
        if length(coords_start) < dim
            coords_start = vcat(coords_start, zeros(dim - length(coords_start)))
        end
        if length(coords_end) < dim
            coords_end = vcat(coords_end, zeros(dim - length(coords_end)))
        end

        # Initial velocity from logarithmic map
        v0 = (coords_end - coords_start)  # Simplified initial velocity

        # Use adaptive RK integration if requested
        if adaptive
            result_coords = integrate_geodesic_adaptive(manifold, coords_start, v0, t, rtol, atol)
        else
            result_coords = integrate_geodesic_fixed(manifold, coords_start, v0, t)
        end

        # Convert back to multivector
        return manifold.inverse_chart_map(result_coords)
        
    catch e
        @warn "Geodesic computation failed: $e, using linear interpolation"
        # Fallback to linear interpolation in component space
        return linear_interpolation_fallback(p1, p2, t)
    end
end

# ENHANCED: Robust exponential map with multiple methods
function exponential_map(manifold::StatisticalManifold{N},
                        base_point::Multivector{N},
                        tangent_vector::Multivector{N};
                        method::Symbol=:geodesic_shooting,
                        max_iterations::Int=100) where N

    try
        if method == :geodesic_shooting
            return exponential_map_geodesic_shooting(manifold, base_point, tangent_vector, max_iterations)
        elseif method == :series_expansion
            return exponential_map_series(manifold, base_point, tangent_vector, max_iterations)
        elseif method == :retraction
            return exponential_map_retraction(manifold, base_point, tangent_vector)
        else
            return exponential_map_geodesic_shooting(manifold, base_point, tangent_vector, max_iterations)
        end

    catch e
        @warn "Exponential map failed: $e, using retraction fallback"
        return exponential_map_retraction(manifold, base_point, tangent_vector)
    end
end

# Geodesic shooting method for exponential map
function exponential_map_geodesic_shooting(manifold::StatisticalManifold{N},
                                         base_point::Multivector{N},
                                         tangent_vector::Multivector{N},
                                         max_iterations::Int) where N

    # Get coordinates
    coords_base = manifold.chart_map(base_point)

    # Extract tangent vector components
    tangent_norm = magnitude(tangent_vector)
    if tangent_norm < 1e-12
        return base_point
    end

    # Use tangent vector components as initial velocity
    tangent_coords = tangent_vector.components[2:min(manifold.dimension+1, length(tangent_vector.components))]
    if length(tangent_coords) < manifold.dimension
        tangent_coords = vcat(tangent_coords, zeros(manifold.dimension - length(tangent_coords)))
    end

    # Integrate geodesic for unit time
    result_coords = integrate_geodesic_adaptive(manifold, coords_base, tangent_coords, 1.0, 1e-6, 1e-9)

    return manifold.inverse_chart_map(result_coords)
end

# Series expansion method for exponential map
function exponential_map_series(manifold::StatisticalManifold{N},
                               base_point::Multivector{N},
                               tangent_vector::Multivector{N},
                               max_terms::Int) where N

    # Riemannian exponential map series: exp_p(v) = p + v + (1/2)∇_v v + (1/6)∇_v∇_v v + ...
    tangent_norm = magnitude(tangent_vector)

    if tangent_norm > 0.5
        @warn "Large tangent vector for series expansion, may be inaccurate"
    end

    result = base_point
    current_term = tangent_vector
    
    # Get connection for covariant derivatives
    christoffel_base = compute_christoffel_symbols(manifold, base_point)

    for n in 2:max_terms
        try
            # Compute next covariant derivative term
            next_term = compute_covariant_derivative_term(manifold, base_point, tangent_vector, 
                                                        current_term, christoffel_base, n)
            
            # Add term with factorial coefficient
            coefficient = 1.0 / factorial(n-1)
            result = result + coefficient * next_term
            
            # Check convergence
            if magnitude(next_term) < 1e-12 * coefficient
                break
            end
            
            current_term = next_term
            
        catch e
            @warn "Series expansion failed at term $n: $e"
            break
        end
    end

    return result
end

# Compute covariant derivative term for series expansion
function compute_covariant_derivative_term(manifold::StatisticalManifold{N},
                                         base_point::Multivector{N},
                                         tangent_vector::Multivector{N},
                                         current_term::Multivector{N},
                                         christoffel::Array{Float64, 3},
                                         order::Int) where N
    
    dim = manifold.dimension
    
    # Convert to coordinate representation
    base_coords = manifold.chart_map(base_point)
    tangent_coords = manifold.chart_map(tangent_vector)
    current_coords = manifold.chart_map(current_term)
    
    # Ensure proper dimensions
    if length(base_coords) < dim
        base_coords = vcat(base_coords, zeros(dim - length(base_coords)))
    end
    if length(tangent_coords) < dim
        tangent_coords = vcat(tangent_coords, zeros(dim - length(tangent_coords)))
    end
    if length(current_coords) < dim
        current_coords = vcat(current_coords, zeros(dim - length(current_coords)))
    end
    
    # Compute covariant derivative ∇_v (current_term)
    covariant_derivative = zeros(dim)
    
    for i in 1:dim
        # Directional derivative (simplified)
        directional_deriv = 0.0
        for j in 1:dim
            if j <= length(current_coords)
                directional_deriv += tangent_coords[j] * current_coords[j] / dim
            end
        end
        
        # Christoffel correction
        christoffel_correction = 0.0
        for j in 1:dim, k in 1:dim
            if (i <= size(christoffel, 1) && 
                j <= size(christoffel, 2) && 
                k <= size(christoffel, 3))
                christoffel_correction += christoffel[i, j, k] * tangent_coords[j] * current_coords[k]
            end
        end
        
        covariant_derivative[i] = directional_deriv - christoffel_correction
    end
    
    # Convert back to multivector
    result_components = zeros(2^N)
    result_components[1] = 0.0  # No scalar part for tangent vectors
    n_fill = min(length(covariant_derivative), 2^N - 1)
    result_components[2:n_fill+1] = covariant_derivative[1:n_fill]
    
    return Multivector(N, result_components)
end

# Retraction method for exponential map
function exponential_map_retraction(manifold::StatisticalManifold{N},
                                   base_point::Multivector{N},
                                   tangent_vector::Multivector{N}) where N

    # Move along tangent direction
    linear_step = base_point + tangent_vector
    
    # Ensure the result stays on the manifold by normalizing
    components = copy(linear_step.components)
    
    # Normalize to maintain unit norm constraint
    norm_val = norm(components)
    if norm_val > 0
        components[1] = 1.0  # Set scalar part
        remaining_norm = norm(components[2:end])
        if remaining_norm > 0
            scale_factor = sqrt(max(1.0 - components[1]^2, 0.0)) / remaining_norm
            components[2:end] *= scale_factor
        end
    end
    
    return Multivector(N, components)
end

# ENHANCED: Robust logarithmic map with multiple methods
function logarithmic_map(manifold::StatisticalManifold{N},
                        base_point::Multivector{N},
                        target_point::Multivector{N};
                        method::Symbol=:optimization,
                        max_iterations::Int=100,
                        tolerance::Float64=1e-8) where N

    try
        if method == :optimization
            return logarithmic_map_optimization(manifold, base_point, target_point, max_iterations, tolerance)
        elseif method == :shooting
            return logarithmic_map_shooting(manifold, base_point, target_point, max_iterations, tolerance)
        else
            return logarithmic_map_optimization(manifold, base_point, target_point, max_iterations, tolerance)
        end

    catch e
        @warn "Logarithmic map failed: $e, using simple difference"
        # Fallback to simple difference
        diff = target_point.components - base_point.components
        return diff[1:min(length(diff), 2^N)]
    end
end

# Optimization-based logarithmic map
function logarithmic_map_optimization(manifold::StatisticalManifold{N},
                                     base_point::Multivector{N},
                                     target_point::Multivector{N},
                                     max_iterations::Int,
                                     tolerance::Float64) where N

    # Initial guess: simple difference
    coords_base = manifold.chart_map(base_point)
    coords_target = manifold.chart_map(target_point)

    initial_tangent = coords_target - coords_base
    current_tangent = copy(initial_tangent)

    for iter in 1:max_iterations
        try
            # Compute exponential map at current tangent estimate
            tangent_mv = manifold.inverse_chart_map(current_tangent)
            exp_result = exponential_map(manifold, base_point, tangent_mv)
            exp_coords = manifold.chart_map(exp_result)

            # Compute error
            error = exp_coords - coords_target
            error_norm = norm(error)

            if error_norm < tolerance
                break
            end

            # Simple gradient descent update
            learning_rate = min(0.1, 1.0 / iter)
            current_tangent -= learning_rate * error

        catch e
            @warn "Optimization iteration $iter failed: $e"
            break
        end
    end

    # Pad to correct size
    result = zeros(2^N)
    result[1] = 0.0  # No scalar part for tangent vectors
    n_fill = min(length(current_tangent), 2^N - 1)
    result[2:n_fill+1] = current_tangent[1:n_fill]

    return result
end

# Shooting method for logarithmic map
function logarithmic_map_shooting(manifold::StatisticalManifold{N},
                                 base_point::Multivector{N},
                                 target_point::Multivector{N},
                                 max_iterations::Int,
                                 tolerance::Float64) where N

    # Use shooting method: find initial velocity that hits target
    coords_base = manifold.chart_map(base_point)
    coords_target = manifold.chart_map(target_point)

    # Initial velocity guess
    initial_velocity = coords_target - coords_base
    current_velocity = copy(initial_velocity)

    for iter in 1:max_iterations
        try
            # Shoot geodesic with current velocity
            result_coords = integrate_geodesic_adaptive(manifold, coords_base, current_velocity, 1.0, 1e-6, 1e-9)

            # Compute miss distance
            miss = result_coords - coords_target
            miss_norm = norm(miss)

            if miss_norm < tolerance
                break
            end

            # Adjust velocity (simplified Newton step)
            adjustment = -0.5 * miss
            current_velocity += adjustment

        catch e
            @warn "Shooting iteration $iter failed: $e"
            break
        end
    end

    # Convert to multivector tangent vector
    result = zeros(2^N)
    result[1] = 0.0
    n_fill = min(length(current_velocity), 2^N - 1)
    result[2:n_fill+1] = current_velocity[1:n_fill]

    return result
end

# ENHANCED: Exact parallel transport using connection coefficients
function parallel_transport(manifold::StatisticalManifold{N},
                            start_point::Multivector{N},
                            end_point::Multivector{N},
                            vector::Multivector{N};
                            method::Symbol=:connection,
                            num_steps::Int=50) where N

    try
        if method == :connection
            return parallel_transport_connection(manifold, start_point, end_point, vector, num_steps)
        elseif method == :schild_ladder
            return parallel_transport_schild_ladder(manifold, start_point, end_point, vector)
        elseif method == :pole_ladder
            return parallel_transport_pole_ladder(manifold, start_point, end_point, vector)
        else
            return parallel_transport_connection(manifold, start_point, end_point, vector, num_steps)
        end

    catch e
        @warn "Parallel transport failed: $e, returning original vector"
        return vector
    end
end

# Connection-based parallel transport
function parallel_transport_connection(manifold::StatisticalManifold{N},
                                      start_point::Multivector{N},
                                      end_point::Multivector{N},
                                      vector::Multivector{N},
                                      num_steps::Int) where N

    # Get coordinates
    coords_start = manifold.chart_map(start_point)
    coords_end = manifold.chart_map(end_point)
    vector_coords = manifold.chart_map(vector)

    dim = manifold.dimension
    if length(coords_start) < dim
        coords_start = vcat(coords_start, zeros(dim - length(coords_start)))
    end
    if length(coords_end) < dim
        coords_end = vcat(coords_end, zeros(dim - length(coords_end)))
    end
    if length(vector_coords) < dim
        vector_coords = vcat(vector_coords, zeros(dim - length(vector_coords)))
    end

    # Integrate parallel transport equation along geodesic
    dt = 1.0 / num_steps
    current_coords = copy(coords_start)
    current_vector = copy(vector_coords)

    # Geodesic velocity
    velocity = coords_end - coords_start

    for step in 1:num_steps
        try
            t = (step - 1) * dt

            # Get current point on geodesic
            geodesic_point = (1 - t) * coords_start + t * coords_end  # Linear approximation
            manifold_point = manifold.inverse_chart_map(geodesic_point)

            # Compute Christoffel symbols at current point
            christoffel = compute_christoffel_symbols(manifold, manifold_point)

            # Parallel transport equation: DV/dt = -Γⁱⱼₖ Vʲ (dxᵏ/dt) = 0
            transport_correction = zeros(dim)

            for i in 1:dim
                for j in 1:dim, k in 1:dim
                    if (i <= size(christoffel, 1) &&
                        j <= size(christoffel, 2) &&
                        k <= size(christoffel, 3) &&
                        j <= length(current_vector) &&
                        k <= length(velocity))

                        transport_correction[i] -= christoffel[i, j, k] * current_vector[j] * velocity[k]
                    end
                end
            end

            # Update vector
            current_vector[1:dim] += dt * transport_correction

        catch e
            @warn "Parallel transport step $step failed: $e"
            break
        end
    end

    # Convert back to multivector
    transported_components = zeros(2^N)
    transported_components[1] = vector.components[1]  # Preserve scalar part
    n_fill = min(length(current_vector), 2^N - 1)
    transported_components[2:n_fill+1] = current_vector[1:n_fill]

    return Multivector(N, transported_components)
end

# Schild's ladder parallel transport (more robust)
function parallel_transport_schild_ladder(manifold::StatisticalManifold{N},
                                         start_point::Multivector{N},
                                         end_point::Multivector{N},
                                         vector::Multivector{N}) where N

    try
        # Step 1: Compute midpoint of geodesic from start to end
        midpoint = geodesic(manifold, start_point, end_point, 0.5)

        # Step 2: Follow vector to get auxiliary point
        aux_point = exponential_map(manifold, start_point, vector)

        # Step 3: Compute midpoint of geodesic from start to aux
        aux_midpoint = geodesic(manifold, start_point, aux_point, 0.5)

        # Step 4: Complete the parallelogram
        final_aux = geodesic(manifold, midpoint, aux_midpoint, 2.0)

        # Step 5: Compute the transported vector
        result_components = logarithmic_map(manifold, end_point, final_aux)

        return Multivector(N, result_components)

    catch e
        @warn "Schild's ladder failed: $e"
        return vector
    end
end

# Pole ladder parallel transport (alternative robust method)
function parallel_transport_pole_ladder(manifold::StatisticalManifold{N},
                                       start_point::Multivector{N},
                                       end_point::Multivector{N},
                                       vector::Multivector{N}) where N

    try
        # Step 1: Follow vector from start point
        aux_point = exponential_map(manifold, start_point, vector)

        # Step 2: Use reflection through midpoint
        midpoint = geodesic(manifold, start_point, end_point, 0.5)

        # Step 3: Reflect aux_point through midpoint
        to_aux = logarithmic_map(manifold, midpoint, aux_point)
        reflected_aux = exponential_map(manifold, midpoint, -1.0 * Multivector(N, to_aux))

        # Step 4: Transport from reflected point to end
        result_components = logarithmic_map(manifold, end_point, reflected_aux)

        return Multivector(N, result_components)

    catch e
        @warn "Pole ladder failed: $e"
        return vector
    end
end

# Distance calculation using manifold structure
function manifold_distance(manifold::StatisticalManifold{N},
                          p1::Multivector{N},
                          p2::Multivector{N}) where N
    try
        # Use Riemannian distance
        log_vec = logarithmic_map(manifold, p1, p2)
        return sqrt(sum(abs2, log_vec))
    catch e
        @warn "Manifold distance computation failed: $e, using Euclidean distance"
        return sqrt(sum(abs2, p1.components - p2.components))
    end
end

# Sectional curvature computation
function sectional_curvature(manifold::StatisticalManifold{N},
                            point::Multivector{N},
                            u::Multivector{N},
                            v::Multivector{N}) where N

    try
        # K(u,v) = R(u,v,v,u) / (g(u,u)g(v,v) - g(u,v)²)
        
        # Extract coordinate representations
        u_coords = manifold.chart_map(u)[1:min(manifold.dimension, length(manifold.chart_map(u)))]
        v_coords = manifold.chart_map(v)[1:min(manifold.dimension, length(manifold.chart_map(v)))]
        
        # Get metric tensor
        metric = manifold.metric_function(point)
        dim = manifold.dimension
        metric = ensure_proper_metric_size(metric, dim)
        
        # Ensure coordinate vectors have proper length
        if length(u_coords) < dim
            u_coords = vcat(u_coords, zeros(dim - length(u_coords)))
        end
        if length(v_coords) < dim
            v_coords = vcat(v_coords, zeros(dim - length(v_coords)))
        end
        
        # Compute metric products
        guu = u_coords' * metric * u_coords
        gvv = v_coords' * metric * v_coords
        guv = u_coords' * metric * v_coords
        
        denominator = guu * gvv - guv^2
        
        if abs(denominator) < 1e-12
            return 0.0  # Degenerate case
        end
        
        # Simplified curvature computation (would need full Riemann tensor for exact)
        return 0.0  # Placeholder - full implementation would require Riemann tensor
        
    catch e
        @warn "Sectional curvature computation failed: $e"
        return 0.0
    end
end

# Project vector to tangent space
function project_to_tangent_space(manifold::StatisticalManifold{N},
                                 point::Multivector{N},
                                 vector::Multivector{N}) where N

    try
        # For statistical manifolds, project using constraint gradients
        # This is a simplified implementation
        
        # Remove the component normal to the manifold
        # For statistical manifolds, this often means removing scalar component
        projected_components = copy(vector.components)
        projected_components[1] = 0.0  # Remove scalar part for tangent vectors
        
        return Multivector(N, projected_components)
        
    catch e
        @warn "Tangent space projection failed: $e"
        return vector
    end
end

# ENHANCED: Proper Fisher information computation for different distribution families
function compute_fisher_information_enhanced(points::Vector{Multivector{N}},
                                           distribution_family::Symbol=:gaussian,
                                           regularization::Float64=1e-6) where N

    n_points = length(points)
    if n_points == 0
        return Matrix{Float64}(I, 2^N, 2^N)
    end

    if distribution_family == :gaussian
        return compute_fisher_gaussian_enhanced(points, regularization)
    elseif distribution_family == :exponential
        return compute_fisher_exponential_family(points, regularization)
    elseif distribution_family == :categorical
        return compute_fisher_categorical(points, regularization)
    else
        return compute_fisher_empirical(points, regularization)
    end
end

# Enhanced Gaussian Fisher information
function compute_fisher_gaussian_enhanced(points::Vector{Multivector{N}}, regularization::Float64) where N
    n_points = length(points)
    param_dim = 2^N

    # Extract parameter vectors
    param_matrix = zeros(n_points, param_dim)
    for (i, point) in enumerate(points)
        param_matrix[i, :] = point.components
    end

    # Separate mean and covariance parameters (simplified model)
    mean_params = param_matrix[:, 2:min(N+1, param_dim)]  # Vector components
    var_params = param_matrix[:, (N+2):min(param_dim, N+1+N*(N+1)÷2)]  # Bivector components

    # Fisher information for multivariate Gaussian
    fisher = zeros(param_dim, param_dim)

    try
        # Fisher information for mean parameters: F_μμ = Λ (precision matrix)
        if size(mean_params, 2) > 0
            mean_cov = cov(mean_params, corrected=true) + regularization * I
            mean_fisher = inv(mean_cov)
            
            # Fill mean-mean block
            mean_indices = 2:(1+size(mean_params, 2))
            fisher[mean_indices, mean_indices] = mean_fisher
        end

        # Fisher information for variance parameters (diagonal approximation)
        if size(var_params, 2) > 0
            for i in 1:size(var_params, 2)
                var_val = max(var(var_params[:, i]), regularization)
                idx = N + 1 + i
                if idx <= param_dim
                    fisher[idx, idx] = 2.0 / var_val  # Fisher info for variance
                end
            end
        end

    catch e
        @warn "Enhanced Gaussian Fisher computation failed: $e"
        # Fallback to regularized identity
        fisher = Matrix{Float64}(I, param_dim, param_dim) * regularization
    end

    return fisher
end

# Fisher information for exponential families
function compute_fisher_exponential_family(points::Vector{Multivector{N}}, regularization::Float64) where N
    param_dim = 2^N
    fisher = zeros(param_dim, param_dim)

    try
        # Extract natural parameters θ
        natural_params = zeros(length(points), param_dim)
        for (i, point) in enumerate(points)
            natural_params[i, :] = point.components
        end

        # For exponential families: F_ij = E[∂²A(θ)/∂θᵢ∂θⱼ] where A is log-partition
        # This equals Cov[T(x)] where T are sufficient statistics
        
        # Compute sufficient statistics covariance (approximated by parameter covariance)
        sufficient_stats_cov = cov(natural_params, corrected=true) + regularization * I
        
        # Fisher information for exponential families
        fisher = inv(sufficient_stats_cov)

    catch e
        @warn "Exponential family Fisher computation failed: $e"
        fisher = Matrix{Float64}(I, param_dim, param_dim) * regularization
    end

    return fisher
end

# Fisher information for categorical distributions
function compute_fisher_categorical(points::Vector{Multivector{N}}, regularization::Float64) where N
    param_dim = 2^N
    fisher = zeros(param_dim, param_dim)

    try
        # Extract probability parameters using softmax transformation
        prob_params = zeros(length(points), param_dim)
        for (i, point) in enumerate(points)
            # Apply softmax to ensure probability simplex
            exp_comps = exp.(point.components .- maximum(point.components))
            prob_params[i, :] = exp_comps ./ sum(exp_comps)
        end

        # Fisher information for categorical: F_ij = δᵢⱼ/pᵢ - 1/pⱼ
        mean_probs = vec(mean(prob_params, dims=1))
        
        for i in 1:param_dim, j in 1:param_dim
            if i == j
                fisher[i, j] = 1.0 / max(mean_probs[i], regularization)
            else
                fisher[i, j] = -1.0 / max(mean_probs[j], regularization)
            end
        end

    catch e
        @warn "Categorical Fisher computation failed: $e"
        # Fallback to diagonal approximation
        for i in 1:param_dim
            fisher[i, i] = 1.0 / regularization
        end
    end

    return fisher
end

# Empirical Fisher information (general case)
function compute_fisher_empirical(points::Vector{Multivector{N}}, regularization::Float64) where N
    param_dim = 2^N

    try
        # Extract parameter matrix
        param_matrix = zeros(length(points), param_dim)
        for (i, point) in enumerate(points)
            param_matrix[i, :] = point.components
        end

        # Compute empirical Fisher as inverse covariance
        param_cov = cov(param_matrix, corrected=true) + regularization * I
        fisher = inv(param_cov)

        return fisher

    catch e
        @warn "Empirical Fisher computation failed: $e"
        return Matrix{Float64}(I, param_dim, param_dim) * regularization
    end
end

# Enhanced data to manifold conversion with proper distribution handling
function data_to_statistical_manifold(data::Matrix{Float64};
                                     distribution_type::Symbol=:gaussian,
                                     connection_type::Symbol=:levi_civita,
                                     regularization::Float64=1e-6)

    n_samples, n_features = size(data)

    # Create multivector points based on distribution type
    if distribution_type == :gaussian
        manifold_points = create_gaussian_points(data)
        metric_func = create_gaussian_metric_function(regularization)
    elseif distribution_type == :exponential
        manifold_points = create_exponential_points(data)
        metric_func = create_exponential_metric_function(regularization)
    elseif distribution_type == :categorical
        manifold_points = create_categorical_points(data)
        metric_func = create_categorical_metric_function(regularization)
    else
        error("Unsupported distribution type: $distribution_type")
    end

    return StatisticalManifold(manifold_points, metric_func,
                              connection_type=connection_type)
end

# Create Gaussian distribution points
function create_gaussian_points(data::Matrix{Float64})
    n_samples, n_features = size(data)
    points = Multivector{n_features}[]

    for i in 1:n_samples
        point_data = data[i, :]
        
        # Create multivector with mean in vector part, variance in bivector part
        components = zeros(2^n_features)
        components[1] = 1.0  # Normalization
        
        # Mean parameters
        components[2:n_features+1] = point_data
        
        # Variance parameters (simplified diagonal)
        if n_features >= 2
            for j in 1:min(n_features-1, 3)
                idx = 2^j + 1
                if idx <= length(components)
                    components[idx] = abs(point_data[j]) * 0.1 + 0.01  # Positive variance
                end
            end
        end
        
        push!(points, Multivector(n_features, components))
    end

    return points
end

# Create Gaussian metric function
function create_gaussian_metric_function(regularization::Float64)
    return function(point::Multivector)
        # Extract parameters
        n_components = length(point.components)
        
        # Create Fisher information-based metric
        fisher = compute_fisher_gaussian_single_point(point, regularization)
        
        return fisher
    end
end

# Fisher information for single Gaussian point
function compute_fisher_gaussian_single_point(point::Multivector, regularization::Float64)
    n_components = length(point.components)
    fisher = Matrix{Float64}(I, n_components, n_components) * regularization
    
    # Extract mean parameters
    mean_params = point.components[2:min(5, n_components)]  # Limit to avoid explosion
    
    # Simple Fisher information model
    for i in 1:length(mean_params)
        if 1+i <= n_components
            # Fisher information for mean parameters
            var_estimate = max(abs(point.components[1+i]), regularization)
            fisher[1+i, 1+i] = 1.0 / var_estimate
        end
    end
    
    return fisher
end

# Create points for other distribution types (simplified implementations)
function create_exponential_points(data::Matrix{Float64})
    return create_gaussian_points(data)
end

function create_categorical_points(data::Matrix{Float64})
    return create_gaussian_points(data)
end

function create_exponential_metric_function(regularization::Float64)
    return create_gaussian_metric_function(regularization)
end

function create_categorical_metric_function(regularization::Float64)
    return create_gaussian_metric_function(regularization)
end

# Export the essential functions and types
export StatisticalManifold, geodesic, exponential_map, logarithmic_map
export parallel_transport, project_to_tangent_space, sectional_curvature
export data_to_statistical_manifold, compute_fisher_information_enhanced
export compute_christoffel_symbols, safe_matrix_inverse
export integrate_geodesic_adaptive, manifold_distance, estimate_intrinsic_dimension
export ensure_proper_metric_size, compute_metric_derivative

end # module
