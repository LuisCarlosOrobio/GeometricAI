# Fixed Multivector structure and operations
struct Multivector{N}
    components::Vector{Float64}
    # Stores components for scalar, vectors, bivectors, etc.
    # N is the dimension of the underlying vector space
end

# Constructor for creating Multivector instances
function Multivector(dimension::Int, components::Vector{Float64})
    if length(components) != 2^dimension
        error("Component vector length must be 2^dimension")
    end
    Multivector{dimension}(components)
end

# Pretty printing for multivectors
function Base.show(io::IO, mv::Multivector{N}) where N
    print(io, "Multivector{$N}(")
    
    # Only show non-zero components for clarity
    shown = false
    for (i, val) in enumerate(mv.components)
        if !isapprox(val, 0, atol=1e-10)
            if shown
                print(io, " + ")
            end
            if i == 1
                print(io, "$val")
            else
                print(io, "$val*e", subscript_indices(i-1, N))
            end
            shown = true
        end
    end
    
    if !shown
        print(io, "0")
    end
    print(io, ")")
end

# Helper function to generate basis element indices
function subscript_indices(index::Int, dimension::Int)
    indices = String[]
    for i in 0:dimension-1
        if (index >> i) & 1 == 1
            push!(indices, string(i+1))
        end
    end
    join(indices, "")
end

# Create scalar multivector
function scalar(value::Real, dimension::Int)
    components = zeros(2^dimension)
    components[1] = value
    Multivector(dimension, components)
end

# Create vector multivector
function vector(values::Vector{Float64})
    dimension = length(values)
    components = zeros(2^dimension)
    components[2:dimension+1] = values
    Multivector(dimension, components)
end

# Geometric product - the fundamental operation
function geometric_product(a::Multivector{N}, b::Multivector{N}) where N
    result = zeros(2^N)
    
    # Compute the product using the geometric algebra rules
    for i in 1:2^N
        for j in 1:2^N
            # Convert 1-based indices to 0-based for bit operations
            idx_i, idx_j = i-1, j-1
            
            # Compute sign based on swaps needed
            sign = compute_sign(idx_i, idx_j)
            
            # Result index is XOR of input indices
            result_idx = idx_i ⊻ idx_j + 1
            
            result[result_idx] += sign * a.components[i] * b.components[j]
        end
    end
    
    Multivector(N, result)
end

# Compute sign for geometric product
function compute_sign(a::Int, b::Int)
    swaps = 0
    
    # Count number of basis vector swaps needed
    for i in 0:max(bit_length(a), bit_length(b))-1
        if (a >> i) & 1 == 1
            for j in 0:i-1
                if (b >> j) & 1 == 1
                    swaps += 1
                end
            end
        end
    end
    
    return (-1)^swaps
end

# Helper function to get bit length
function bit_length(n::Int)
    n == 0 ? 0 : floor(Int, log2(n)) + 1
end

# Wedge product - outer product
function wedge_product(a::Multivector{N}, b::Multivector{N}) where N
    result = zeros(2^N)
    
    for i in 1:2^N
        for j in 1:2^N
            idx_i, idx_j = i-1, j-1
            
            # Only compute if no common basis vectors
            if idx_i & idx_j == 0
                sign = compute_sign(idx_i, idx_j)
                result_idx = idx_i | idx_j + 1
                result[result_idx] += sign * a.components[i] * b.components[j]
            end
        end
    end
    
    Multivector(N, result)
end

# FIXED: Inner product - contraction (this was the buggy function!)
function inner_product(a::Multivector{N}, b::Multivector{N}) where N
    result = zeros(2^N)
    
    for i in 1:2^N
        for j in 1:2^N
            idx_i, idx_j = i-1, j-1
            
            # Get grades (number of basis vectors)
            grade_i = count_ones(idx_i)
            grade_j = count_ones(idx_j)
            
            # FIXED: Proper inner product condition
            # Inner product A·B is non-zero only when |grade_i - grade_j| = grade_result
            # For the left contraction: A⌋B, we need grade_i ≤ grade_j
            if grade_i <= grade_j
                # Check if basis_i is contained in basis_j
                if (idx_i & idx_j) == idx_i
                    sign = compute_sign(idx_i, idx_j)
                    result_idx = idx_j ⊻ idx_i + 1  # XOR to get the remaining basis
                    result[result_idx] += sign * a.components[i] * b.components[j]
                end
            end
        end
    end
    
    Multivector(N, result)
end

# Add a safe inner product specifically for distance calculations
function magnitude_squared(mv::Multivector{N}) where N
    # For a multivector A, |A|² = A * reverse(A), which gives a scalar
    rev_mv = reverse(mv)
    product = geometric_product(mv, rev_mv)
    
    # The result should be a scalar (first component)
    scalar_part = product.components[1]
    
    # SAFETY: Ensure we always return a non-negative value for magnitude squared
    return abs(scalar_part)
end

# Safe magnitude function
function magnitude(mv::Multivector{N}) where N
    return sqrt(magnitude_squared(mv))
end

# Reverse operation (important for rotations)
function reverse(mv::Multivector{N}) where N
    result = copy(mv.components)
    
    for i in 1:2^N
        grade = count_ones(i-1)
        if grade * (grade - 1) ÷ 2 % 2 == 1
            result[i] = -result[i]
        end
    end
    
    Multivector(N, result)
end

# Grade extraction
function grade(mv::Multivector{N}, k::Int) where N
    result = zeros(2^N)
    
    for i in 1:2^N
        if count_ones(i-1) == k
            result[i] = mv.components[i]
        end
    end
    
    Multivector(N, result)
end

# Scalar multiplication for multivectors
function Base.:*(scalar::Number, mv::Multivector{N}) where N
    Multivector(N, scalar * mv.components)
end

function Base.:*(mv::Multivector{N}, scalar::Number) where N
    scalar * mv
end

# Multivector addition
function Base.:+(a::Multivector{N}, b::Multivector{N}) where N
    Multivector(N, a.components + b.components)
end

# Multivector subtraction
function Base.:-(a::Multivector{N}, b::Multivector{N}) where N
    Multivector(N, a.components - b.components)
end

# Multivector negation
function Base.:-(mv::Multivector{N}) where N
    Multivector(N, -mv.components)
end

# Export the main types and functions
export Multivector, scalar, vector
export geometric_product, wedge_product, inner_product
export reverse, grade, magnitude, magnitude_squared
