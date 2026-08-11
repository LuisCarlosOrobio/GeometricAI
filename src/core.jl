# Fixed Multivector structure and operations with proper inner product and numerical stability

# Extend Base functions with multivector methods so `using GeometricAI` does not
# shadow Base.reverse / conj / isapprox — callers use the plain Base names.
import Base: reverse, conj, isapprox

"""
    Multivector{N}
    Multivector(dimension::Int, components::Vector{Float64})

Element of the geometric (Clifford) algebra Cl(N,0), Euclidean signature, stored as
its `2^N` coordinates over the blade basis `{1, e₁, e₂, e₁e₂, …}`. The `eₖ`
coordinate lives at index `2^(k-1)+1`. Build grade-0 / grade-1 elements with
[`scalar`](@ref) / [`vector`](@ref); combine them with [`geometric_product`](@ref)
and [`wedge_product`](@ref).

# Example
```julia
e1 = vector([1.0, 0.0, 0.0])              # e₁ in Cl(3,0)
geometric_product(e1, e1).components[1]   # e₁² = 1.0
```
"""
struct Multivector{N}
    components::Vector{Float64}
    # Stores components for scalar, vectors, bivectors, etc.
    # N is the dimension of the underlying vector space
end

# Constructor for creating Multivector instances with validation
function Multivector(dimension::Int, components::Vector{Float64})
    if length(components) != 2^dimension
        error("Component vector length must be 2^dimension")
    end
    
    # Check for NaN or Inf values
    if any(!isfinite(c) for c in components)
        error("Multivector components must be finite")
    end
    
    Multivector{dimension}(components)
end

# Safe constructor with default values
function Multivector(dimension::Int; default_value::Float64=0.0)
    if dimension < 0 || dimension > 10  # Reasonable upper bound
        error("Dimension must be between 0 and 10")
    end
    components = fill(default_value, 2^dimension)
    Multivector{dimension}(components)
end

# Pretty printing for multivectors
function Base.show(io::IO, mv::Multivector{N}) where N
    print(io, "Multivector{$N}(")
    
    # Only show non-zero components for clarity
    shown = false
    tolerance = 1e-10
    
    for (i, val) in enumerate(mv.components)
        if abs(val) > tolerance
            if shown
                print(io, val >= 0 ? " + " : " - ")
                val = abs(val)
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

# Create scalar multivector with validation
"""
    scalar(value::Real, dimension::Int) -> Multivector

The grade-0 (scalar) multivector `value` in Cl(dimension,0).
"""
function scalar(value::Real, dimension::Int)
    if !isfinite(value)
        error("Scalar value must be finite")
    end
    if dimension < 0 || dimension > 10
        error("Dimension must be between 0 and 10")
    end
    
    components = zeros(2^dimension)
    components[1] = Float64(value)
    Multivector(dimension, components)
end

# Create vector multivector with validation
"""
    vector(values::Vector{Float64}) -> Multivector

The grade-1 (vector) multivector with components `values`, in Cl(N,0) where
`N = length(values)`; `values[k]` becomes the `eₖ` coordinate.

# Example
```julia
vector([1.0, 0.0, 0.0])   # e₁ in Cl(3,0)
```
"""
function vector(values::Vector{Float64})
    if any(!isfinite(v) for v in values)
        error("Vector components must be finite")
    end
    if length(values) == 0 || length(values) > 10
        error("Vector length must be between 1 and 10")
    end
    
    dimension = length(values)
    components = zeros(2^dimension)
    
    # Correct mapping: e_i goes to index 2^(i-1)
    for i in 1:dimension
        components[2^(i-1) + 1] = values[i]  # +1 for 1-based indexing
    end
    
    return Multivector(dimension, components)
end

# FIXED: Proper symmetric inner product
"""
    inner_product(a::Multivector{N}, b::Multivector{N}) -> Multivector{N}

The inner (dot) product — the grade-lowering, symmetric counterpart of the
[`wedge_product`](@ref) within the [`geometric_product`](@ref).
"""
function inner_product(a::Multivector{N}, b::Multivector{N}) where N
    # Symmetric inner product: ⟨a,b⟩ = scalar_part((a† * b + b† * a) / 2)
    # where † denotes reversion
    
    a_rev = reverse(a)
    b_rev = reverse(b)
    
    # Compute a† * b and b† * a
    prod1 = geometric_product(a_rev, b)
    prod2 = geometric_product(b_rev, a)
    
    # Take the symmetric part and extract scalar
    symmetric_part = 0.5 * (prod1.components[1] + prod2.components[1])
    
    return symmetric_part
end

# Left contraction (the previous "inner product")
function left_contraction(a::Multivector{N}, b::Multivector{N}) where N
    result = zeros(2^N)
    
    for i in 1:2^N
        for j in 1:2^N
            idx_i, idx_j = i-1, j-1
            
            # Get grades (number of basis vectors)
            grade_i = count_ones(idx_i)
            grade_j = count_ones(idx_j)
            
            # Left contraction: A⌋B is non-zero only when grade_i ≤ grade_j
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

# Right contraction
function right_contraction(a::Multivector{N}, b::Multivector{N}) where N
    # A⌊B = rev(rev(B)⌋rev(A))
    return reverse(left_contraction(reverse(b), reverse(a)))
end

# Geometric product - the fundamental operation (unchanged but with validation)
"""
    geometric_product(a::Multivector{N}, b::Multivector{N}) -> Multivector{N}

The geometric (Clifford) product `a·b` — the associative product underlying rotors
and the [`GeometricProductLayer`](@ref). For equal basis vectors `eₖ eₖ = 1`; for
orthogonal ones it reduces to the [`wedge_product`](@ref).

# Example
```julia
e1 = vector([1.0,0,0]); e2 = vector([0,1.0,0])
geometric_product(e1, e2)   # bivector e₁e₂
```
"""
function geometric_product(a::Multivector{N}, b::Multivector{N}) where N
    # Validate inputs
    if any(!isfinite(c) for c in a.components) || any(!isfinite(c) for c in b.components)
        error("Multivector components must be finite")
    end
    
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
    
    # Check for overflow
    if any(!isfinite(r) for r in result)
        @warn "Geometric product resulted in non-finite values"
        # Clamp to finite values
        result = clamp.(result, -1e100, 1e100)
    end
    
    Multivector(N, result)
end

function compute_sign(a::Int, b::Int)
    if a == b
        # Same index - need to check the grade
        grade = count_ones(a)
        if grade % 4 == 2 || grade % 4 == 3
            return -1  # Bivectors and trivectors square to -1
        else
            return 1   # Scalars and vectors square to +1
        end
    end
    
    # Different indices - count swaps as before
    swaps = 0
    
    # Convert to bit positions
    bits_a = Int[]
    bits_b = Int[]
    
    temp = a
    pos = 0
    while temp > 0
        if temp & 1 == 1
            push!(bits_a, pos)
        end
        temp >>= 1
        pos += 1
    end
    
    temp = b
    pos = 0
    while temp > 0
        if temp & 1 == 1
            push!(bits_b, pos)
        end
        temp >>= 1
        pos += 1
    end
    
    # Count inversions
    for bit_a in bits_a
        for bit_b in bits_b
            if bit_b < bit_a
                swaps += 1
            end
        end
    end
    
    return (-1)^swaps
end

# Helper function to get bit length (unchanged)
function bit_length(n::Int)
    n == 0 ? 0 : floor(Int, log2(n)) + 1
end

# Wedge product - outer product (unchanged but with validation)
"""
    wedge_product(a::Multivector{N}, b::Multivector{N}) -> Multivector{N}

The exterior (outer) product `a ∧ b`: the grade-raising, antisymmetric part of the
geometric product, with `eᵢ ∧ eⱼ = -eⱼ ∧ eᵢ` and `eᵢ ∧ eᵢ = 0`.

# Example
```julia
wedge_product(vector([1.0,0,0]), vector([0,1.0,0]))   # bivector e₁e₂
```
"""
function wedge_product(a::Multivector{N}, b::Multivector{N}) where N
    if any(!isfinite(c) for c in a.components) || any(!isfinite(c) for c in b.components)
        error("Multivector components must be finite")
    end
    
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

# ENHANCED: Robust magnitude computation
function magnitude_squared(mv::Multivector{N}) where N
    # For a multivector A, |A|² = A * reverse(A), which gives a scalar
    rev_mv = reverse(mv)
    
    try
        product = geometric_product(mv, rev_mv)
        
        # The result should be a scalar (first component)
        scalar_part = product.components[1]
        
        # Ensure we return a non-negative value
        result = abs(scalar_part)
        
        # Check for numerical issues
        if !isfinite(result)
            @warn "Magnitude computation resulted in non-finite value, using component norm"
            return sum(abs2, mv.components)
        end
        
        return result
    catch e
        @warn "Geometric product failed in magnitude computation, using component norm: $e"
        return sum(abs2, mv.components)
    end
end

# Safe magnitude function with multiple fallbacks
"""
    magnitude(mv::Multivector{N}) -> Float64

The magnitude (norm) `√⟨mv, mv⟩` of a multivector. See [`normalize_multivector`](@ref).
"""
function magnitude(mv::Multivector{N}) where N
    try
        mag_sq = magnitude_squared(mv)
        if mag_sq < 0
            @warn "Negative magnitude squared, taking absolute value"
            mag_sq = abs(mag_sq)
        end
        
        result = sqrt(mag_sq)
        
        if !isfinite(result)
            @warn "Non-finite magnitude, using component norm"
            return sqrt(sum(abs2, mv.components))
        end
        
        return result
    catch e
        @warn "Magnitude computation failed, using component norm: $e"
        return sqrt(sum(abs2, mv.components))
    end
end

# ENHANCED: Robust normalization
"""
    normalize_multivector(mv::Multivector{N}) -> Multivector{N}

`mv` rescaled to unit [`magnitude`](@ref) (e.g. to normalise a rotor).
"""
function normalize_multivector(mv::Multivector{N}) where N
    mag = magnitude(mv)
    
    if mag < 1e-15
        @warn "Attempting to normalize near-zero multivector"
        # Return a unit scalar
        components = zeros(2^N)
        components[1] = 1.0
        return Multivector(N, components)
    end
    
    normalized_components = mv.components ./ mag
    
    # Verify normalization
    if any(!isfinite(c) for c in normalized_components)
        @warn "Normalization produced non-finite values"
        components = zeros(2^N)
        components[1] = 1.0
        return Multivector(N, components)
    end
    
    return Multivector(N, normalized_components)
end

# Reverse operation (unchanged)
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

# Grade extraction (unchanged)
"""
    grade(mv::Multivector{N}, k::Int) -> Multivector{N}

The grade-`k` part of `mv`: a copy keeping only the blades of grade `k` (`k=1`
extracts the vector part, `k=2` the bivector part, …) and zeroing the rest.
"""
function grade(mv::Multivector{N}, k::Int) where N
    if k < 0 || k > N
        return Multivector(N, zeros(2^N))
    end
    
    result = zeros(2^N)
    
    for i in 1:2^N
        if count_ones(i-1) == k
            result[i] = mv.components[i]
        end
    end
    
    Multivector(N, result)
end

# ENHANCED: Safe scalar multiplication
function Base.:*(scalar::Number, mv::Multivector{N}) where N
    if !isfinite(scalar)
        error("Scalar multiplier must be finite")
    end
    
    result = Float64(scalar) * mv.components
    
    if any(!isfinite(r) for r in result)
        error("Scalar multiplication resulted in non-finite values")
    end
    
    Multivector(N, result)
end

function Base.:*(mv::Multivector{N}, scalar::Number) where N
    scalar * mv
end

# ENHANCED: Safe multivector addition
function Base.:+(a::Multivector{N}, b::Multivector{N}) where N
    result = a.components + b.components
    
    if any(!isfinite(r) for r in result)
        @warn "Addition resulted in non-finite values"
        result = clamp.(result, -1e100, 1e100)
    end
    
    Multivector(N, result)
end

# ENHANCED: Safe multivector subtraction
function Base.:-(a::Multivector{N}, b::Multivector{N}) where N
    result = a.components - b.components
    
    if any(!isfinite(r) for r in result)
        @warn "Subtraction resulted in non-finite values"
        result = clamp.(result, -1e100, 1e100)
    end
    
    Multivector(N, result)
end

# Multivector negation (unchanged)
function Base.:-(mv::Multivector{N}) where N
    Multivector(N, -mv.components)
end

# ENHANCED: Safe equality comparison
function Base.:(==)(a::Multivector{N}, b::Multivector{N}) where N
    return isapprox(a.components, b.components, atol=1e-12, rtol=1e-10)
end

# Approximate equality with custom tolerance (extends Base.isapprox)
function isapprox(a::Multivector{N}, b::Multivector{N};
                            atol::Float64=1e-12, rtol::Float64=1e-10) where N
    return isapprox(a.components, b.components, atol=atol, rtol=rtol)
end

# Grade involution (useful for some operations)
function grade_involution(mv::Multivector{N}) where N
    result = copy(mv.components)
    
    for i in 1:2^N
        grade = count_ones(i-1)
        if grade % 2 == 1  # Odd grades get negated
            result[i] = -result[i]
        end
    end
    
    Multivector(N, result)
end

# Conjugation (combines reverse and grade involution; extends Base.conj)
function conj(mv::Multivector{N}) where N
    return grade_involution(reverse(mv))
end

# Component indices (1-based) of the grade-1 basis vectors e_1..e_N.
# e_k lives at component index 2^(k-1)+1 — the same convention as `vector`.
# Use this instead of the contiguous slice 2:N+1, which misplaces e_k for k≥3.
grade1_indices(N::Int) = [2^(k-1) + 1 for k in 1:N]

# Export the public geometric-algebra API. Base extensions (reverse, conj,
# isapprox) are intentionally NOT exported — they are reached via Base.
# Internal helpers (grade1_indices) are intentionally NOT exported.
export Multivector, scalar, vector
export geometric_product, wedge_product, inner_product, left_contraction, right_contraction
export grade, magnitude, magnitude_squared, normalize_multivector
export grade_involution
