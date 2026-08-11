# Lie Groups module for GeometricAI
module LieGroups

using ..GeometricAI: Multivector, vector, geometric_product, reverse, grade
# exp/log/adjoint extend Base (so `using` this module doesn't shadow them);
# geodesic/distance add methods to the package-wide generics.
import Base: exp, log, adjoint
import ..GeometricAI: geodesic, distance
# Remove the problematic imports and use LinearAlgebra versions directly
using LinearAlgebra: normalize, norm, dot, tr, det, diag, svd, eigen, I, cross, zeros, argmax
using StaticArrays

# Abstract type for Lie Groups
abstract type LieGroup end

# Define standard basis elements
function define_basis_elements(dim::Int)
    # Create the standard basis bivectors
    e12_components = zeros(2^dim)
    e12_components[6] = 1.0  # Index for e12
    
    e23_components = zeros(2^dim)
    e23_components[7] = 1.0  # Index for e23
    
    e31_components = zeros(2^dim)
    e31_components[8] = 1.0  # Index for e31
    
    return Multivector(dim, e12_components), 
           Multivector(dim, e23_components), 
           Multivector(dim, e31_components)
end

# Create standard basis elements for 3D space
const e12, e23, e31 = define_basis_elements(3)

# ===== SO(3) - Special Orthogonal Group (3D rotations) =====
"""
    SO3(R::AbstractMatrix)   # from a 3×3 rotation matrix (re-orthonormalised)
    SO3()                    # identity rotation

The 3D rotation group SO(3), stored as a `3×3` rotation matrix. Build rotations from
the algebra with `exp(so3(ω))` (axis-angle `ω`), interpolate with
[`geodesic`](@ref)/`slerp`, and measure with [`distance`](@ref). See also [`so3`](@ref),
[`rotation_from_axis_angle`](@ref), [`rotation_from_quaternion`](@ref).

# Example
```julia
R = exp(so3([0.0, 0.0, π/2]))   # 90° about +z
log(R).vector                   # ≈ [0, 0, π/2]
```
"""
struct SO3 <: LieGroup
    matrix::SMatrix{3, 3, Float64, 9}
    
    # Constructor from rotation matrix with orthogonality check
    function SO3(R::AbstractMatrix)
        if size(R) != (3, 3)
            throw(DimensionMismatch("SO(3) matrix must be 3×3"))
        end
        
        # Check orthogonality and determinant
        if !isapprox(R'R, I, atol=1e-6) || !isapprox(det(R), 1.0, atol=1e-6)
            # Project to closest rotation matrix
            F = svd(R)
            R_proper = F.U * F.Vt
            return new(SMatrix{3,3}(R_proper))
        end
        
        return new(SMatrix{3,3}(R))
    end
    
    # Identity constructor
    SO3() = new(SMatrix{3,3}(I))
end

# ===== SO(3) algebra (3D skew-symmetric matrices) =====
"""
    so3(ω::AbstractVector)

Element of the Lie algebra 𝔰𝔬(3): the axis-angle vector `ω ∈ ℝ³` (a 3D angular
velocity). Map to the group with `exp(::so3)` and back with `log(::SO3)`; convert to
skew-symmetric matrix form with [`hat`](@ref).
"""
struct so3
    vector::SVector{3, Float64}  # Corresponds to the axis-angle representation
    
    # Constructor from a 3D vector
    function so3(v::AbstractVector)
        if length(v) != 3
            throw(DimensionMismatch("so(3) vector must have length 3"))
        end
        return new(SVector{3}(v))
    end
    
    # Zero element constructor
    so3() = new(SVector{3}(0.0, 0.0, 0.0))
end

# ===== SE(3) - Special Euclidean Group (3D rigid body motions) =====
"""
    SE3(R::SO3, t::AbstractVector)   # from rotation + translation
    SE3(T::AbstractMatrix)           # from a 4×4 homogeneous matrix
    SE3()                            # identity

The 3D rigid-body motion group SE(3) (rotation + translation). Build motions from the
algebra with `exp(se3(ω, v))`, interpolate with [`geodesic`](@ref)/`sclerp`, and
measure with [`distance`](@ref). See also [`se3`](@ref).
"""
struct SE3 <: LieGroup
    rotation::SO3
    translation::SVector{3, Float64}
    
    # Constructor from rotation and translation
    function SE3(R::SO3, t::AbstractVector)
        if length(t) != 3
            throw(DimensionMismatch("SE(3) translation must have length 3"))
        end
        return new(R, SVector{3}(t))
    end
    
    # Constructor from 4×4 homogeneous transformation matrix
    function SE3(T::AbstractMatrix)
        if size(T) != (4, 4)
            throw(DimensionMismatch("SE(3) matrix must be 4×4"))
        end
        
        R = SO3(T[1:3, 1:3])
        t = SVector{3}(T[1:3, 4])
        
        return new(R, t)
    end
    
    # Identity constructor
    SE3() = new(SO3(), SVector{3}(0.0, 0.0, 0.0))
end

# ===== SE(3) algebra (twist coordinates) =====
"""
    se3(ω::AbstractVector, v::AbstractVector)   # angular ω, linear v
    se3(twist::AbstractVector)                  # 6D twist [ω; v]

Element of the Lie algebra 𝔰𝔢(3) (a twist). Map to the group with `exp(::se3)` and
back with `log(::SE3)`.
"""
struct se3
    angular::SVector{3, Float64}  # Angular velocity component
    linear::SVector{3, Float64}   # Linear velocity component
    
    # Constructor from angular and linear components
    function se3(ω::AbstractVector, v::AbstractVector)
        if length(ω) != 3 || length(v) != 3
            throw(DimensionMismatch("se(3) vectors must have length 3"))
        end
        return new(SVector{3}(ω), SVector{3}(v))
    end
    
    # Constructor from 6D twist vector
    function se3(twist::AbstractVector)
        if length(twist) != 6
            throw(DimensionMismatch("se(3) twist must have length 6"))
        end
        return new(SVector{3}(twist[1:3]), SVector{3}(twist[4:6]))
    end
    
    # Zero element constructor
    se3() = new(SVector{3}(0.0, 0.0, 0.0), SVector{3}(0.0, 0.0, 0.0))
end

# ===== Conversion Functions =====
# Convert 3D vector to skew-symmetric matrix
"""
    hat(v::AbstractVector) -> Matrix   # 3-vector → 3×3 skew-symmetric
    hat(ξ::se3)            -> Matrix   # twist    → 4×4

The `hat` map from a vector to its matrix Lie-algebra form: a 3-vector `ω` becomes the
skew-symmetric `[ω]ₓ` (with `[ω]ₓ u = ω × u`); an [`se3`](@ref) twist becomes its `4×4`
form. Inverse of [`vee`](@ref).
"""
function hat(v::AbstractVector)
    if length(v) != 3
        throw(DimensionMismatch("Input must be a 3D vector"))
    end
    return SMatrix{3,3}([0 -v[3] v[2]; v[3] 0 -v[1]; -v[2] v[1] 0])
end

# Convert skew-symmetric matrix to 3D vector
"""
    vee(S::AbstractMatrix) -> Vector

The `vee` map, inverse of [`hat`](@ref): recover the 3-vector from a `3×3`
skew-symmetric matrix.
"""
function vee(S::AbstractMatrix)
    if size(S) != (3, 3)
        throw(DimensionMismatch("Input must be a 3×3 matrix"))
    end
    
    # Check skew-symmetry
    if !isapprox(S + S', zeros(3,3), atol=1e-6)
        throw(ArgumentError("Matrix is not skew-symmetric"))
    end
    
    return SVector{3}(S[3,2], S[1,3], S[2,1])
end

# Convert se(3) element to 4×4 matrix
function hat(ξ::se3)
    ω_hat = hat(ξ.angular)
    return SMatrix{4,4}([ω_hat ξ.linear; 0 0 0 0])
end

# Convert 4×4 matrix to se(3) element
function vee_se3(S::AbstractMatrix)
    if size(S) != (4, 4)
        throw(DimensionMismatch("Input must be a 4×4 matrix"))
    end
    
    ω = vee(S[1:3, 1:3])
    v = SVector{3}(S[1:3, 4])
    
    return se3(ω, v)
end

# ===== Lie Group Operations =====

# Group product for SO(3)
function Base.:*(g1::SO3, g2::SO3)
    return SO3(g1.matrix * g2.matrix)
end

# Group inverse for SO(3)
function Base.inv(g::SO3)
    return SO3(transpose(g.matrix))
end

# Group product for SE(3)
function Base.:*(g1::SE3, g2::SE3)
    R = g1.rotation * g2.rotation
    t = g1.rotation.matrix * g2.translation + g1.translation
    return SE3(R, t)
end

# Group inverse for SE(3)
function Base.inv(g::SE3)
    R_inv = inv(g.rotation)
    t_inv = -R_inv.matrix * g.translation
    return SE3(R_inv, t_inv)
end

# Adjoint action of SO(3) on so(3)
function adjoint(g::SO3, v::so3)
    return so3(g.matrix * v.vector)
end

# Adjoint action of SE(3) on se(3)
function adjoint(g::SE3, ξ::se3)
    R = g.rotation.matrix
    t = g.translation
    
    ω_new = R * ξ.angular
    v_new = R * ξ.linear + cross(t, R * ξ.angular)
    
    return se3(ω_new, v_new)
end

# Exponential map: so(3) → SO(3)
function exp(ω::so3)
    v = ω.vector
    θ = norm(v)
    
    if θ < 1e-10
        return SO3()
    end
    
    k = v / θ
    k_hat = hat(k)
    
    R = I + sin(θ) * k_hat + (1 - cos(θ)) * (k_hat * k_hat)
    
    return SO3(R)
end

# Logarithm map: SO(3) → so(3)
function log(R::SO3)
    # Ensure R is proper rotation
    if !isapprox(det(R.matrix), 1.0, atol=1e-6)
        throw(ArgumentError("Matrix determinant is not 1"))
    end
    
    # Handle identity case
    if isapprox(R.matrix, I, atol=1e-10)
        return so3()
    end
    
    # Calculate angle from trace
    θ = acos(clamp((tr(R.matrix) - 1) / 2, -1.0, 1.0))
    
    # Extract axis
    if isapprox(θ, 0.0, atol=1e-10)
        return so3()
    elseif isapprox(θ, π, atol=1e-10)
        # Handle 180 degree rotation case
        diagonal = diag(R.matrix) + 1
        axis_idx = argmax(diagonal)
        axis = zeros(3)
        
        if axis_idx == 1
            axis[1] = sqrt(diagonal[1])
            axis[2] = R.matrix[1,2] / axis[1]
            axis[3] = R.matrix[1,3] / axis[1]
        elseif axis_idx == 2
            axis[2] = sqrt(diagonal[2])
            axis[1] = R.matrix[1,2] / axis[2]
            axis[3] = R.matrix[2,3] / axis[2]
        else
            axis[3] = sqrt(diagonal[3])
            axis[1] = R.matrix[1,3] / axis[3]
            axis[2] = R.matrix[2,3] / axis[3]
        end
        
        return so3(π * normalize(axis))
    else
        # Regular case
        axis = vee(R.matrix - R.matrix') / (2 * sin(θ))
        return so3(θ * axis)
    end
end

# Exponential map: se(3) → SE(3)
function exp(ξ::se3)
    ω = ξ.angular
    v = ξ.linear
    
    # If no rotation, pure translation
    if norm(ω) < 1e-10
        return SE3(SO3(), v)
    end
    
    # With rotation
    θ = norm(ω)
    ω_normalized = ω / θ
    ω_hat = hat(ω_normalized)
    
    # Compute rotation part
    R = exp(so3(ω))
    
    # Compute translation part (left Jacobian, unit-axis skew ω_hat)
    # V = I + (1-cos θ)/θ * ω_hat + (θ-sin θ)/θ * ω_hat^2
    V = I + ((1-cos(θ))/θ) * ω_hat + ((θ-sin(θ))/θ) * (ω_hat * ω_hat)
    
    t = V * v
    
    return SE3(R, t)
end

# Logarithm map: SE(3) → se(3)
function log(g::SE3)
    # Extract rotation and translation
    R = g.rotation
    t = g.translation
    
    # Get rotation part
    ω_so3 = log(R)
    ω = ω_so3.vector
    
    # If no rotation, pure translation
    if norm(ω) < 1e-10
        return se3(zeros(3), t)
    end
    
    # With rotation
    θ = norm(ω)
    ω_normalized = ω / θ
    ω_hat = hat(ω_normalized)
    
    # Compute V inverse (inverse left Jacobian, unit-axis skew ω_hat)
    # V^-1 = I - θ/2 * ω_hat + (1 - (θ/2)cot(θ/2)) * ω_hat^2
    V_inv = I - (θ/2) * ω_hat

    if abs(θ) > 1e-6
        factor = 1 - (θ/2) * cot(θ/2)
        V_inv += factor * (ω_hat * ω_hat)
    else
        # Small-angle Taylor limit of (1 - (θ/2)cot(θ/2)) is θ^2/12
        V_inv += ((θ^2)/12) * (ω_hat * ω_hat)
    end
    
    v = V_inv * t
    
    return se3(ω, v)
end

# ===== Conversion to/from Multivectors =====
function to_rotor(R::SO3)
    # Direct conversion using quaternion
    quat = quaternion_from_rotation(R)
    x, y, z, w = quat  # x, y, z, w are the quaternion components

    # Create the rotor - Modified mapping
    result_components = zeros(8)
    result_components[1] = w     # Scalar part

    # Change the mapping to ensure proper correspondence
    # Bivector basis elements e23, e31, e12 correspond to i, j, k in quaternions
    result_components[7] = x     # e23 coefficient (i)
    result_components[8] = y     # e31 coefficient (j)
    result_components[6] = z     # e12 coefficient (k)

    # Return without normalization, since quaternions are already normalized
    return Multivector(3, result_components)
end

function from_rotor(rotor::Multivector{3})
    # Extract components without normalization
    w = rotor.components[1]  # Scalar part

    # Updated mapping
    x = rotor.components[7]  # e23 -> quaternion x (i)
    y = rotor.components[8]  # e31 -> quaternion y (j)
    z = rotor.components[6]  # e12 -> quaternion z (k)

    # Convert to quaternion representation with vector part negated to match convention
    quat = SVector{4}(-x, -y, -z, w)

    # The quaternion_from_rotation function already normalizes
    return rotation_from_quaternion(quat)
end

# Exponential of a multivector (simplified for bivectors)
function exp_multivector(B::Multivector{3})
    # Extract bivector components
    bivector_part = SVector{3}(
        B.components[6],  # e12 coefficient
        B.components[7],  # e23 coefficient
        B.components[8]   # e31 coefficient
    )
    
    # Compute norm of bivector
    b_norm = norm(bivector_part)
    
    if b_norm < 1e-10
        # If bivector is zero, return scalar 1
        result_components = zeros(8)
        result_components[1] = 1.0
        return Multivector(3, result_components)
    else
        # exp(B) = cos(|B|) + sin(|B|) * B/|B| for a bivector B
        result_components = zeros(8)
        result_components[1] = cos(b_norm)  # Scalar part
        
        # Bivector part
        scale_factor = sin(b_norm) / b_norm
        result_components[6] = scale_factor * bivector_part[1]  # e12
        result_components[7] = scale_factor * bivector_part[2]  # e23
        result_components[8] = scale_factor * bivector_part[3]  # e31
        
        return Multivector(3, result_components)
    end
end

# ===== Integration and Interpolation =====

# Integrate velocity over time for SO(3) (constant angular velocity)
function integrate(R::SO3, ω::AbstractVector, dt::Float64)
    if length(ω) != 3
        throw(DimensionMismatch("Angular velocity must be a 3D vector"))
    end
    
    # Compute incremental rotation
    δR = exp(so3(ω * dt))
    
    # Apply to current rotation
    return δR * R
end

# Integrate twist over time for SE(3) (constant twist)
function integrate(g::SE3, ξ::se3, dt::Float64)
    # Compute incremental transformation
    δg = exp(se3(ξ.angular * dt, ξ.linear * dt))
    
    # Apply to current transformation
    return δg * g
end

# SLERP (Spherical Linear Interpolation) for SO(3)
function slerp(R1::SO3, R2::SO3, t::Float64)
    if t <= 0.0
        return R1
    elseif t >= 1.0
        return R2
    end
    
    # Compute relative rotation
    R_diff = R2 * inv(R1)
    ω = log(R_diff)
    
    # Compute interpolated rotation
    R_t = exp(so3(t * ω.vector)) * R1
    
    return R_t
end

# Screw Linear Interpolation for SE(3)
function sclerp(g1::SE3, g2::SE3, t::Float64)
    if t <= 0.0
        return g1
    elseif t >= 1.0
        return g2
    end
    
    # Compute relative transformation
    g_diff = g2 * inv(g1)
    ξ = log(g_diff)
    
    # Compute interpolated transformation
    g_t = exp(se3(t * ξ.angular, t * ξ.linear)) * g1
    
    return g_t
end

# ===== Manifold Structure =====

# Riemannian metric for SO(3) at identity
function metric_so3(v1::so3, v2::so3)
    return dot(v1.vector, v2.vector)
end

# Left-invariant Riemannian metric for SO(3)
function metric(g::SO3, v1::so3, v2::so3)
    # Left-invariant metric is the same at all points
    return metric_so3(v1, v2)
end

# Riemannian metric for SE(3) at identity
function metric_se3(v1::se3, v2::se3)
    # Simplest metric is to weight the angular and linear parts
    return dot(v1.angular, v2.angular) + dot(v1.linear, v2.linear)
end

# Left-invariant Riemannian metric for SE(3)
function metric(g::SE3, v1::se3, v2::se3)
    # Left-invariant metric is the same at all points
    return metric_se3(v1, v2)
end

# Geodesic distance for SO(3)
function distance(g1::SO3, g2::SO3)
    # Compute log of g1^(-1) * g2
    rel_rotation = g1 * inv(g2)
    ω = log(rel_rotation)
    
    # Norm of the log is the geodesic distance
    return norm(ω.vector)
end

# Geodesic distance for SE(3)
function distance(g1::SE3, g2::SE3)
    # Compute log of g1^(-1) * g2
    rel_transform = g1 * inv(g2)
    ξ = log(rel_transform)
    
    # Weighted norm of the log is the geodesic distance
    return sqrt(norm(ξ.angular)^2 + norm(ξ.linear)^2)
end

# Geodesic for SO(3)
function geodesic(g1::SO3, g2::SO3, t::Float64)
    return slerp(g1, g2, t)
end

# Geodesic for SE(3)
function geodesic(g1::SE3, g2::SE3, t::Float64)
    return sclerp(g1, g2, t)
end

# ===== Coordinate Systems and Conversions =====

# Convert axis-angle to SO(3)
"""
    rotation_from_axis_angle(axis::AbstractVector, angle::Float64) -> SO3

The rotation of `angle` radians about the unit `axis`. Inverse of
[`axis_angle_from_rotation`](@ref).
"""
function rotation_from_axis_angle(axis::AbstractVector, angle::Float64)
    if length(axis) != 3
        throw(DimensionMismatch("Axis must be a 3D vector"))
    end
    
    axis_normalized = normalize(axis)
    return exp(so3(angle * axis_normalized))
end

# Convert SO(3) to axis-angle
"""
    axis_angle_from_rotation(R::SO3) -> (axis, angle)

The axis–angle of `R`: a unit `axis` and rotation `angle` in radians. Inverse of
[`rotation_from_axis_angle`](@ref).
"""
function axis_angle_from_rotation(R::SO3)
    ω = log(R)
    
    if norm(ω.vector) < 1e-10
        # Identity rotation
        return SVector{3}(1.0, 0.0, 0.0), 0.0
    else
        angle = norm(ω.vector)
        axis = ω.vector / angle
        return axis, angle
    end
end

# Convert Euler angles (ZYX convention) to SO(3)
"""
    rotation_from_euler_zyx(φ, θ, ψ) -> SO3

The rotation from ZYX Euler angles — roll `φ`, pitch `θ`, yaw `ψ` (radians). Inverse
of [`euler_zyx_from_rotation`](@ref).
"""
function rotation_from_euler_zyx(φ::Float64, θ::Float64, ψ::Float64)
    # φ (roll), θ (pitch), ψ (yaw)
    R_z = [cos(ψ) -sin(ψ) 0; sin(ψ) cos(ψ) 0; 0 0 1]
    R_y = [cos(θ) 0 sin(θ); 0 1 0; -sin(θ) 0 cos(θ)]
    R_x = [1 0 0; 0 cos(φ) -sin(φ); 0 sin(φ) cos(φ)]
    
    R = R_z * R_y * R_x
    return SO3(R)
end

# Convert SO(3) to Euler angles (ZYX convention)
"""
    euler_zyx_from_rotation(R::SO3) -> (φ, θ, ψ)

The ZYX Euler angles (roll `φ`, pitch `θ`, yaw `ψ`, in radians) of `R`. Inverse of
[`rotation_from_euler_zyx`](@ref).
"""
function euler_zyx_from_rotation(R::SO3)
    # Extract angles from rotation matrix
    r = R.matrix
    
    # Handle singularity (gimbal lock)
    if isapprox(abs(r[3,1]), 1.0, atol=1e-10)
        # Gimbal lock case
        φ = 0.0  # Roll (arbitrary in gimbal lock)
        
        if r[3,1] < 0
            θ = π/2  # Pitch
            ψ = atan(r[1,2], r[1,3])  # Yaw
        else
            θ = -π/2  # Pitch
            ψ = -atan(r[1,2], r[1,3])  # Yaw
        end
    else
        # Normal case
        φ = atan(r[3,2], r[3,3])  # Roll
        θ = -asin(r[3,1])  # Pitch
        ψ = atan(r[2,1], r[1,1])  # Yaw
    end
    
    return SVector{3}(φ, θ, ψ)
end

# Convert quaternion to SO(3)
"""
    rotation_from_quaternion(q::AbstractVector) -> SO3

The rotation from a unit quaternion `q = [x, y, z, w]` (vector part first, scalar
last). Inverse of [`quaternion_from_rotation`](@ref).

# Example
```julia
rotation_from_quaternion([0, 0, sin(π/4), cos(π/4)])   # 90° about +z
```
"""
function rotation_from_quaternion(q::AbstractVector)
    if length(q) != 4
        throw(DimensionMismatch("Quaternion must have 4 components"))
    end

    # Normalize quaternion
    q_norm = normalize(q)

    # Quaternion components in order [x, y, z, w] where w is the scalar part
    x, y, z, w = q_norm

    # Build rotation matrix directly from quaternion components.
    # SMatrix's varargs constructor fills COLUMN-major, so the arguments are
    # listed column-by-column (col1, col2, col3) to produce the correct R, not Rᵀ.
    R = SMatrix{3,3}(
        # column 1 = [R11, R21, R31]
        1 - 2*(y^2 + z^2),     2*(x*y + w*z),         2*(x*z - w*y),
        # column 2 = [R12, R22, R32]
        2*(x*y - w*z),         1 - 2*(x^2 + z^2),     2*(y*z + w*x),
        # column 3 = [R13, R23, R33]
        2*(x*z + w*y),         2*(y*z - w*x),         1 - 2*(x^2 + y^2)
    )

    return SO3(R)
end

# Convert SO(3) to quaternion
"""
    quaternion_from_rotation(R::SO3) -> Vector

The unit quaternion `[x, y, z, w]` of `R` (vector part first, scalar last). Inverse of
[`rotation_from_quaternion`](@ref).
"""
function quaternion_from_rotation(R::SO3)
    r = R.matrix
    
    # Compute trace
    trace = tr(r)
    
    if trace > 0
        # Standard case
        s = 0.5 / sqrt(trace + 1.0)
        w = 0.25 / s
        x = (r[3,2] - r[2,3]) * s
        y = (r[1,3] - r[3,1]) * s
        z = (r[2,1] - r[1,2]) * s
    elseif r[1,1] > r[2,2] && r[1,1] > r[3,3]
        # Case where first diagonal element is largest
        s = 2.0 * sqrt(1.0 + r[1,1] - r[2,2] - r[3,3])
        w = (r[3,2] - r[2,3]) / s
        x = 0.25 * s
        y = (r[1,2] + r[2,1]) / s
        z = (r[1,3] + r[3,1]) / s
    elseif r[2,2] > r[3,3]
        # Case where second diagonal element is largest
        s = 2.0 * sqrt(1.0 + r[2,2] - r[1,1] - r[3,3])
        w = (r[1,3] - r[3,1]) / s
        x = (r[1,2] + r[2,1]) / s
        y = 0.25 * s
        z = (r[2,3] + r[3,2]) / s
    else
        # Case where third diagonal element is largest
        s = 2.0 * sqrt(1.0 + r[3,3] - r[1,1] - r[2,2])
        w = (r[2,1] - r[1,2]) / s
        x = (r[1,3] + r[3,1]) / s
        y = (r[2,3] + r[3,2]) / s
        z = 0.25 * s
    end
    
    # Return quaternion (scalar last convention)
    return SVector{4}(x, y, z, w)
end

# ===== Export Type and Functions =====
export LieGroup, SO3, so3, SE3, se3
export hat, vee
export to_rotor, from_rotor, exp_multivector
export slerp, sclerp
export rotation_from_axis_angle, axis_angle_from_rotation
export rotation_from_euler_zyx, euler_zyx_from_rotation
export rotation_from_quaternion, quaternion_from_rotation

end # module
