# Riemannian optimization on manifolds (Pillar 2, dependency-free).
#
# Provides correct manifold primitives (sphere S^{d-1}, SPD matrices, Stiefel) and
# a Riemannian Adam optimizer that PARALLEL-TRANSPORTS the momentum between tangent
# spaces at each step — the piece that the old GeometricOptimizers.jl advertised
# (m_tangent / reference_points fields) but never actually implemented.
#
# Uses only LinearAlgebra + Statistics (Julia stdlib).
module RiemannianOptimization

using LinearAlgebra
using Statistics: mean
using Random

export sphere_project, sphere_proj_tangent, sphere_exp, sphere_log, sphere_transport
export spd_exp, spd_log, spd_project, spd_sqrt
export stiefel_project_tangent, stiefel_retract
export riemannian_minimize, optimize_hyperplane_normal
export frechet_mean, sphere_frechet_mean
export geodesic_nearest_mean_fit, geodesic_nearest_mean_predict
export SphereTangentLayer, tangent_layer_forward, tangent_layer_loss, fit_tangent_layer!

# ===================== Sphere  S^{d-1}  (unit vectors) =====================

sphere_project(x) = x ./ norm(x)
# Project an ambient vector onto the tangent space at p (⟂ to p).
sphere_proj_tangent(p, v) = v .- dot(p, v) .* p

# Exponential (geodesic) map: exp_p(ξ) = cos‖ξ‖·p + sin‖ξ‖·ξ/‖ξ‖.
function sphere_exp(p, ξ)
    θ = norm(ξ)
    θ < 1e-12 && return sphere_project(p .+ ξ)
    # Re-project to kill float drift so the result is exactly on the manifold even
    # after many composed exp steps.
    return sphere_project(cos(θ) .* p .+ (sin(θ) / θ) .* ξ)
end

# Logarithmic map: tangent at p pointing toward q, of length = geodesic angle.
function sphere_log(p, q)
    c = clamp(dot(p, q), -1.0, 1.0)
    θ = acos(c)
    θ < 1e-9 && return zero(p)
    u = q .- c .* p
    nu = norm(u)
    nu < 1e-12 && return zero(p)
    return (θ / nu) .* u
end

# Parallel transport of a tangent v at p to the tangent space at q along the
# geodesic. The component ⟂ to the geodesic plane is unchanged; the in-plane
# component rotates with the moving frame (isometric — preserves inner products).
function sphere_transport(p, q, v)
    ξ = sphere_log(p, q); θ = norm(ξ)
    θ < 1e-12 && return sphere_proj_tangent(q, v)
    û = ξ ./ θ
    a = dot(v, û)
    v_perp = v .- a .* û
    û_q = -sin(θ) .* p .+ cos(θ) .* û      # geodesic direction at q
    return v_perp .+ a .* û_q
end

sphere_inner(p, u, v) = dot(u, v)

# ===================== SPD matrices (affine-invariant) =====================

_sym(A) = (A + A') / 2

# Returns (√P, √P⁻¹) for symmetric positive-definite P.
function spd_sqrt(P)
    E = eigen(Symmetric(_sym(P)))
    s = sqrt.(max.(E.values, 1e-15))
    return E.vectors * Diagonal(s) * E.vectors', E.vectors * Diagonal(1.0 ./ s) * E.vectors'
end

# Affine-invariant exponential: exp_P(ξ) = P^½ exp(P^-½ ξ P^-½) P^½  (stays SPD).
function spd_exp(P, ξ)
    sq, isq = spd_sqrt(P)
    E = eigen(Symmetric(isq * _sym(ξ) * isq))
    expi = E.vectors * Diagonal(exp.(E.values)) * E.vectors'
    return _sym(sq * expi * sq)
end

# Affine-invariant logarithm (inverse of spd_exp).
function spd_log(P, Q)
    sq, isq = spd_sqrt(P)
    E = eigen(Symmetric(isq * _sym(Q) * isq))
    logi = E.vectors * Diagonal(log.(max.(E.values, 1e-15))) * E.vectors'
    return _sym(sq * logi * sq)
end

# Tangent space of SPD = symmetric matrices.
spd_project(P, ξ) = _sym(ξ)

# ===================== Stiefel  V_k(R^n)  (orthonormal frames) =====================

# Project ambient Z onto the tangent space at Y: Z − Y·sym(YᵀZ).
stiefel_project_tangent(Y, Z) = Z - Y * _sym(Y' * Z)

# QR retraction with sign fix (keeps columns orthonormal).
function stiefel_retract(Y, ξ)
    F = qr(Y + ξ)
    Q = Matrix(F.Q)
    d = sign.(diag(F.R)); d[d .== 0] .= 1.0
    return Q * Diagonal(d)
end

# ===================== Fréchet / Karcher mean + geodesic classifier =====================

# Geodesic distance on the unit sphere.
sphere_distance(p, q) = acos(clamp(dot(p, q), -1.0, 1.0))

# Fréchet (Karcher) mean on a manifold: the point minimizing the sum of squared
# geodesic distances, found by iterated tangent-averaging  μ ← exp_μ(mean_i log_μ(pᵢ)).
# Given as (log_fn, exp_fn) so it works on any manifold.
"""
    frechet_mean(points, log_fn, exp_fn; iters=100, tol=1e-9, lr=1.0)

The Fréchet (Karcher) mean of manifold `points` — the point minimising the sum of
squared geodesic distances — found by Riemannian gradient descent. `log_fn(μ, p)`
returns the tangent from `μ` to `p`, and `exp_fn(μ, v)` steps from `μ` along `v`.
"""
function frechet_mean(points::AbstractVector, log_fn, exp_fn; iters::Int=100, tol::Float64=1e-9, lr::Float64=1.0)
    isempty(points) && error("frechet_mean: no points")
    μ = copy(points[1])
    for _ in 1:iters
        acc = zero(points[1])
        for p in points
            acc = acc .+ log_fn(μ, p)
        end
        acc = acc ./ length(points)
        norm(acc) < tol && break
        μ = exp_fn(μ, lr .* acc)
    end
    return μ
end

sphere_frechet_mean(points; kwargs...) = frechet_mean(points, sphere_log, sphere_exp; kwargs...)

# Nearest-Fréchet-mean classifier on a manifold. Fit returns per-class means; predict
# assigns the class whose mean is closest under the geodesic distance dist_fn.
function geodesic_nearest_mean_fit(points::AbstractVector, labels::AbstractVector,
                                   log_fn, exp_fn; kwargs...)
    classes = sort(unique(labels))
    means = Dict(c => frechet_mean([points[i] for i in eachindex(points) if labels[i] == c],
                                   log_fn, exp_fn; kwargs...) for c in classes)
    return means
end

function geodesic_nearest_mean_predict(means::AbstractDict, x, dist_fn)
    best = nothing; bd = Inf
    for (c, μ) in means
        d = dist_fn(x, μ)
        d < bd && (bd = d; best = c)
    end
    return best
end

# ===================== Generic Riemannian Adam =====================

# Minimize a function on a manifold. `loss_egrad(p) -> (loss, euclidean_gradient)`.
# `ops` supplies (proj, exp, transport, inner). Momentum is parallel-transported to
# the new tangent space each step (set transport=false-style by passing an identity
# transport to compare against naive projection).
"""
    riemannian_minimize(loss_egrad, p0, ops; lr=0.05, epochs=200, β1=0.9, β2=0.999, ε=1e-8) -> (p, history)

Riemannian Adam: minimise a loss over a manifold, starting from `p0`. `loss_egrad(p)`
returns `(loss, euclidean_gradient)`, and `ops` is a named tuple of manifold
operations `(; exp, proj, inner, transport)` — retraction, tangent projection, inner
product, and parallel transport. The Euclidean gradient is projected to the tangent
space and momentum is parallel-transported between steps. Returns the final point and
the per-epoch loss `history`.
"""
function riemannian_minimize(loss_egrad, p0, ops;
                             lr=0.05, β1=0.9, β2=0.999, ε=1e-8, epochs=200)
    p = copy(p0)
    m = zero(p0)          # first moment (tangent at p)
    v = 0.0               # scalar (coordinate-free) second moment
    hist = Float64[]
    for t in 1:epochs
        loss, eg = loss_egrad(p)
        push!(hist, loss)
        g = ops.proj(p, eg)
        m = β1 .* m .+ (1 - β1) .* g
        v = β2 * v + (1 - β2) * ops.inner(p, g, g)
        mhat = m ./ (1 - β1^t)
        vhat = v / (1 - β2^t)
        step = (-lr / (sqrt(vhat) + ε)) .* mhat
        p_new = ops.exp(p, step)
        m = ops.transport(p, p_new, m)     # <-- the Riemannian correction
        p = p_new
    end
    return p, hist
end

# ===================== App: optimize a hyperplane normal on S²×ℝ =====================

# Refine a separating hyperplane {x : n·x + b = 0} by Riemannian optimization of the
# unit normal n on the sphere (+ Euclidean offset b), minimizing logistic loss on
# labeled data. y ∈ {−1,+1}. Returns (n, b, loss_history). This is the "build then
# train" step: the hand-placed normal n0 is refined on the manifold it lives on.
"""
    optimize_hyperplane_normal(X, y, n0, b0; lr=0.1, epochs=200, transport_momentum=true) -> (n, b, history)

Fit a separating hyperplane `{x : ⟨n,x⟩ + b = 0}` to labelled data (`X` is `n×d`,
rows = points; `y ∈ {−1, +1}`) by Riemannian optimization of the unit normal `n ∈ S²`
(started from `n0`, offset `b0`). `n` stays exactly on the sphere and its momentum is
parallel-transported between steps. Returns the fitted normal `n`, offset `b`, and the
loss `history`.

# Example
```julia
n, b, hist = optimize_hyperplane_normal(X, y, n0, b0; lr=0.1, epochs=300)
```
"""
function optimize_hyperplane_normal(X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real},
                                    n0::AbstractVector{<:Real}, b0::Real;
                                    lr::Float64=0.1, epochs::Int=200,
                                    transport_momentum::Bool=true)
    n = sphere_project(collect(float.(n0))); b = float(b0)
    mn = zero(n); vn = 0.0; mb = 0.0; vb = 0.0
    β1 = 0.9; β2 = 0.999; ε = 1e-8
    N = size(X, 1)
    hist = Float64[]
    for t in 1:epochs
        s = X * n .+ b
        z = -y .* s
        loss = mean(log1p.(exp.(-abs.(z))) .+ max.(z, 0.0))   # stable mean softplus
        push!(hist, loss)
        σ = 1.0 ./ (1.0 .+ exp.(-z))
        dLds = (-y .* σ) ./ N
        eg_n = X' * dLds
        eg_b = sum(dLds)
        g_n = sphere_proj_tangent(n, eg_n)
        mn = β1 .* mn .+ (1 - β1) .* g_n; vn = β2 * vn + (1 - β2) * dot(g_n, g_n)
        mb = β1 * mb + (1 - β1) * eg_b;   vb = β2 * vb + (1 - β2) * eg_b^2
        mnh = mn ./ (1 - β1^t); vnh = vn / (1 - β2^t)
        mbh = mb / (1 - β1^t);  vbh = vb / (1 - β2^t)
        n_new = sphere_exp(n, (-lr / (sqrt(vnh) + ε)) .* mnh)
        b = b - lr * mbh / (sqrt(vbh) + ε)
        mn = transport_momentum ? sphere_transport(n, n_new, mn) :
                                  sphere_proj_tangent(n_new, mn)
        n = n_new
    end
    return n, b, hist
end

# ===================== Trainable manifold NN layer (sphere) =====================

# A GENUINELY trainable manifold-valued layer on the sphere: maps a manifold point x
# into the tangent space at a trainable base point p (log), applies a trainable linear
# map W there, projects back to the tangent space, and returns to the manifold (exp):
#     forward(x) = exp_p( proj_tangent(p, W · log_p(x)) ).
# BOTH the base point p (optimized on the sphere) and W (Euclidean) are trainable —
# the real version of the legacy exp/log/transport layers, which were param-free.
mutable struct SphereTangentLayer
    p::Vector{Float64}   # base point on S^{d-1} (trainable, on-manifold)
    W::Matrix{Float64}   # tangent linear map (trainable)
end

function SphereTangentLayer(d::Int; seed::Union{Int,Nothing}=nothing, scale::Float64=0.1)
    seed === nothing || (Random.seed!(seed))
    SphereTangentLayer(sphere_project(randn(d)), Matrix{Float64}(I, d, d) .+ scale .* randn(d, d))
end

function tangent_layer_forward(layer::SphereTangentLayer, x::AbstractVector{<:Real})
    v = sphere_log(layer.p, x)
    w = sphere_proj_tangent(layer.p, layer.W * v)
    return sphere_exp(layer.p, w)
end

# Mean squared geodesic distance between predictions and manifold-valued targets.
function tangent_layer_loss(layer::SphereTangentLayer, X::AbstractVector, Y::AbstractVector)
    return mean(sphere_distance(tangent_layer_forward(layer, X[i]), Y[i])^2 for i in eachindex(X))
end

# Train the layer by Riemannian gradient descent: W by ordinary gradients, and the
# base point p by RIEMANNIAN steps on the sphere (perturb along a tangent basis,
# assemble the tangent gradient, move via the exp map). Gradients via finite
# differences. Returns the loss history.
function fit_tangent_layer!(layer::SphereTangentLayer, X::AbstractVector, Y::AbstractVector;
                            epochs::Int=300, lr::Float64=0.1, h::Float64=1e-5)
    d = length(layer.p)
    hist = Float64[]
    for _ in 1:epochs
        push!(hist, tangent_layer_loss(layer, X, Y))
        # ∇W by central differences
        gW = zeros(d, d)
        for i in 1:d, j in 1:d
            old = layer.W[i, j]
            layer.W[i, j] = old + h; Lp = tangent_layer_loss(layer, X, Y)
            layer.W[i, j] = old - h; Lm = tangent_layer_loss(layer, X, Y)
            layer.W[i, j] = old
            gW[i, j] = (Lp - Lm) / (2h)
        end
        # Riemannian ∇p: perturb along an orthonormal tangent basis at p
        p = layer.p
        a = abs(p[1]) < 0.9 ? [1.0; zeros(d-1)] : [0.0; 1.0; zeros(d-2)]
        t1 = a .- dot(a, p) .* p; t1 ./= norm(t1)
        basis = [t1]
        for k in 1:d
            e = zeros(d); e[k] = 1.0
            u = sphere_proj_tangent(p, e)
            for b in basis; u = u .- dot(u, b) .* b; end
            norm(u) > 1e-6 && push!(basis, u ./ norm(u))
            length(basis) >= d - 1 && break
        end
        gp = zeros(d)
        for b in basis
            layer.p = sphere_exp(p, h .* b); Lp = tangent_layer_loss(layer, X, Y)
            layer.p = sphere_exp(p, -h .* b); Lm = tangent_layer_loss(layer, X, Y)
            gp .+= ((Lp - Lm) / (2h)) .* b
        end
        layer.p = p
        # updates
        layer.W .-= lr .* gW
        layer.p = sphere_exp(layer.p, (-lr) .* gp)
    end
    return hist
end

end # module
