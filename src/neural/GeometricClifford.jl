# Genuinely geometric linear layer for GeometricAI.
#
# Unlike ManifoldLinearLayer (which reads only the grade-1 slice and applies an
# ordinary matrix), this layer transforms the WHOLE multivector through the
# geometric product, so every grade participates and grades mix:
#
#     y = Σ_{k=1}^{K}  L_k ⊗ x ⊗ R_k  +  b
#
# where ⊗ is the geometric product and L_k, R_k, b are learnable multivectors.
# Two-sided products L_k(·)R_k span all grade-mixing linear operators on the
# algebra (for K large enough), so this is a properly geometric linear layer.
#
# Gradients are exact and analytic, derived from the product's structure tensor
# S: (a⊗b)[idx[i,j]] += sgn[i,j]·a[i]·b[j]. Because the geometric product is
# bilinear, the layer output is multilinear in (L_k, R_k, x, b) and the chain
# rule below is exact (verified against finite differences in the tests).
module GeometricClifford

using ..GeometricAI
import ..GeometricAI: forward, backward   # add methods to the package-wide generics
using LinearAlgebra, Random

export GeometricProductLayer, fit!, gp_mse_loss  # forward/backward: methods on the package generics

"""
    GeometricProductLayer(N::Int, K::Int = 2; scale = 0.3, seed = …)

A genuinely geometric neural-network layer over Cl(N,0):
`y = Σₖ Lₖ ⊗ x ⊗ Rₖ + b`, with multivector weights `Lₖ`, `Rₖ` and bias `b`, and `⊗`
the [`geometric_product`](@ref). `K` is the number of sandwich terms; input and output
are both `Multivector{N}` (dimension-preserving). Because the forward pass is the
geometric product, every grade of `x` participates — unlike a linear layer on the
vector part. Has exact analytic gradients ([`backward`](@ref)); train with
[`fit!`](@ref) against [`gp_mse_loss`](@ref).

# Example
```julia
layer = GeometricProductLayer(3, 2)
y = forward(layer, Multivector(3, randn(8)))
```
"""
struct GeometricProductLayer
    N::Int
    K::Int
    L::Vector{Vector{Float64}}   # K left multivectors,  each length 2^N
    R::Vector{Vector{Float64}}   # K right multivectors, each length 2^N
    bias::Vector{Float64}        # length 2^N
    sgn::Matrix{Float64}         # structure-tensor signs
    idx::Matrix{Int}             # structure-tensor result index
end

# Build the geometric-product structure tensor by multiplying basis blades with
# the library's own (verified) geometric_product, so it stays consistent with it.
function structure_tensor(N::Int)
    n = 2^N
    sgn = zeros(n, n)
    idx = zeros(Int, n, n)
    for i in 1:n, j in 1:n
        ei = zeros(n); ei[i] = 1.0
        ej = zeros(n); ej[j] = 1.0
        p = geometric_product(Multivector(N, ei), Multivector(N, ej)).components
        c = findfirst(v -> abs(v) > 0.5, p)   # product of two blades is a single ± blade
        idx[i, j] = c
        sgn[i, j] = p[c]
    end
    return sgn, idx
end

function GeometricProductLayer(N::Int, K::Int = 2; scale::Float64 = 0.3,
                               seed::Union{Int,Nothing} = nothing)
    seed === nothing || Random.seed!(seed)
    n = 2^N
    L = [randn(n) .* scale for _ in 1:K]
    R = [randn(n) .* scale for _ in 1:K]
    bias = zeros(n)
    sgn, idx = structure_tensor(N)
    return GeometricProductLayer(N, K, L, R, bias, sgn, idx)
end

# Forward pass using the library geometric product.
function forward(layer::GeometricProductLayer, x::Multivector{N}) where N
    @assert N == layer.N "input dimension mismatch"
    y = copy(layer.bias)
    for k in 1:layer.K
        P = geometric_product(Multivector(N, layer.L[k]), x)
        Y = geometric_product(P, Multivector(N, layer.R[k]))
        y .+= Y.components
    end
    return Multivector(N, y)
end

# Exact analytic backward. Given upstream gradient G (= dLoss/dy, length 2^N),
# returns (grad_x, grad_L, grad_R, grad_bias).
function backward(layer::GeometricProductLayer, x::Multivector{N}, G::Vector{Float64}) where N
    n = 2^layer.N
    sgn = layer.sgn; idx = layer.idx
    xc = x.components
    grad_bias = copy(G)
    grad_L = [zeros(n) for _ in 1:layer.K]
    grad_R = [zeros(n) for _ in 1:layer.K]
    grad_x = zeros(n)

    for k in 1:layer.K
        L = layer.L[k]; R = layer.R[k]
        # Recompute P = L_k ⊗ x
        P = zeros(n)
        for i in 1:n, j in 1:n
            P[idx[i, j]] += sgn[i, j] * L[i] * xc[j]
        end
        # Y_k = P ⊗ R_k ; propagate G back to R_k and to P
        dP = zeros(n)
        for c in 1:n, m in 1:n
            d = idx[c, m]; s = sgn[c, m]
            grad_R[k][m] += s * P[c] * G[d]
            dP[c]        += s * R[m] * G[d]
        end
        # P = L_k ⊗ x ; propagate dP back to L_k and x
        for i in 1:n, j in 1:n
            c = idx[i, j]; s = sgn[i, j]
            grad_L[k][i] += s * xc[j] * dP[c]
            grad_x[j]    += s * L[i]  * dP[c]
        end
    end
    return grad_x, grad_L, grad_R, grad_bias
end

# Mean-squared-error over full multivector components; grad has the descent sign.
"""
    gp_mse_loss(pred::Multivector{N}, target::Multivector{N}) -> (loss, grad)

Half the summed squared error `½‖pred − target‖²` over all `2^N` coordinates,
returning the scalar `loss` and the gradient vector `grad = pred − target`
(`∂loss/∂pred`) for backpropagation through a [`GeometricProductLayer`](@ref).
"""
function gp_mse_loss(pred::Multivector{N}, target::Multivector{N}) where N
    diff = pred.components .- target.components
    return sum(abs2, diff) / 2, diff        # dLoss/dpred = (pred - target)
end

# Self-contained Adam training loop, so the layer is usable without the rest of
# the (fragile) training machinery. Returns the per-epoch loss curve.
function fit!(layer::GeometricProductLayer,
             data::Vector{Multivector{N}}, targets::Vector{Multivector{N}},
             epochs::Int; lr::Float64 = 0.02, clip::Float64 = 5.0,
             β1::Float64 = 0.9, β2::Float64 = 0.999, ε::Float64 = 1e-8,
             verbose::Bool = false) where N
    K = layer.K; n = 2^layer.N
    # Adam moment buffers
    mL = [zeros(n) for _ in 1:K]; vL = [zeros(n) for _ in 1:K]
    mR = [zeros(n) for _ in 1:K]; vR = [zeros(n) for _ in 1:K]
    mb = zeros(n); vb = zeros(n)
    losses = Float64[]
    t = 0
    clipv(g) = (ng = norm(g); ng > clip ? g .* (clip / ng) : g)

    for epoch in 1:epochs
        # accumulate gradients over the dataset (batch gradient descent)
        gL = [zeros(n) for _ in 1:K]; gR = [zeros(n) for _ in 1:K]; gb = zeros(n)
        total = 0.0
        for (x, y) in zip(data, targets)
            pred = forward(layer, x)
            loss, G = gp_mse_loss(pred, y)
            total += loss
            dx, dL, dR, db = backward(layer, x, G)
            for k in 1:K; gL[k] .+= dL[k]; gR[k] .+= dR[k]; end
            gb .+= db
        end
        m = length(data)
        for k in 1:K; gL[k] ./= m; gR[k] ./= m; end
        gb ./= m
        push!(losses, total / m)

        t += 1
        bc1 = 1 - β1^t; bc2 = 1 - β2^t
        adam!(p, g, mm, vv) = begin
            g = clipv(g)
            @. mm = β1*mm + (1-β1)*g
            @. vv = β2*vv + (1-β2)*g^2
            @. p -= lr * (mm/bc1) / (sqrt(vv/bc2) + ε)
        end
        for k in 1:K
            adam!(layer.L[k], gL[k], mL[k], vL[k])
            adam!(layer.R[k], gR[k], mR[k], vR[k])
        end
        adam!(layer.bias, gb, mb, vb)

        if verbose && (epoch % max(1, epochs ÷ 10) == 0 || epoch == 1)
            println("  epoch $epoch: loss = $(round(losses[end], sigdigits=5))")
        end
    end
    return losses
end

end # module
