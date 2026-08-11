# Intrinsic manifold-learning embeddings (Pillar 2, dependency-free).
#
# Replaces linear PCA with geodesic-distance-preserving embeddings so the 3D
# structure the user sees and sculpts reflects the DATA'S INTRINSIC GEOMETRY
# (shortest paths on the data manifold ≈ geodesic distances), not a linear shadow.
#
# Primary method: Isomap (kNN graph -> all-pairs shortest paths -> classical MDS).
# Alternative:    diffusion map (kNN affinity -> normalized graph operator -> eigenmaps).
# Fallback:       PCA (linear).
#
# Uses only LinearAlgebra + Statistics (both Julia stdlib) — no third-party deps.
module ManifoldLearning

using LinearAlgebra
using Statistics: median

export embed_intrinsic, isomap, diffusion_map, pca_embed
export learn_metric, embed_supervised
# knn_graph, geodesic_distances, classical_mds, pairwise_distances, whiten are
# internal helpers (reachable as ManifoldLearning.<name> if needed).

# n×n Euclidean distance matrix for X with rows = points.
function pairwise_distances(X::AbstractMatrix{<:Real})
    n, d = size(X)
    D = zeros(n, n)
    @inbounds for i in 1:n, j in i+1:n
        s = 0.0
        for c in 1:d
            δ = X[i, c] - X[j, c]
            s += δ * δ
        end
        r = sqrt(s)
        D[i, j] = r; D[j, i] = r
    end
    return D
end

# Connected components of a graph given as an adjacency with Inf for non-edges.
function connected_components(G::Matrix{Float64})
    n = size(G, 1)
    comp = zeros(Int, n)
    c = 0
    for s in 1:n
        comp[s] == 0 || continue
        c += 1
        stack = [s]; comp[s] = c
        while !isempty(stack)
            u = pop!(stack)
            @inbounds for v in 1:n
                if v != u && isfinite(G[u, v]) && comp[v] == 0
                    comp[v] = c; push!(stack, v)
                end
            end
        end
    end
    return comp
end

# Bridge a disconnected kNN graph by adding the globally-nearest edge between
# distinct components until it is connected (so shortest paths stay finite).
function ensure_connected!(G::Matrix{Float64}, D::Matrix{Float64})
    n = size(G, 1)
    comp = connected_components(G)
    guard = 0
    while length(unique(comp)) > 1 && guard < n
        guard += 1
        target = comp[1]
        best = Inf; bi = 0; bj = 0
        for i in 1:n
            comp[i] == target || continue
            for j in 1:n
                comp[j] == target && continue
                if D[i, j] < best
                    best = D[i, j]; bi = i; bj = j
                end
            end
        end
        bi == 0 && break
        G[bi, bj] = D[bi, bj]; G[bj, bi] = D[bi, bj]
        comp = connected_components(G)
    end
    return G
end

# Symmetric (union) kNN graph from a distance matrix; non-edges = Inf; connected.
function knn_graph(D::Matrix{Float64}, k::Int)
    n = size(D, 1)
    G = fill(Inf, n, n)
    @inbounds for i in 1:n
        G[i, i] = 0.0
    end
    for i in 1:n
        order = sortperm(@view D[i, :])
        cnt = 0
        for j in order
            j == i && continue
            G[i, j] = D[i, j]; G[j, i] = D[i, j]
            cnt += 1
            cnt >= k && break
        end
    end
    ensure_connected!(G, D)
    return G
end

# All-pairs geodesic (graph shortest-path) distances via Dijkstra per source.
# O(n^2) per source; fine for the point counts used in the app.
function geodesic_distances(G::Matrix{Float64})
    n = size(G, 1)
    Dg = fill(Inf, n, n)
    for s in 1:n
        dist = fill(Inf, n); dist[s] = 0.0
        visited = falses(n)
        for _ in 1:n
            u = 0; best = Inf
            @inbounds for v in 1:n
                if !visited[v] && dist[v] < best
                    best = dist[v]; u = v
                end
            end
            u == 0 && break
            visited[u] = true
            @inbounds for v in 1:n
                if !visited[v] && isfinite(G[u, v])
                    nd = dist[u] + G[u, v]
                    nd < dist[v] && (dist[v] = nd)
                end
            end
        end
        Dg[s, :] = dist
    end
    return (Dg + Dg') / 2
end

# Classical multidimensional scaling: embed an n×n distance matrix into d dims.
function classical_mds(D::Matrix{Float64}, d::Int)
    n = size(D, 1)
    D2 = D .^ 2
    if any(!isfinite, D2)
        mx = maximum(x -> isfinite(x) ? x : -Inf, D2)
        D2 = map(x -> isfinite(x) ? x : mx, D2)
    end
    J = I - fill(1.0 / n, n, n)
    B = -0.5 * (J * D2 * J)
    B = (B + B') / 2
    F = eigen(Symmetric(B))
    idx = sortperm(F.values, rev=true)[1:min(d, n)]
    coords = zeros(n, d)
    for (col, i) in enumerate(idx)
        λ = max(F.values[i], 0.0)
        coords[:, col] = F.vectors[:, i] .* sqrt(λ)
    end
    return coords
end

# Isomap embedding of X (rows = points) into d dims.
"""
    isomap(X; k=10, d=3) -> Matrix

Isomap embedding of the `n×D` matrix `X` into `d` dimensions: preserves geodesic
distances estimated on a `k`-nearest-neighbour graph. The `:isomap` method of
[`embed_intrinsic`](@ref).
"""
function isomap(X::AbstractMatrix{<:Real}; k::Int=10, d::Int=3)
    D = pairwise_distances(X)
    G = knn_graph(D, k)
    Dg = geodesic_distances(G)
    return classical_mds(Dg, d)
end

# Linear PCA embedding (baseline / fallback).
"""
    pca_embed(X; d=3) -> Matrix

Plain linear PCA embedding of `X` into `d` dimensions — the flat-space baseline to
compare against [`isomap`](@ref) / [`diffusion_map`](@ref).
"""
function pca_embed(X::AbstractMatrix{<:Real}; d::Int=3)
    n = size(X, 1)
    Xc = X .- sum(X, dims=1) ./ n
    F = svd(Xc)
    k = min(d, size(F.V, 2))
    coords = Xc * F.V[:, 1:k]
    return k < d ? hcat(coords, zeros(n, d - k)) : Matrix(coords)
end

# Diffusion-map embedding of X into d dims (t = diffusion time).
"""
    diffusion_map(X; k=10, d=3, t=1.0) -> Matrix

Diffusion-map embedding of `X` into `d` dimensions, using a `k`-nearest-neighbour
diffusion kernel run for diffusion time `t`. The `:diffusion` method of
[`embed_intrinsic`](@ref).
"""
function diffusion_map(X::AbstractMatrix{<:Real}; k::Int=10, d::Int=3, t::Real=1.0)
    D = pairwise_distances(X)
    n = size(D, 1)
    G = knn_graph(D, k)
    edges = [G[i, j] for i in 1:n for j in i+1:n if isfinite(G[i, j]) && G[i, j] > 0]
    ε = isempty(edges) ? 1.0 : median(edges)^2
    W = zeros(n, n)
    @inbounds for i in 1:n, j in 1:n
        isfinite(G[i, j]) && (W[i, j] = exp(-G[i, j]^2 / ε))
    end
    W = (W + W') / 2
    deg = vec(sum(W, dims=2)); deg[deg .< 1e-12] .= 1e-12
    dinv = 1.0 ./ sqrt.(deg)
    M = (dinv * dinv') .* W
    M = (M + M') / 2
    F = eigen(Symmetric(M))
    idx = sortperm(F.values, rev=true)
    coords = zeros(n, d)
    col = 0
    for r in 2:length(idx)          # skip trivial (constant) top eigenvector
        col += 1; col > d && break
        i = idx[r]
        λ = clamp(F.values[i], 0.0, 1.0)
        coords[:, col] = (dinv .* F.vectors[:, i]) .* (λ^t)
    end
    return coords
end

# Dispatcher. method ∈ {:isomap, :diffusion, :pca}. Falls back to PCA when there
# are too few points for a meaningful neighborhood graph.
"""
    embed_intrinsic(X; method=:isomap, k=10, d=3) -> Matrix

Embed the rows of the `n×D` data matrix `X` into `d` dimensions, preserving the data's
*intrinsic* geometry rather than its ambient coordinates. `method`: `:isomap`
(geodesic-distance preserving, via a `k`-nearest-neighbour graph), `:diffusion`
(diffusion maps), or `:pca` (plain linear PCA, for comparison). Returns an `n×d` matrix.

# Example
```julia
Y = embed_intrinsic(X; method=:isomap, k=10, d=3)   # unrolls a Swiss roll that PCA tangles
```
"""
function embed_intrinsic(X::AbstractMatrix{<:Real}; method::Symbol=:isomap, k::Int=10, d::Int=3)
    n = size(X, 1)
    (method == :pca || n < 4) && return pca_embed(X; d=d)
    kk = clamp(k, 1, n - 1)
    method == :diffusion && return diffusion_map(X; k=kk, d=d)
    return isomap(X; k=kk, d=d)
end

# --- Supervised: learn a Mahalanobis metric from labels (Relevant Component
# Analysis) so the embedding respects CLASS geometry. M = (avg within-class
# covariance)^{-1}: it shrinks nuisance directions (large within-class variance)
# and amplifies class-separating directions (small within-class variance), so
# low-variance-but-discriminative structure survives dimensionality reduction. ---
"""
    learn_metric(X, labels; reg=1e-3) -> Matrix

Learn a supervised (Relevant Component Analysis) metric from labelled data: a `D×D`
transform that shrinks within-class variation so class-discriminative directions
survive dimensionality reduction. Used by [`embed_supervised`](@ref).
"""
function learn_metric(X::AbstractMatrix{<:Real}, labels::AbstractVector{<:Integer}; reg::Float64=1e-3)
    n, d = size(X)
    C = zeros(d, d)
    total = 0
    for cls in unique(labels)
        idx = findall(==(cls), labels)
        length(idx) < 2 && continue
        Xc = @view X[idx, :]
        μ = sum(Xc, dims=1) ./ length(idx)
        Xd = Xc .- μ
        C .+= Xd' * Xd            # within-class scatter (summed)
        total += length(idx)
    end
    total == 0 && return Matrix{Float64}(I, d, d)
    C ./= total                   # average within-class covariance
    C = (C + C') / 2
    λ = max(reg * (tr(C) / d), 1e-8)
    M = inv(C + λ * I)
    return (M + M') / 2
end

# Symmetric PSD square root, so ‖√M·(x−y)‖ = Mahalanobis distance under M.
function metric_sqrt(M::AbstractMatrix{<:Real})
    E = eigen(Symmetric(Matrix(M)))
    return E.vectors * Diagonal(sqrt.(max.(E.values, 0.0))) * E.vectors'
end

# Whiten X (rows = points) by the metric M: Euclidean-in-whitened == Mahalanobis-in-X.
whiten(X::AbstractMatrix{<:Real}, M::AbstractMatrix{<:Real}) = X * metric_sqrt(M)

# Supervised intrinsic embedding: learn the metric from labels, whiten, then embed.
"""
    embed_supervised(X, labels; method=:isomap, k=10, d=3) -> Matrix

Supervised intrinsic embedding: learn a metric from `labels` ([`learn_metric`](@ref)),
then embed `X` under that metric so class structure is preserved even in
low-variance directions. Supervised companion to [`embed_intrinsic`](@ref).
"""
function embed_supervised(X::AbstractMatrix{<:Real}, labels::AbstractVector{<:Integer};
                          method::Symbol=:isomap, k::Int=10, d::Int=3, reg::Float64=1e-3)
    (isempty(labels) || length(labels) != size(X, 1) || length(unique(labels)) < 2) &&
        return embed_intrinsic(X; method=method, k=k, d=d)
    M = learn_metric(X, labels; reg=reg)
    Xw = whiten(X, M)
    return embed_intrinsic(Xw; method=method, k=k, d=d)
end

end # module
