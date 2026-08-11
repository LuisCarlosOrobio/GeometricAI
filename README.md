# GeometricAI

[![CI](https://github.com/LuisCarlosOrobio/GeometricAI/actions/workflows/CI.yml/badge.svg)](https://github.com/LuisCarlosOrobio/GeometricAI/actions/workflows/CI.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A **geometric machine-learning** library in Julia: geometric algebra
(Clifford Cl(3,0)), Lie groups (SO(3)/SE(3)), Riemannian manifolds, intrinsic
manifold learning, and neural/optimization primitives that respect the geometry of
the data — not just its coordinates. It is written from scratch on purpose — as a
didactic exercise and as a self-contained engine for a VR system — so it carries
almost no dependencies. It is *not* a replacement for Julia's established manifold
and geometric-algebra packages; see [Relation to other packages](#relation-to-other-packages).

The goal is *geometric AI in the intrinsic sense*: represent data by its own curved
geometry (geodesic distances, learned metrics), build models with genuinely
geometric structure (geometric-product layers, manifold optimization), and keep the
math honest — every exported operation is tested against a known reference.

> **Status: v0.1, research-grade.** The core (geometric algebra, SO(3)/SE(3),
> geometric-product layer, intrinsic embeddings, Riemannian optimizer, curvature,
> geodesics/distances) is verified by the 94-test suite. Some pieces are explicitly experimental — see
> [Status](#status) before relying on them.

<p align="center">
  <img src="assets/so3_geodesic.gif" width="45%" alt="SO(3) geodesic">
  <img src="assets/se3_geodesic.gif" width="45%" alt="SE(3) geodesic">
</p>

## Relation to other packages

Julia already has a mature, well-engineered ecosystem for this mathematics: the
JuliaManifolds stack — [Manifolds.jl](https://github.com/JuliaManifolds/Manifolds.jl),
[ManifoldsBase.jl](https://github.com/JuliaManifolds/ManifoldsBase.jl),
[LieGroups.jl](https://github.com/JuliaManifolds/LieGroups.jl), and
[Manopt.jl](https://github.com/JuliaManifolds/Manopt.jl) — for manifolds, Lie groups,
and Riemannian optimization;
[GeometricMachineLearning.jl](https://github.com/JuliaGNI/GeometricMachineLearning.jl)
for structure-preserving machine learning; and
[Grassmann.jl](https://github.com/chakravala/Grassmann.jl),
[Multivectors.jl](https://github.com/digitaldomain/Multivectors.jl),
[CliffordAlgebras.jl](https://github.com/JuliaGeometricAlgebra/CliffordAlgebras.jl),
and [CliffordNumbers.jl](https://github.com/Tortar/CliffordNumbers.jl) for
geometric/Clifford algebra. GeometricAI does not aim to replace any of them — if you
are doing production manifold optimization you should reach for the JuliaManifolds
stack, which is far more general, better tested, and actively maintained. It was
written from scratch as a didactic exercise and as a self-contained engine for the VR
system described below, which is why it deliberately carries almost no dependencies.
What differs here is scope rather than depth: it is one small package spanning Clifford
algebra, Lie groups, intrinsic manifold learning, and Riemannian optimization together,
whereas the ecosystem packages are specialized and interoperate through the shared
`ManifoldsBase` interface. Treat it as a compact, self-contained take on these ideas,
not as a production alternative to the specialized libraries.

## Features

- **Geometric algebra** — `Multivector`, geometric/wedge/inner products, rotors,
  grades, reversion (Cl(3,0), Euclidean signature).
- **Lie groups** — SO(3) and SE(3): exp/log, adjoints, geodesics (slerp/sclerp),
  bi-invariant distance, axis-angle/Euler/quaternion charts.
- **Riemannian geometry** — `StatisticalManifold` with Christoffel symbols, geodesic
  integration, exponential/logarithmic maps, connection-based parallel transport,
  and sectional curvature.
- **Intrinsic manifold learning** — Isomap and diffusion maps (geodesic-distance
  preserving), plus a supervised metric (Relevant Component Analysis) — a drop-in
  replacement for linear PCA that keeps the data's intrinsic structure.
- **Riemannian optimization** — optimization on the sphere, SPD, and Stiefel
  manifolds; a Riemannian Adam that parallel-transports momentum; Fréchet (Karcher)
  mean; a trainable manifold-valued layer.
- **Geometric neural networks** — `GeometricProductLayer`, a genuinely geometric
  layer `y = Σₖ Lₖ ⊗ x ⊗ Rₖ + b` (weights are multivectors, the forward pass is the
  geometric product) with exact analytic gradients.

## Installation

```julia
using Pkg
Pkg.add(url="https://github.com/LuisCarlosOrobio/GeometricAI")
using GeometricAI
```

Or clone and activate it directly:

```bash
git clone https://github.com/LuisCarlosOrobio/GeometricAI
cd GeometricAI
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Requires Julia ≥ 1.10.

## Quick start

**Geometric algebra — a rotor rotates a vector:**

```julia
using GeometricAI

e1 = vector([1.0, 0.0, 0.0]); e2 = vector([0.0, 1.0, 0.0])
geometric_product(e1, e1)          # e1² = 1  (scalar)
geometric_product(e1, e2)          # e12     (bivector)

# rotor R = cos(θ/2) − sin(θ/2)·e12 rotates e1 by 90° in the e1–e2 plane
θ = π/2
c = zeros(8); c[1] = cos(θ/2); c[4] = -sin(θ/2)
R = Multivector(3, c)
rotated = geometric_product(geometric_product(R, e1), GeometricAI.reverse(R))
rotated.components[2:4]            # ≈ [0, 1, 0]
```

**Intrinsic embedding — recover geometry PCA can't see:**

```julia
using GeometricAI

# X : n×d data matrix (rows = points). Isomap preserves geodesic structure;
# a linear PCA would tangle a curved manifold like a Swiss roll.
Y = embed_intrinsic(X; method = :isomap, k = 10, d = 3)   # n×3 embedding

# supervised: learn a metric from labels so class-discriminative (even
# low-variance) directions survive dimensionality reduction
Y = ManifoldLearning.embed_supervised(X, labels; method = :isomap, d = 3)
```

**Riemannian optimization on the sphere:**

```julia
using GeometricAI

# refine a unit hyperplane normal n ∈ S² (+ offset b) against labels y ∈ {−1,+1}
n, b, history = optimize_hyperplane_normal(X, y, n0, b0; lr = 0.1, epochs = 300)
# n stays exactly on the sphere; momentum is parallel-transported between steps
```

## Modules

| Module | What it provides |
|---|---|
| `GeometricAI` (core) | `Multivector`, geometric/wedge/inner products, rotors, grades |
| `LieGroups` | SO(3)/SE(3) exp·log, geodesics, distances, charts |
| `GeometricManifolds` | `StatisticalManifold`, Christoffel, geodesics, exp/log, transport, curvature |
| `ManifoldLearning` | Isomap, diffusion maps, learned (RCA) metric, supervised embedding |
| `RiemannianOptimization` | sphere/SPD/Stiefel, Riemannian Adam, Fréchet mean, trainable manifold layer |
| `GeometricClifford` | `GeometricProductLayer` (geometric neural network) |
| `GeometricVisualization` | plotting for multivectors / rotors (Plots.jl) |

## Status

**Verified (covered by the 94-test suite):** geometric algebra, SO(3)/SE(3) exp·log
and charts, `GeometricProductLayer` gradients, intrinsic embeddings, Riemannian
optimization on the sphere, sectional curvature, and `geodesic`/`distance` on SO(3),
SE(3), and `StatisticalManifold` (endpoints, symmetry, constant-speed geodesics, and
Euclidean distance on a flat metric).

**Experimental — use with care:**
- `StatisticalManifold` log-map and parallel transport are numerical/first-order
  approximations. `geodesic`/`distance` are now tested, but only on a flat metric —
  accuracy on strongly curved metrics is not guaranteed, and `parallel_transport`
  is not covered by the suite.
- The older `GeometricNeuralNetwork` / `GeometricBackprop` layers (e.g.
  `ManifoldLinearLayer`, `train_manifold_aware!`) are superseded by
  `GeometricProductLayer` + `RiemannianOptimization`, and are no longer exported.
- `GeometricOptimizers` contains additional retraction/Fisher code that is not part
  of the tested path, and is no longer exported.

Contributions and issue reports are welcome.

## Tests

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

## The bigger picture

This library was built as the engine for an interactive VR application — *sculpt a
machine-learning classifier with your hands by gesturing at the geometry of your
data*. That application (its HTTP backend and OpenXR/Quest frontend) lives in
separate repositories; this library stands on its own, but that use case is why the
geometry is first-class throughout. The `examples/` directory here holds small,
self-contained demos of the library itself (Lie-group geodesics, rotors, manifolds,
optimizers).

## License

[MIT](LICENSE) © 2025 Luis Carlos Orobio Barquín
