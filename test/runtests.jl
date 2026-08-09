using GeometricAI
using Test
using LinearAlgebra, Statistics, Random

const GA  = GeometricAI
const GPC = GeometricAI.GeometricClifford
const GM  = GeometricAI.GeometricManifolds
const RO  = GeometricAI.RiemannianOptimization
const ML  = GeometricAI.ManifoldLearning

@testset "GeometricAI" begin

    @testset "Geometric algebra (Cl(3,0))" begin
        e1 = vector([1.0, 0.0, 0.0]); e2 = vector([0.0, 1.0, 0.0]); e3 = vector([0.0, 0.0, 1.0])
        # e_i^2 = 1
        @test geometric_product(e1, e1).components[1] ≈ 1.0
        @test geometric_product(e2, e2).components[1] ≈ 1.0
        @test geometric_product(e3, e3).components[1] ≈ 1.0
        # anticommutation e1 e2 = -e2 e1
        e12 = geometric_product(e1, e2); e21 = geometric_product(e2, e1)
        @test isapprox((e12 + e21).components, zeros(8); atol=1e-12)
        # orthogonal vectors: geometric product == wedge (pure bivector e12 at index 4)
        @test wedge_product(e1, e2).components[4] ≈ 1.0
        @test e12.components[4] ≈ 1.0
        # associativity
        Random.seed!(1)
        a = Multivector(3, randn(8).*0.1); b = Multivector(3, randn(8).*0.1); c = Multivector(3, randn(8).*0.1)
        lhs = geometric_product(geometric_product(a,b),c)
        rhs = geometric_product(a,geometric_product(b,c))
        @test isapprox(lhs.components, rhs.components; atol=1e-10)
    end

    @testset "Rotors rotate vectors" begin
        e1 = vector([1.0,0.0,0.0])
        θ = π/2
        c = zeros(8); c[1]=cos(θ/2); c[4]=-sin(θ/2)
        R = Multivector(3, c); Rrev = GA.reverse(R)
        rot = geometric_product(geometric_product(R, e1), Rrev)  # rotate e1 by 90° in e12-plane
        @test isapprox(rot.components[2:4], [0.0, 1.0, 0.0]; atol=1e-9)
    end

    @testset "Lie groups SO(3)/SE(3)" begin
        LG = GA.LieGroups
        Random.seed!(2)
        for _ in 1:20
            ω = randn(3); ω .*= (2.0/max(norm(ω),1e-9))*rand()
            R = LG.exp(LG.so3(ω))
            @test isapprox(LG.log(R).vector, ω; atol=1e-8)          # SO(3) log∘exp
            v = randn(3)
            g = LG.exp(LG.se3(ω, v)); ξ = LG.log(g)
            @test isapprox(ξ.angular, ω; atol=1e-8)                 # SE(3) round-trip
            @test isapprox(ξ.linear,  v; atol=1e-8)
        end
        # quaternion for 90° about +z maps x-axis to +y
        Rq = LG.rotation_from_quaternion([0.0,0.0,sin(π/4),cos(π/4)]).matrix
        @test isapprox(Rq*[1.0,0,0], [0.0,1.0,0.0]; atol=1e-9)
    end

    @testset "GeometricProductLayer (geometric NN)" begin
        Random.seed!(3)
        layer = GPC.GeometricProductLayer(3, 2; seed=1)
        x = Multivector(3, randn(8)); g = randn(8)
        dx, dL, dR, db = GPC.backward(layer, x, g)
        loss(l, xx) = dot(g, GPC.forward(l, xx).components)
        h = 1e-6; maxerr = 0.0
        for j in 1:8
            xp = copy(x.components); xp[j]+=h; xm = copy(x.components); xm[j]-=h
            num = (loss(layer, Multivector(3,xp)) - loss(layer, Multivector(3,xm)))/(2h)
            maxerr = max(maxerr, abs(num - dx[j]))
        end
        @test maxerr < 1e-6                                         # analytic grad == finite diff
        # grades ≥ 2 genuinely participate (unlike a plain vector layer)
        xa = Multivector(3, [0.5,1,-0.3,0,0.7,0,0,0]); xb = Multivector(3, [0.5,1,-0.3,2,0.7,-1.5,0.7,1.1])
        @test maximum(abs.(GPC.forward(layer,xa).components .- GPC.forward(layer,xb).components)) > 1e-6
    end

    @testset "Intrinsic embedding beats PCA (Swiss roll)" begin
        Random.seed!(7)
        n = 360   # dense enough that the kNN graph doesn't short-circuit the roll
        t = sort(rand(n)).*(3π) .+ 1.5π; hgt = rand(n).*2 .- 1
        roll = hcat(t.*cos.(t), hgt, t.*sin.(t))
        X = roll * randn(3,10) .+ 0.02.*randn(n,10)
        iso = embed_intrinsic(X; method=:isomap, k=10, d=3)
        pca = embed_intrinsic(X; method=:pca, d=3)
        @test size(iso) == (n,3) && all(isfinite, iso)
        corr(E) = (De=ML.pairwise_distances(E);
                   cor([De[i,j] for i in 1:n for j in i+1:n],
                       [abs(t[i]-t[j]) for i in 1:n for j in i+1:n]))
        @test corr(iso) > corr(pca) + 0.3                          # preserves intrinsic geometry
    end

    @testset "Riemannian optimizer (sphere S²)" begin
        Random.seed!(4)
        p = RO.sphere_project(randn(3)); q = RO.sphere_project(randn(3))
        @test isapprox(RO.sphere_exp(p, RO.sphere_log(p,q)), q; atol=1e-9)   # exp∘log
        v = RO.sphere_proj_tangent(p, randn(3)); w = RO.sphere_proj_tangent(p, randn(3))
        tv = RO.sphere_transport(p,q,v); tw = RO.sphere_transport(p,q,w)
        @test abs(dot(tv,tw) - dot(v,w)) < 1e-9                    # transport is isometric
        @test abs(dot(q, tv)) < 1e-9                              # lands in T_q
        # optimize a hyperplane normal; must stay on-manifold and recover the direction
        wstar = RO.sphere_project([1.0,-0.5,0.3]); Xd = randn(200,3)
        y = Float64[(dot(Xd[i,:],wstar)+0.2)>0 ? 1.0 : -1.0 for i in 1:200]
        nR,_,hist = optimize_hyperplane_normal(Xd, y, RO.sphere_project([0.0,1,0]), 0.0; lr=0.15, epochs=400)
        @test abs(norm(nR)-1.0) < 1e-9
        @test abs(dot(nR, wstar)) > 0.95
        @test hist[end] < 0.5*hist[1]
    end

    @testset "Sectional curvature (sphere = 1/r²)" begin
        dim = 2
        mkchart(p) = p.components[2:1+dim]
        invchart = coords -> (c=zeros(8); c[1]=1.0; for i in 1:dim; c[1+i]=coords[i]; end; Multivector(3,c))
        nump = Dict{Symbol,Float64}(:finite_diff_h=>1e-5,:curvature_h=>1e-3,:chart_tolerance=>1e-8,
                                    :max_iterations=>100.0,:convergence_tol=>1e-10)
        cache = Dict{Tuple{Vector{Float64},Vector{Float64}},Float64}()
        pts = Multivector{3}[invchart([0.3,0.4]), invchart([0.5,0.6])]
        r = 2.0
        M = GM.StatisticalManifold{3}(pts, p->(θ=p.components[2]; [r^2 0.0; 0.0 r^2*sin(θ)^2]),
                                      dim, mkchart, invchart, :levi_civita, cache, nump)
        pt = (c=zeros(8); c[1]=1.0; c[2]=π/2; c[3]=0.7; Multivector(3,c))
        u = (c=zeros(8); c[2]=1.0; Multivector(3,c)); v = (c=zeros(8); c[3]=1.0; Multivector(3,c))
        @test abs(GM.sectional_curvature(M, pt, u, v) - 1/r^2) < 0.05*(1/r^2) + 0.01
    end

    @testset "geodesic & distance (LieGroup + StatisticalManifold)" begin
        LG = GA.LieGroups

        # --- SO(3): geodesic = slerp, distance = ‖log(g1·g2⁻¹)‖ ---
        R1 = LG.exp(LG.so3([0.2, -0.1, 0.3])); R2 = LG.exp(LG.so3([-0.15, 0.25, 0.1]))
        @test distance(R1, R1) < 1e-9                                       # d(g,g) = 0
        @test distance(R1, R2) > 0
        @test isapprox(distance(R1, R2), distance(R2, R1); atol=1e-9)       # symmetric
        @test distance(geodesic(R1, R2, 0.0), R1) < 1e-9                    # endpoint t=0
        @test distance(geodesic(R1, R2, 1.0), R2) < 1e-9                    # endpoint t=1
        @test isapprox(distance(R1, geodesic(R1, R2, 0.5)),                 # constant speed
                       0.5*distance(R1, R2); atol=1e-6)

        # --- SE(3): geodesic = sclerp ---
        g1 = LG.exp(LG.se3([0.1,0.2,-0.1], [0.3,-0.2,0.1]))
        g2 = LG.exp(LG.se3([-0.2,0.05,0.15], [0.1,0.25,-0.3]))
        @test distance(g1, g1) < 1e-9
        @test isapprox(distance(g1, g2), distance(g2, g1); atol=1e-9)
        @test distance(geodesic(g1, g2, 0.0), g1) < 1e-9
        @test distance(geodesic(g1, g2, 1.0), g2) < 1e-9

        # --- StatisticalManifold with a flat metric (G ≡ I): geodesics are straight
        # lines in chart coords and distance is Euclidean. This exercises the exp/log
        # path directly — the same path whose silent try/catch fallback previously
        # masked a bug (a failure now throws instead of degrading to interpolation).
        dim = 2
        mkchart(p) = p.components[2:1+dim]
        invchart = coords -> (c=zeros(8); c[1]=1.0; for i in 1:dim; c[1+i]=coords[i]; end; Multivector(3,c))
        nump = Dict{Symbol,Float64}(:finite_diff_h=>1e-6,:curvature_h=>1e-3,:chart_tolerance=>1e-10,
                                    :max_iterations=>200.0,:convergence_tol=>1e-12)
        cache = Dict{Tuple{Vector{Float64},Vector{Float64}},Float64}()
        pts = Multivector{3}[invchart([0.0,0.0]), invchart([0.1,0.0])]
        M = GM.StatisticalManifold{3}(pts, p->[1.0 0.0; 0.0 1.0], dim, mkchart, invchart,
                                      :levi_civita, cache, nump)
        p1 = invchart([0.10, 0.05]); p2 = invchart([0.16, 0.13])
        @test distance(M, p1, p1) < 1e-8                                    # d(p,p) = 0
        @test isapprox(distance(M, p1, p2), norm(mkchart(p1) - mkchart(p2)); atol=1e-6)  # Euclidean
        @test isapprox(distance(M, p1, p2), distance(M, p2, p1); atol=1e-6)  # symmetric
        mid = mkchart(geodesic(M, p1, p2, 0.5))
        @test isapprox(mid, 0.5 .* (mkchart(p1) + mkchart(p2)); atol=1e-6)   # straight-line midpoint
    end

end
