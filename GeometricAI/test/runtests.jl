# Put this in GeometricAI/test/runtests.jl
using GeometricAI
using Test

@testset "GeometricAI.jl" begin
    @testset "Core functionality" begin
        # Test scalar creation
        s = scalar(2.0, 3)
        @test s.components[1] == 2.0
        @test length(s.components) == 8  # 2^3
        
        # Test vector creation
        v1 = vector([1.0, 0.0, 0.0])
        v2 = vector([0.0, 1.0, 0.0])
        @test v1.components[2] == 1.0
        @test v2.components[3] == 1.0
        
        # Test geometric product
        gp = geometric_product(v1, v2)
        @test isa(gp, Multivector)
        
        # Test wedge product (should produce a bivector)
        wp = wedge_product(v1, v2)
        @test isa(wp, Multivector)
        @test wp.components[5] ≈ 1.0  # e12 component
        
        # Test inner product
        ip = inner_product(v1, v2)
        @test ip.components[1] ≈ 0.0  # Orthogonal vectors
        
        # Test reverse operation
        bv = wedge_product(v1, v2)
        bv_rev = reverse(bv)
        @test bv_rev.components[5] ≈ -bv.components[5]
        
        # Test grade extraction
        g0 = grade(gp, 0)
        g1 = grade(gp, 1)
        g2 = grade(gp, 2)
        @test isa(g0, Multivector)
        @test isa(g1, Multivector)
        @test isa(g2, Multivector)
        
        # Test geometric properties
        self_wedge = wedge_product(v1, v1)
        @test all(≈(0.0), self_wedge.components)  # v ∧ v = 0
        
        self_inner = inner_product(v1, v1)
        @test self_inner.components[1] ≈ 1.0  # ||v1||² = 1
    end
end
