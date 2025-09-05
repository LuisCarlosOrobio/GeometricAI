# Fixed debug script for the associativity issue
using GeometricAI

println("=== TARGETED GEOMETRIC PRODUCT DEBUG ===")

# Test the exact failing case from dimension 2
a_components = [0.7883556016042917, -0.8798585959543993, -0.873793482209626, -0.7332549644348927]
b_components = [-0.7021951987576804, -0.07258186804586991, -0.9129233863399265, 0.6316208311167526]

a = Multivector(2, a_components)
b = Multivector(2, b_components)

println("Testing the problematic case:")
println("a: ", a.components)
println("b: ", b.components)

# Step-by-step manual computation
function trace_geometric_product(mv1::Multivector{N}, mv2::Multivector{N}) where N
    println("\n--- Tracing geometric product computation ---")
    result = zeros(2^N)
    
    for i in 1:2^N
        for j in 1:2^N
            if abs(mv1.components[i]) > 1e-15 && abs(mv2.components[j]) > 1e-15
                idx_i, idx_j = i-1, j-1
                
                println("Processing components $i, $j (0-based: $idx_i, $idx_j)")
                println("  mv1[$i] = $(mv1.components[i])")
                println("  mv2[$j] = $(mv2.components[j])")
                
                sign = GeometricAI.compute_sign(idx_i, idx_j)
                result_idx = idx_i ⊻ idx_j + 1
                contribution = sign * mv1.components[i] * mv2.components[j]
                
                println("  sign = compute_sign($idx_i, $idx_j) = $sign")
                println("  result_idx = $idx_i ⊻ $idx_j + 1 = $(idx_i ⊻ idx_j) + 1 = $result_idx")
                println("  contribution = $sign * $(mv1.components[i]) * $(mv2.components[j]) = $contribution")
                
                result[result_idx] += contribution
                println("  result[$result_idx] += $contribution -> $(result[result_idx])")
                println()
            end
        end
    end
    
    println("Final result: ", result)
    return Multivector(N, result)
end

# Test the computation
println("Manual computation of a*b:")
ab_manual = trace_geometric_product(a, b)

# Compare with library
ab_library = geometric_product(a, b)
println("\nLibrary result: ", ab_library.components)
println("Manual result:  ", ab_manual.components)
println("Match: ", isapprox_multivector(ab_manual, ab_library, atol=1e-15))

# Now test a simple case to verify our understanding
println("\n=== SIMPLE VERIFICATION ===")
simple_a = Multivector(2, [1.0, 1.0, 0.0, 0.0])  # 1 + e1
simple_b = Multivector(2, [0.0, 0.0, 1.0, 0.0])  # e2

println("Computing (1 + e1) * e2:")
println("Expected: e2 + e1*e2 = e2 + e12 = [0, 0, 1, 1]")

simple_result = trace_geometric_product(simple_a, simple_b)
println("Got: ", simple_result.components)

# Test if sign computation is correct for 2D
println("\n=== 2D SIGN TABLE ===")
println("idx_i  idx_j  compute_sign  binary_i  binary_j  expected")
for i in 0:3
    for j in 0:3
        sign = GeometricAI.compute_sign(i, j)
        binary_i = string(i, base=2, pad=2)
        binary_j = string(j, base=2, pad=2)
        
        # Manual expectation for 2D
        expected = 1
        if (i == 1 && j == 2) || (i == 2 && j == 1)  # e1*e2 or e2*e1
            expected = (i == 1 && j == 2) ? 1 : -1
        elseif i == 3 || j == 3  # Involving e12 (bivector)
            # e12 * e1 = -e2, e12 * e2 = e1, etc.
            if (i == 3 && j == 1) || (i == 1 && j == 3)  # e12*e1 or e1*e12
                expected = (i == 3) ? -1 : 1
            elseif (i == 3 && j == 2) || (i == 2 && j == 3)  # e12*e2 or e2*e12
                expected = (i == 3) ? 1 : -1
            elseif i == 3 && j == 3  # e12*e12
                expected = -1
            end
        end
        
        status = (sign == expected) ? "✓" : "✗"
        println("$i      $j      $sign           $binary_i     $binary_j     $expected    $status")
    end
end

# Check specific known products
println("\n=== VERIFICATION OF KNOWN PRODUCTS ===")
e1 = Multivector(2, [0.0, 1.0, 0.0, 0.0])
e2 = Multivector(2, [0.0, 0.0, 1.0, 0.0])
e12 = geometric_product(e1, e2)

println("e1: ", e1.components)
println("e2: ", e2.components)
println("e1*e2: ", e12.components)
println("Expected e12: [0.0, 0.0, 0.0, 1.0]")
println("Correct: ", isapprox(e12.components, [0.0, 0.0, 0.0, 1.0], atol=1e-12))

# Test e2*e1
e21 = geometric_product(e2, e1)
println("e2*e1: ", e21.components)
println("Expected -e12: [0.0, 0.0, 0.0, -1.0]")
println("Correct: ", isapprox(e21.components, [0.0, 0.0, 0.0, -1.0], atol=1e-12))

println("\n=== CONCLUSION ===")
println("If the basic products are correct but associativity fails,")
println("the issue is likely in how multiple components interact")
println("or in numerical precision during intermediate calculations.")
