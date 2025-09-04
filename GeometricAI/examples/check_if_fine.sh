#!/bin/bash

# Check that the problematic patterns are gone
echo "=== Checking fixes ==="

echo "1. RiemannianAdamManifold references:"
grep -n "RiemannianAdamManifold" DataVisualizationServiceBackend.jl || echo "✅ All fixed"

echo "2. register_parameter! references:"
grep -n "register_parameter!" DataVisualizationServiceBackend.jl || echo "✅ All removed"

echo "3. train_with_manifold_optimizer! references:"
grep -n "train_with_manifold_optimizer!" DataVisualizationServiceBackend.jl || echo "✅ All fixed"

echo "4. Checking for correct replacements:"
echo "   - RiemannianAdam usage:"
grep -c "RiemannianAdam" DataVisualizationServiceBackend.jl

echo "   - train_manifold_aware! usage:"
grep -c "train_manifold_aware!" DataVisualizationServiceBackend.jl

echo "   - Multivector{3} usage:"
grep -c "Multivector{3}" DataVisualizationServiceBackend.jl
