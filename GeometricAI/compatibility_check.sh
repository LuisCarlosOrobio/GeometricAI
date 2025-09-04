#!/bin/bash
# Run from /home/yuki/GeometricAI/GeometricAI directory

echo "=== Checking for remaining function name issues ==="
grep -n "register_parameters!\|train_with_optimizer!" examples/DataVisualizationServiceBackend.jl

echo -e "\n=== Checking function calls against library exports ==="
grep -n "GeometricAI\." examples/DataVisualizationServiceBackend.jl > backend_calls.txt
grep -n "export" src/GeometricAI.jl src/neural/*.jl src/manifolds/*.jl > library_exports.txt

sed 's/.*GeometricAI\.\([a-zA-Z_][a-zA-Z0-9_!]*\).*/\1/' backend_calls.txt | sort -u > backend_functions.txt
grep -o '\b[a-zA-Z_][a-zA-Z0-9_!]*\b' library_exports.txt | grep -v "export\|module" | sort -u > exported_functions.txt

echo "Functions called by backend:"
cat backend_functions.txt

echo -e "\nFunctions exported by library:"
cat exported_functions.txt

echo -e "\nFunctions in backend NOT exported by library:"
comm -23 backend_functions.txt exported_functions.txt

echo -e "\n=== Checking import statements ==="
grep -n "^using.*GeometricAI" examples/DataVisualizationServiceBackend.jl

echo -e "\n=== Checking training function calls ==="
grep -n -A 2 "train_with_manifold_optimizer!" examples/DataVisualizationServiceBackend.jl

echo -e "\n=== Basic syntax check with project environment ==="
julia --project=. -e "
try
    include(\"examples/DataVisualizationServiceBackend.jl\")
    println(\"✓ File loads successfully\")
catch e
    println(\"✗ Syntax/loading error: \", e)
end
"
