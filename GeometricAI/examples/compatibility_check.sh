# 1. Check if any old function names still exist
echo "=== Checking for remaining function name issues ==="
grep -n "register_parameters!\|train_with_optimizer!" DataVisualizationServiceBackend.jl

# 2. Verify all GeometricAI function calls match library exports
echo -e "\n=== Checking function calls against library exports ==="
grep -n "GeometricAI\." DataVisualizationServiceBackend.jl > backend_calls.txt
grep -n "export" ../src/GeometricAI.jl ../src/neural/*.jl ../src/manifolds/*.jl > library_exports.txt

# Extract just the function names from backend calls
sed 's/.*GeometricAI\.\([a-zA-Z_][a-zA-Z0-9_!]*\).*/\1/' backend_calls.txt | sort -u > backend_functions.txt

# Extract just the exported function names
grep -o '\b[a-zA-Z_][a-zA-Z0-9_!]*\b' library_exports.txt | grep -v "export\|module" | sort -u > exported_functions.txt

echo "Functions called by backend:"
cat backend_functions.txt

echo -e "\nFunctions exported by library:"
cat exported_functions.txt

echo -e "\nFunctions in backend NOT exported by library:"
comm -23 backend_functions.txt exported_functions.txt

# 3. Check for import issues
echo -e "\n=== Checking import statements ==="
grep -n "^using.*GeometricAI" DataVisualizationServiceBackend.jl

# 4. Check for remaining type/constructor issues
echo -e "\n=== Checking Multivector usage ==="
grep -n "Multivector(" DataVisualizationServiceBackend.jl | head -5

# 5. Verify training function signatures match
echo -e "\n=== Checking training function calls ==="
grep -n -A 2 "train_with_manifold_optimizer!" DataVisualizationServiceBackend.jl

# 6. Try to syntax check the file (this will catch basic Julia syntax errors)
echo -e "\n=== Basic syntax check ==="
julia -e "
try
    include(\"DataVisualizationServiceBackend.jl\")
    println(\"✓ File loads successfully\")
catch e
    println(\"✗ Syntax/loading error: \", e)
end
"

# Clean up temporary files
rm -f backend_calls.txt library_exports.txt backend_functions.txt exported_functions.txt
