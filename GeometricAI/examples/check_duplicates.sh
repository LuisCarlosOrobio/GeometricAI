# Check for duplicate function definitions in your Julia backend
# Run this in the directory containing your backend file

echo "🔍 Checking for duplicate function definitions..."
echo "=================================================="

# Extract all function definitions and count occurrences
grep -n "^function\|^struct" DataVisualizationServiceBackend.jl | \
awk '{
    # Extract function/struct name
    if ($0 ~ /^[0-9]+:function/) {
        match($0, /function\s+([a-zA-Z_][a-zA-Z0-9_!]*)/);
        if (RSTART > 0) {
            name = substr($0, RSTART+9);
            gsub(/\(.*/, "", name);
            gsub(/\s/, "", name);
            funcs[name]++;
            lines[name] = lines[name] $1 " ";
        }
    }
    else if ($0 ~ /^[0-9]+:struct/) {
        match($0, /struct\s+([a-zA-Z_][a-zA-Z0-9_]*)/);
        if (RSTART > 0) {
            name = substr($0, RSTART+7);
            gsub(/\s.*/, "", name);
            structs[name]++;
            struct_lines[name] = struct_lines[name] $1 " ";
        }
    }
}
END {
    print "🔴 DUPLICATE FUNCTIONS:"
    duplicates = 0
    for (name in funcs) {
        if (funcs[name] > 1) {
            print "  ❌ " name " (" funcs[name] " times) at lines: " lines[name]
            duplicates++
        }
    }
    
    print "\n🔴 DUPLICATE STRUCTS:"
    for (name in structs) {
        if (structs[name] > 1) {
            print "  ❌ " name " (" structs[name] " times) at lines: " struct_lines[name]
            duplicates++
        }
    }
    
    if (duplicates == 0) {
        print "✅ No duplicate function/struct definitions found!"
    } else {
        print "\n⚠️  Found " duplicates " duplicate definitions that could cause conflicts!"
    }
}'

echo ""
echo "🔍 Checking specifically for training-related function duplicates..."
echo "======================================================================"

# Check for specific training functions
training_functions=(
    "train_with_full_geometric_ai!"
    "create_manifold_aware_model"
    "create_advanced_riemannian_optimizer"
    "prepare_manifold_training_data"
    "process_training_gesture!"
    "geometric_training_loop!"
)

for func in "${training_functions[@]}"; do
    count=$(grep -c "^function $func" DataVisualizationServiceBackend.jl)
    if [ $count -gt 1 ]; then
        echo "❌ $func: $count definitions found"
        grep -n "^function $func" DataVisualizationServiceBackend.jl
    elif [ $count -eq 1 ]; then
        echo "✅ $func: 1 definition (OK)"
    else
        echo "⚠️  $func: 0 definitions (missing?)"
    fi
done

echo ""
echo "🔍 Checking for _fixed suffix functions that should be removed..."
echo "=================================================================="

grep -n "_fixed" DataVisualizationServiceBackend.jl | grep "function" | \
awk -F: '{print "❌ Line " $1 ": " $2}' || echo "✅ No _fixed functions found!"

echo ""
echo "🔍 Summary of all function definitions (first occurrence only)..."
echo "=================================================================="

grep -n "^function" DataVisualizationServiceBackend.jl | \
awk -F: '{
    match($2, /function\s+([a-zA-Z_][a-zA-Z0-9_!]*)/);
    if (RSTART > 0) {
        name = substr($2, RSTART+9);
        gsub(/\(.*/, "", name);
        gsub(/\s/, "", name);
        if (!seen[name]) {
            print "  📍 Line " $1 ": " name
            seen[name] = 1
        }
    }
}' | sort

echo ""
echo "🎯 Quick fix command to remove _fixed functions:"
echo "sed -i '/_fixed/d' DataVisualizationServiceBackend.jl"
