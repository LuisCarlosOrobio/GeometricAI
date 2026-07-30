#!/bin/bash
# Complete compatibility fix script for DataVisualizationServiceBackend.jl

echo "Backing up original file..."
cp DataVisualizationServiceBackend.jl DataVisualizationServiceBackend.jl.backup

echo "Applying basic function name fixes..."
sed 's/register_parameters!/register_parameter!/g; s/train_with_optimizer!/train_with_manifold_optimizer!/g; s/backward, geometric_mse_loss, train!/backward, geometric_mse_loss, train_manifold_aware!/g' DataVisualizationServiceBackend.jl > DataVisualizationServiceBackend_temp.jl

echo "Fixing specific training function calls..."
# Fix the enhanced training call
sed -i 's/losses = train_with_optimizer_enhanced!(model, optimizer, training_data, training_targets;/losses = train_with_manifold_optimizer!(model, optimizer, training_data, training_targets, epochs;/' DataVisualizationServiceBackend_temp.jl

# Fix the function definition name
sed -i 's/function train_with_optimizer_enhanced!/function train_with_manifold_optimizer_wrapper!/' DataVisualizationServiceBackend_temp.jl

# Move the result back to the original filename
mv DataVisualizationServiceBackend_temp.jl DataVisualizationServiceBackend.jl

echo "Compatibility fixes applied to DataVisualizationServiceBackend.jl"
echo "Backup saved as DataVisualizationServiceBackend.jl.backup"
