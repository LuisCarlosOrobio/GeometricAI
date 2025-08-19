# Quick fixes for VR-ML Backend errors

# Fix 1: gesture_to_multivector function
function gesture_to_multivector(gesture::VRGesture)
    try
        # Convert quaternion orientation to rotation matrix
        quat = SVector{4}(gesture.orientation)
        
        # FIXED: Get rotation matrix directly, don't double-wrap
        rotation_matrix = LieGroups.rotation_from_quaternion(quat)
        
        # FIXED: Create SO3 object from the matrix directly
        rotation_obj = LieGroups.SO3(rotation_matrix)
        
        # Convert to rotor
        rotor_mv = LieGroups.to_rotor(rotation_obj)
        
        # Scale by gesture magnitude
        scaled_mv = gesture.magnitude * rotor_mv
        
        return scaled_mv
        
    catch e
        log_error("Error converting gesture to multivector", e)
        # Return proper identity multivector
        identity_components = zeros(8)
        identity_components[1] = 1.0
        return Multivector(3, identity_components)
    end
end

# Fix 2: regenerate_algorithm_code! function
function regenerate_algorithm_code!(state::UnifiedMLState)
    log_debug("Regenerating algorithm code from VR gestures", "CODEGEN")
    
    try
        start_time = time()
        
        # Generate code
        algorithm_code = generate_advanced_svm_algorithm_code(state)
        training_code = generate_advanced_training_code(state)
        evaluation_code = generate_evaluation_code(state)
        
        # Update state
        state.algorithm_code = algorithm_code
        state.training_code = training_code
        
        # FIXED: Use Dict{String, Any} for mixed types
        if !haskey(state.csv_metadata, "generated_code")
            state.csv_metadata["generated_code"] = Dict{String, Any}()
        end
        state.csv_metadata["generated_code"]["evaluation"] = evaluation_code
        state.csv_metadata["generated_code"]["generation_time"] = time()
        
        generation_time = (time() - start_time) * 1000
        log_performance("Code Generation", generation_time)
        
        # Calculate code complexity metrics
        code_stats = analyze_generated_code(algorithm_code, training_code)
        state.csv_metadata["code_statistics"] = code_stats
        
        log_debug("Generated $(length(algorithm_code)) chars of algorithm code", "CODEGEN")
        log_debug("Generated $(length(training_code)) chars of training code", "CODEGEN")
        log_debug("Code complexity: $(code_stats["complexity_score"])", "CODEGEN")
        
        return true
        
    catch e
        log_error("Error regenerating algorithm code", e)
        return false
    end
end

println("✓ Backend error fixes loaded. Replace the problematic functions with these fixed versions.")
