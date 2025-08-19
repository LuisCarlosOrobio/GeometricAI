# Debug function for binary export
function debug_binary_export(state::UnifiedMLState)
    log_debug("=== DEBUGGING BINARY EXPORT ===", "DEBUG")
    
    try
        # Check state
        log_debug("Data points in state: $(length(state.curve_points))", "DEBUG")
        log_debug("Data meshes: $(length(state.data_meshes))", "DEBUG")
        log_debug("Algorithm meshes: $(length(state.algorithm_meshes))", "DEBUG")
        log_debug("Combined meshes: $(length(state.combined_meshes))", "DEBUG")
        log_debug("Visualization mode: $(state.visualization_mode)", "DEBUG")
        
        # Try to get meshes for export
        meshes_to_export = get_meshes_for_export(state)
        log_debug("Meshes selected for export: $(length(meshes_to_export))", "DEBUG")
        
        for (i, mesh) in enumerate(meshes_to_export)
            log_debug("Mesh $i:", "DEBUG")
            log_debug("  Label: $(get(mesh, "label", "unknown"))", "DEBUG")
            log_debug("  Vertices: $(length(get(mesh, "vertices", [])))", "DEBUG")
            log_debug("  Indices: $(length(get(mesh, "indices", [])))", "DEBUG")
            log_debug("  Colors: $(length(get(mesh, "colors", [])))", "DEBUG")
        end
        
        # Try validation
        validated_meshes = validate_meshes_for_export(meshes_to_export)
        log_debug("Validated meshes: $(length(validated_meshes))", "DEBUG")
        
        # Try binary conversion
        binary_data = meshes_to_optimized_binary(validated_meshes)
        log_debug("Binary data size: $(length(binary_data)) bytes", "DEBUG")
        
        # Check first few bytes
        if length(binary_data) >= 8
            mesh_count = reinterpret(UInt32, binary_data[1:4])[1]
            log_debug("Mesh count in binary: $(mesh_count)", "DEBUG")
            
            # Show first 16 bytes as hex
            hex_bytes = join([string(b, base=16, pad=2) for b in binary_data[1:min(16, length(binary_data))]], " ")
            log_debug("First bytes (hex): $hex_bytes", "DEBUG")
        end
        
        return binary_data
        
    catch e
        log_error("Error in debug binary export", e)
        return UInt8[]
    end
end
