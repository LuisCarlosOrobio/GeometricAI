"""
Handle /visualize_data endpoint - returns binary mesh data (what Android expects)
"""
function handle_visualize_data(request::HTTP.Request)
    try
        log_debug("=== VISUALIZE_DATA ENDPOINT CALLED ===", "VIZ")
        
        # Process the multipart form data (same logic as handle_csv_upload)
        content_type = HTTP.header(request, "Content-Type", "")
        log_debug("Content-Type: $content_type", "VIZ")
        
        if contains(content_type, "multipart/form-data")
            boundary_match = match(r"boundary=([^;,\s]+)", content_type)
            if boundary_match === nothing
                log_debug("No boundary found", "VIZ")
                return HTTP.Response(400, "Invalid multipart data")
            end
            
            boundary = "--" * boundary_match.captures[1]
            body_string = String(request.body)
            parts = split(body_string, boundary)
            
            csv_content = ""
            for (i, part) in enumerate(parts)
                if i == 1 || i == length(parts) || isempty(strip(part))
                    continue
                end
                
                header_end = findfirst("\r\n\r\n", part)
                if header_end === nothing
                    header_end = findfirst("\n\n", part)
                end
                if header_end === nothing
                    continue
                end
                
                headers_text = part[1:header_end[1]-1]
                content = rstrip(part[header_end[end]+1:end], ['\r', '\n', '-'])
                
                if contains(headers_text, "Content-Disposition") && contains(headers_text, "filename")
                    log_debug("Found CSV file in multipart data", "VIZ")
                    csv_content = content
                    break
                end
            end
            
            if !isempty(csv_content)
                temp_file = "temp_viz.csv"
                write(temp_file, csv_content)
                
                log_debug("Processing CSV for visualization", "VIZ")
                
                # Process CSV exactly like handle_csv_upload but don't return JSON
                success = process_csv_file!(ML_STATE, temp_file)
                if success
                    analyze_geometric_patterns!(ML_STATE)
                    points_success = generate_points_from_csv!(ML_STATE)
                    
                    # Generate meshes for visualization
                    if points_success && !isempty(ML_STATE.curve_points)
                        log_debug("Generating meshes for binary export", "VIZ")
                        vis_mode = "points"
                        params = Dict{String, Any}()
                        
                        try
                            mesh_data = create_sculptable_mesh_from_points(ML_STATE.curve_points, vis_mode, params)
                            data_mesh = Dict{String, Any}(
                                "vertices" => [collect(v) for v in mesh_data.vertices],
                                "indices" => collect(mesh_data.indices),
                                "colors" => collect(mesh_data.colors),
                                "metadata" => mesh_data.metadata,
                                "label" => "CSV_Data",
                                "type" => "data_visualization"
                            )
                            ML_STATE.data_meshes = [data_mesh]
                            log_debug("Created mesh with $(length(mesh_data.vertices)) vertices for export", "VIZ")
                        catch e
                            log_error("Error creating visualization mesh", e)
                        end
                    end
                end
                
                try
                    rm(temp_file)
                catch
                end
            end
        end
        
        # Export binary mesh data (what Android expects)
        log_debug("Exporting binary mesh data for Android", "VIZ")
        binary_data = debug_binary_export(ML_STATE)  # Use debug version to see what's happening
        
        log_debug("Returning $(length(binary_data)) bytes of binary data", "VIZ")
        
        # Return binary data with proper headers
        headers = [
            "Content-Type" => "application/octet-stream",
            "Content-Length" => string(length(binary_data)),
            "Access-Control-Allow-Origin" => "*",
            "Access-Control-Allow-Methods" => "GET, POST, OPTIONS",
            "Access-Control-Allow-Headers" => "Content-Type"
        ]
        
        return HTTP.Response(200, headers, binary_data)
        
    catch e
        log_error("Error in visualize_data handler", e)
        error_binary = create_error_mesh_binary()
        headers = [
            "Content-Type" => "application/octet-stream",
            "Content-Length" => string(length(error_binary))
        ]
        return HTTP.Response(500, headers, error_binary)
    end
end
