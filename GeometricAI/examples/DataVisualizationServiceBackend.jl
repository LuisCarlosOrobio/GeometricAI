using Sockets
using GeometryBasics
using Colors
using LinearAlgebra
using StaticArrays
using Random

# Import from GeometricAI library
using GeometricAI
using GeometricAI.GeometricManifolds
using GeometricAI.GeometricNeuralNetwork
using GeometricAI.GeometricVisualization

# Add CSV utilities 
using CSV
using DataFrames
using Statistics
using MultivariateStats  # For PCA
const Point3f0 = Point3{Float32}

# CRITICAL SAFETY LIMITS
const MAX_VERTICES_PER_MESH = 100000
const MAX_INDICES_PER_MESH = 300000
const MAX_MESHES = 100
const MAX_BINARY_SIZE = 100 * 1024 * 1024  # 50MB limit
const MAX_CSV_SIZE = 10 * 1024 * 1024     # 10MB CSV limit
const MAX_CSV_ROWS = 10000                 # Maximum rows to process
const MAX_CSV_COLS = 50                    # Maximum columns to process

# Add debug logging function
function log_debug(message)
    println("[DEBUG] ", message)
end

# Validate multivector before creating points
function validate_multivector(mv::Multivector{N}) where N
    for component in mv.components
        if !isfinite(component)
            return false
        end
        if abs(component) > 1000.0  # Reasonable bounds
            return false
        end
    end
    return true
end

# Safe multivector creation with validation
function safe_vector(components::Vector{Float64})
    # Validate and clamp components
    safe_components = Float64[]
    for comp in components
        if !isfinite(comp)
            push!(safe_components, 0.0)
        else
            push!(safe_components, clamp(comp, -1000.0, 1000.0))
        end
    end
    
    try
        mv = vector(safe_components)
        return validate_multivector(mv) ? mv : vector(Float64[0.0, 0.0, 0.0])
    catch e
        log_debug("Error creating multivector: $(e)")
        return vector(Float64[0.0, 0.0, 0.0])
    end
end

# Create a minimal error mesh when something goes wrong
function create_error_mesh()
    log_debug("Creating error mesh")
    buffer = IOBuffer()
    
    # One mesh with one triangle
    write(buffer, UInt32(1))     # One mesh
    write(buffer, UInt32(3))     # Three vertices 
    write(buffer, UInt32(3))     # Three indices
    
    # Red color for error indication
    write(buffer, Float32(1.0))  # R
    write(buffer, Float32(0.0))  # G  
    write(buffer, Float32(0.0))  # B
    write(buffer, Float32(1.0))  # A
    
    # Error label
    error_label = "Error"
    write(buffer, UInt32(length(error_label)))
    write(buffer, error_label)
    
    # Three vertices forming a small triangle
    write(buffer, Float32(0.0))   # V1: X
    write(buffer, Float32(0.0))   # V1: Y
    write(buffer, Float32(0.0))   # V1: Z
    
    write(buffer, Float32(0.1))   # V2: X
    write(buffer, Float32(0.0))   # V2: Y
    write(buffer, Float32(0.0))   # V2: Z
    
    write(buffer, Float32(0.0))   # V3: X
    write(buffer, Float32(0.1))   # V3: Y
    write(buffer, Float32(0.0))   # V3: Z
    
    # Triangle indices (0-based)
    write(buffer, UInt16(0))
    write(buffer, UInt16(1))
    write(buffer, UInt16(2))
    
    return take!(buffer)
end

# Function to convert multivector to 3D point
function multivector_to_point(mv::Multivector{N}) where N
    # Extract vector components (using first 3 dimensions)
    x = length(mv.components) > 1 ? mv.components[2] : 0.0  # First vector component
    y = length(mv.components) > 2 ? mv.components[3] : 0.0  # Second vector component if available
    z = length(mv.components) > 3 ? mv.components[4] : 0.0  # Third vector component if available

    # Validate coordinates
    x = isfinite(x) ? clamp(x, -1000.0, 1000.0) : 0.0
    y = isfinite(y) ? clamp(y, -1000.0, 1000.0) : 0.0
    z = isfinite(z) ? clamp(z, -1000.0, 1000.0) : 0.0

    return Point3f0(x, y, z)
end

# Fixed CSV processing with better error handling
function process_csv_file(file_path::String)
    log_debug("Processing CSV file: $(file_path)")
    
    if !isfile(file_path)
        log_debug("CSV file does not exist: $(file_path)")
        return DataFrame()
    end
    
    # Check file size
    file_size = filesize(file_path)
    if file_size > MAX_CSV_SIZE
        log_debug("CSV file too large: $(file_size) bytes (max $(MAX_CSV_SIZE))")
        return DataFrame()
    end
    
    if file_size == 0
        log_debug("CSV file is empty")
        return DataFrame()
    end
    
    try
        # Read with limits
        df = CSV.read(file_path, DataFrame, limit=MAX_CSV_ROWS)
        
        # Validate DataFrame
        if size(df, 1) == 0
            log_debug("CSV resulted in empty DataFrame")
            return DataFrame()
        end
        
        if size(df, 2) > MAX_CSV_COLS
            log_debug("Too many columns ($(size(df, 2))), taking first $(MAX_CSV_COLS)")
            df = df[:, 1:MAX_CSV_COLS]
        end
        
        log_debug("Successfully read CSV with $(size(df,1)) rows and $(size(df,2)) columns")
        return df
        
    catch e
        log_debug("Error reading CSV file: $(e)")
        return DataFrame()
    end
end

# Function to analyze geometric patterns in data
function analyze_geometric_patterns(df::DataFrame)
    log_debug("Analyzing geometric patterns in data")
    
    # Check if DataFrame is empty
    if size(df, 1) == 0 || size(df, 2) == 0
        log_debug("DataFrame is empty or invalid")
        return "point_cloud", Dict{String, Any}()
    end
    
    # Extract numerical columns only
    numeric_cols = names(df)[eltype.(eachcol(df)) .<: Number]
    if isempty(numeric_cols)
        log_debug("No numeric columns found in data")
        return "point_cloud", Dict{String, Any}()
    end
    
    try
        # Create numeric data matrix
        numeric_data = Matrix(df[:, numeric_cols])
        
        # Analyze patterns in the data
        patterns = Dict{String, Any}()
        
        # Check for missing values and fill with column means
        for i in 1:size(numeric_data, 2)
            col = numeric_data[:, i]
            missing_indices = ismissing.(col)
            if any(missing_indices)
                valid_vals = filter(!ismissing, col)
                if !isempty(valid_vals)
                    col_mean = mean(valid_vals)
                    numeric_data[missing_indices, i] .= col_mean
                else
                    numeric_data[:, i] .= 0.0
                end
            end
        end
        
        # CRITICAL: Validate numeric data
        if any(isnan, numeric_data) || any(isinf, numeric_data)
            log_debug("Data contains NaN or Inf values, cleaning...")
            
            # Replace NaN/Inf with column means
            for i in 1:size(numeric_data, 2)
                col = numeric_data[:, i]
                valid_indices = .!isnan.(col) .&& .!isinf.(col)
                
                if any(valid_indices)
                    col_mean = mean(col[valid_indices])
                    numeric_data[.!valid_indices, i] .= col_mean
                else
                    numeric_data[:, i] .= 0.0  # All invalid, set to zero
                end
            end
        end
        
        # Check data dimensions and store basic info
        n_rows, n_cols = size(numeric_data)
        patterns["dimensions"] = n_cols
        patterns["num_points"] = n_rows
        
        # Basic statistical analysis
        col_means = mean(numeric_data, dims=1)[:]
        col_stds = std(numeric_data, dims=1)[:]
        col_mins = minimum(numeric_data, dims=1)[:]
        col_maxs = maximum(numeric_data, dims=1)[:]
        
        patterns["col_means"] = col_means
        patterns["col_stds"] = col_stds
        patterns["col_range"] = col_maxs - col_mins
        
        # Calculate correlation matrix
        if n_cols > 1
            try
                corr_matrix = cor(numeric_data)
                patterns["correlation_matrix"] = corr_matrix
                
                # Measure of overall correlation (average absolute correlation)
                avg_correlation = mean(abs.(corr_matrix[triu(ones(Bool, n_cols, n_cols), 1)]))
                patterns["avg_correlation"] = avg_correlation
                
                # High correlation suggests more structured data
                patterns["is_structured"] = avg_correlation > 0.5
            catch e
                log_debug("Correlation analysis failed: $(e)")
                patterns["is_structured"] = false
            end
        else
            patterns["is_structured"] = false
        end
        
        # Perform PCA to detect primary directions of variation
        if n_rows > 2 && n_cols > 1
            try
                pca_model = fit(PCA, numeric_data', maxoutdim=min(3, n_cols))
                explained_var = principalvars(pca_model) ./ tvar(pca_model)
                patterns["pca_explained_var"] = explained_var
                patterns["pca_components"] = projection(pca_model)
                
                # Determine dimensionality of the data
                cumulative_var = cumsum(explained_var)
                effective_dim = findfirst(x -> x >= 0.9, cumulative_var)
                if effective_dim !== nothing
                    patterns["effective_dimensionality"] = effective_dim
                else
                    patterns["effective_dimensionality"] = n_cols
                end
                
                # Determine if data is mostly:
                # - Linear (1D): First component explains most variance
                # - Planar (2D): First two components explain most variance
                # - Volumetric (3D): Requires 3+ components
                if explained_var[1] > 0.7
                    patterns["primary_structure"] = "linear"
                elseif length(explained_var) >= 2 && cumulative_var[2] > 0.8
                    patterns["primary_structure"] = "planar"
                else
                    patterns["primary_structure"] = "volumetric"
                end
            catch e
                log_debug("PCA analysis failed: $(e)")
                patterns["primary_structure"] = "point_cloud"
            end
        else
            patterns["primary_structure"] = "point_cloud"
        end
        
        # Determine if data shows circular/periodic patterns
        try
            for i in 1:min(3, n_cols)
                if n_rows > 10
                    sorted_indices = sortperm(numeric_data[:, i])
                    start_points = numeric_data[sorted_indices[1:5], :]
                    end_points = numeric_data[sorted_indices[end-4:end], :]
                    
                    # Calculate average distance between start and end points
                    dist_sum = 0.0
                    for j in 1:5
                        dist_sum += norm(start_points[j, :] - end_points[j, :])
                    end
                    avg_dist = dist_sum / 5
                    
                    # Calculate average range of the data
                    avg_range = mean(col_maxs - col_mins)
                    
                    # If start and end points are closer than 20% of the range,
                    # this might indicate circular structure
                    if avg_dist < 0.2 * avg_range
                        patterns["circular_structure_dim_$(i)"] = true
                    end
                end
            end
        catch e
            log_debug("Circular pattern analysis failed: $(e)")
        end
        
        # Check if any circular structures were detected
        if any(haskey(patterns, "circular_structure_dim_$(i)") && 
               patterns["circular_structure_dim_$(i)"] for i in 1:min(3, n_cols))
            patterns["has_circular_structure"] = true
        else
            patterns["has_circular_structure"] = false
        end
        
        # Determine the best geometric representation based on patterns
        geometric_form = determine_geometric_form(patterns)
        
        log_debug("Geometric pattern analysis complete. Selected form: $(geometric_form)")
        return geometric_form, patterns
        
    catch e
        log_debug("Error in geometric pattern analysis: $(e)")
        return "point_cloud", Dict{String, Any}()
    end
end

# Determine the best geometric form based on data patterns
function determine_geometric_form(patterns)
    if isempty(patterns)
        return "point_cloud"
    end
    
    try
        # Check for circular/periodic structure
        if haskey(patterns, "has_circular_structure") && patterns["has_circular_structure"]
            # If data is also mostly planar, it might be good as a torus or cylinder
            if haskey(patterns, "primary_structure") && patterns["primary_structure"] == "planar"
                # If highly structured, make a torus
                if haskey(patterns, "is_structured") && patterns["is_structured"]
                    return "torus"
                else
                    return "cylinder"
                end
            else
                # Otherwise, make a sphere or spiral
                return "sphere"
            end
        end
        
        # If not circular, check primary structure
        if haskey(patterns, "primary_structure")
            if patterns["primary_structure"] == "linear"
                # For linear data, create a curve/line
                return "curve"
            elseif patterns["primary_structure"] == "planar"
                # For planar data, create a surface
                # If highly correlated, make a smooth surface
                if haskey(patterns, "avg_correlation") && patterns["avg_correlation"] > 0.7
                    return "smooth_surface"
                else
                    return "plane"
                end
            else # volumetric
                # For volumetric data with structure, create a 3D manifold
                if haskey(patterns, "is_structured") && patterns["is_structured"]
                    return "structured_manifold"
                else
                    return "point_cloud"
                end
            end
        end
    catch e
        log_debug("Error determining geometric form: $(e)")
    end
    
    # Default to point cloud
    return "point_cloud"
end

# Function to generate dataset from CSV data with safety checks
function generate_dataset_from_csv(csv_data::DataFrame, geometric_form::String, patterns::Dict{String, Any})
    log_debug("Generating dataset with geometric form: $(geometric_form)")
    
    if size(csv_data, 1) == 0 || size(csv_data, 2) == 0
        log_debug("Empty CSV data")
        return [safe_vector(Float64[0.0, 0.0, 0.0])]
    end
    
    try
        # Extract numerical columns only
        numeric_cols = names(csv_data)[eltype.(eachcol(csv_data)) .<: Number]
        
        if isempty(numeric_cols)
            log_debug("No numeric columns found in CSV data")
            return [safe_vector(Float64[0.0, 0.0, 0.0])]
        end
        
        # Limit data size
        max_rows = min(MAX_VERTICES_PER_MESH, size(csv_data, 1))
        csv_subset = csv_data[1:max_rows, :]
        
        # Create numeric data matrix
        numeric_data = Matrix(csv_subset[:, numeric_cols])
        
        # CRITICAL: Validate numeric data
        if any(isnan, numeric_data) || any(isinf, numeric_data)
            log_debug("Data contains NaN or Inf values, cleaning...")
            
            # Replace NaN/Inf with column means
            for i in 1:size(numeric_data, 2)
                col = numeric_data[:, i]
                valid_indices = .!isnan.(col) .&& .!isinf.(col)
                
                if any(valid_indices)
                    col_mean = mean(col[valid_indices])
                    numeric_data[.!valid_indices, i] .= col_mean
                else
                    numeric_data[:, i] .= 0.0  # All invalid, set to zero
                end
            end
        end
        
        # Ensure data is numeric (convert if needed)
        numeric_data = convert(Matrix{Float64}, numeric_data)
        
        # Normalize the data for visualization
        data_min = minimum(numeric_data, dims=1)
        data_max = maximum(numeric_data, dims=1)
        data_range = data_max - data_min
        
        # Avoid division by zero
        for i in 1:size(data_range, 2)
            if data_range[i] < 1e-10
                data_range[i] = 1.0
            end
        end
        
        # Normalize to range [-1, 1]
        normalized_data = 2.0 * (numeric_data .- data_min) ./ data_range .- 1.0
        
        # Create 3D representation based on the geometric form
        n_rows, n_cols = size(normalized_data)
        points = Vector{Multivector{3}}()
        
        # Prepare data for 3D visualization (reduce dimensions if needed)
        if n_cols > 3
            # Use PCA for dimensionality reduction
            if haskey(patterns, "pca_components") && !isempty(patterns["pca_components"])
                try
                    # Use pre-computed PCA from pattern analysis
                    pca_comp = patterns["pca_components"]
                    n_comp = min(3, size(pca_comp, 2))
                    data_3d = normalized_data * pca_comp[:, 1:n_comp]
                    
                    # Pad if needed
                    if n_comp < 3
                        data_3d = hcat(data_3d, zeros(n_rows, 3 - n_comp))
                    end
                catch e
                    log_debug("Error using pre-computed PCA: $(e)")
                    # Fallback to first 3 columns
                    data_3d = normalized_data[:, 1:min(3, n_cols)]
                    if n_cols < 3
                        data_3d = hcat(data_3d, zeros(n_rows, 3 - n_cols))
                    end
                end
            else
                try
                    pca_model = fit(PCA, normalized_data', maxoutdim=3)
                    data_3d = normalized_data * projection(pca_model)
                catch e
                    log_debug("PCA for visualization failed: $(e)")
                    # Simple fallback - use first 3 columns
                    data_3d = normalized_data[:, 1:min(3, n_cols)]
                    if n_cols < 3
                        data_3d = hcat(data_3d, zeros(n_rows, 3 - n_cols))
                    end
                end
            end
        else
            # If fewer than 3 columns, pad with zeros
            if n_cols < 3
                data_3d = hcat(normalized_data, zeros(n_rows, 3 - n_cols))
            else
                data_3d = normalized_data[:, 1:3]
            end
        end
        
        # Validate data_3d
        if any(isnan, data_3d) || any(isinf, data_3d)
            log_debug("3D data contains invalid values, resetting to zero")
            data_3d = zeros(n_rows, 3)
        end
        
        # Rescale to ensure good visualization
        col_min = minimum(data_3d, dims=1)
        col_max = maximum(data_3d, dims=1)
        col_range = col_max - col_min
        
        for i in 1:size(col_range, 2)
            if col_range[i] < 1e-10
                col_range[i] = 1.0
            end
        end
        
        data_3d = (data_3d .- col_min) ./ col_range .* 2.0 .- 1.0
        
        # Generate points based on geometric form with validation
        points = generate_validated_points(data_3d, geometric_form, n_rows)
        
        return points
        
    catch e
        log_debug("Error in generate_dataset_from_csv: $(e)")
        return [safe_vector(Float64[0.0, 0.0, 0.0])]
    end
end

# Generate validated points based on geometric form
function generate_validated_points(data_3d, geometric_form, n_rows)
    points = Vector{Multivector{3}}()
    
    try
        if geometric_form == "point_cloud"
            # Direct mapping of data to 3D space
            for i in 1:n_rows
                if i <= size(data_3d, 1) && size(data_3d, 2) >= 3
                    mv = safe_vector(Float64[data_3d[i, 1], data_3d[i, 2], data_3d[i, 3]])
                    push!(points, mv)
                end
            end
            
        elseif geometric_form == "curve"
            # Arrange points along a curve
            sorted_indices = sortperm(data_3d[:, 1])
            
            for i in 1:n_rows
                if i <= length(sorted_indices)
                    idx = sorted_indices[i]
                    # Use a parametric curve equation
                    t = (i - 1) / max(1, n_rows - 1)  # Parameter from 0 to 1
                    
                    # Basic curve with some variation from the data
                    x = data_3d[idx, 1]
                    y = data_3d[idx, 2] * (1 - 0.3 * sin(2π * t))
                    z = data_3d[idx, 3] * (1 - 0.3 * cos(2π * t))
                    
                    mv = safe_vector(Float64[x, y, z])
                    push!(points, mv)
                end
            end
            
        elseif geometric_form == "plane"
            # Arrange points on a planar surface
            for i in 1:n_rows
                if i <= size(data_3d, 1)
                    # Use first two components for x,y and third for slight z variation
                    x = data_3d[i, 1]
                    y = data_3d[i, 2]
                    z = data_3d[i, 3] * 0.2  # Reduced scale for z
                    
                    mv = safe_vector(Float64[x, y, z])
                    push!(points, mv)
                end
            end
            
        elseif geometric_form == "smooth_surface"
            # Create a smooth surface (e.g. paraboloid) using the data
            for i in 1:n_rows
                if i <= size(data_3d, 1)
                    # Use first two components for x,y
                    x = data_3d[i, 1]
                    y = data_3d[i, 2]
                    
                    # Create z as a function of x and y plus some data variation
                    base_z = 0.5 * (x^2 + y^2) - 0.5  # Paraboloid base
                    z = base_z + 0.2 * data_3d[i, 3]  # Add variation from data
                    
                    mv = safe_vector(Float64[x, y, z])
                    push!(points, mv)
                end
            end
            
        elseif geometric_form == "sphere"
            # Arrange points on a sphere, preserving relative positions
            for i in 1:n_rows
                if i <= size(data_3d, 1)
                    # Convert to spherical coordinates (latitude/longitude)
                    longitude = π * data_3d[i, 1]
                    latitude = π/2 * data_3d[i, 2]
                    
                    # Convert to 3D coordinates on unit sphere
                    radius = 0.8 + 0.2 * data_3d[i, 3]  # Use third component for radius variation
                    x = radius * cos(latitude) * cos(longitude)
                    y = radius * cos(latitude) * sin(longitude)
                    z = radius * sin(latitude)
                    
                    mv = safe_vector(Float64[x, y, z])
                    push!(points, mv)
                end
            end
            
        elseif geometric_form == "cylinder"
            # Arrange points on a cylinder
            for i in 1:n_rows
                if i <= size(data_3d, 1)
                    # Map first component to angle around cylinder
                    angle = 2π * (data_3d[i, 1] + 1) / 2  # Map [-1,1] to [0,2π]
                    
                    # Map second component to height
                    height = data_3d[i, 2]
                    
                    # Use third component for radius variation
                    radius = 0.8 + 0.2 * data_3d[i, 3]
                    
                    x = radius * cos(angle)
                    y = radius * sin(angle)
                    z = height
                    
                    mv = safe_vector(Float64[x, y, z])
                    push!(points, mv)
                end
            end
            
        elseif geometric_form == "torus"
            # Arrange points on a torus
            R = 0.7  # Major radius
            r = 0.3  # Minor radius
            
            for i in 1:n_rows
                if i <= size(data_3d, 1)
                    # Map first component to angle around major circle
                    u = 2π * (data_3d[i, 1] + 1) / 2  # Map [-1,1] to [0,2π]
                    
                    # Map second component to angle around minor circle
                    v = 2π * (data_3d[i, 2] + 1) / 2  # Map [-1,1] to [0,2π]
                    
                    # Use third component for radius variation
                    r_var = r * (1 + 0.2 * data_3d[i, 3])
                    
                    x = (R + r_var * cos(v)) * cos(u)
                    y = (R + r_var * cos(v)) * sin(u)
                    z = r_var * sin(v)
                    
                    mv = safe_vector(Float64[x, y, z])
                    push!(points, mv)
                end
            end
            
        elseif geometric_form == "structured_manifold"
            # Create a more complex 3D structure that preserves relationships
            for i in 1:n_rows
                if i <= size(data_3d, 1)
                    # We'll use a 3D wave pattern with data-dependent parameters
                    x = data_3d[i, 1]
                    y = data_3d[i, 2]
                    
                    # Create a complex z function that varies based on x,y position
                    freq_x = 2 + data_3d[i, 3]
                    freq_y = 2 - data_3d[i, 3]
                    z = 0.4 * sin(freq_x * π * x) * cos(freq_y * π * y)
                    
                    mv = safe_vector(Float64[x, y, z])
                    push!(points, mv)
                end
            end
        else
            # Fallback - direct mapping of data
            for i in 1:n_rows
                if i <= size(data_3d, 1)
                    mv = safe_vector(Float64[data_3d[i, 1], data_3d[i, 2], data_3d[i, 3]])
                    push!(points, mv)
                end
            end
        end
        
        # Additional safety: limit total points
        if length(points) > MAX_VERTICES_PER_MESH
            log_debug("Limiting points from $(length(points)) to $(MAX_VERTICES_PER_MESH)")
            points = points[1:MAX_VERTICES_PER_MESH]
        end
        
    catch e
        log_debug("Error in point generation: $(e)")
        # Return a single safe point as fallback
        return [safe_vector(Float64[0.0, 0.0, 0.0])]
    end
    
    # Ensure we have at least one point
    if isempty(points)
        points = [safe_vector(Float64[0.0, 0.0, 0.0])]
    end
    
    return points
end

# Function to handle upload and processing of CSV file with safety checks
function handle_csv_upload(file_path::String)
    log_debug("Handling CSV upload from: $(file_path)")
    
    # Add file existence check
    if !isfile(file_path)
        log_debug("File does not exist: $(file_path)")
        return [safe_vector(Float64[0.0, 0.0, 0.0])]  # Return safe fallback
    end
    
    try
        # Process the CSV file with error handling
        csv_data = process_csv_file(file_path)
        
        if isempty(csv_data)
            log_debug("Failed to process CSV file")
            return [safe_vector(Float64[0.0, 0.0, 0.0])]  # Return safe fallback
        end
        
        # Analyze geometric patterns in the data
        geometric_form, patterns = analyze_geometric_patterns(csv_data)
        log_debug("Detected geometric form: $(geometric_form)")
        
        # Generate dataset based on the detected geometric form
        points = generate_dataset_from_csv(csv_data, geometric_form, patterns)
        
        if isempty(points)
            log_debug("No points generated, using fallback")
            return [safe_vector(Float64[0.0, 0.0, 0.0])]
        end
        
        log_debug("Generated $(length(points)) points for visualization")
        return points
        
    catch e
        log_debug("Error in CSV processing: $(e)")
        return [safe_vector(Float64[0.0, 0.0, 0.0])]  # Return safe fallback
    end
end

# Simple linear interpolation function for geodesic approximation
function linear_interpolate(a::Multivector{N}, b::Multivector{N}, t::Float64) where N
    try
        components = (1-t) * a.components + t * b.components
        return Multivector(N, components)
    catch e
        log_debug("Error in linear interpolation: $(e)")
        return safe_vector(Float64[0.0, 0.0, 0.0])
    end
end

# Apply visualization transformations to points with safety checks
function apply_visualization(points, vis_type::String, vis_mode::String, params::Dict{String, Any})
    log_debug("Applying visualization type: $(vis_type)")

    if isempty(points)
        return [safe_vector(Float64[0.0, 0.0, 0.0])]
    end

    try
        if vis_type == "embedding"
            # Just use the points directly
            return points

        elseif vis_type == "manifold_properties"
            # Create a statistical manifold and visualize some property
            if length(points) > 0
                try
                    # Fallback to simple colorization based on z-coordinate
                    result_points = Vector{Multivector{3}}()

                    for point in points
                        new_point = deepcopy(point)
                        # Use z-coordinate as property
                        if length(point.components) > 3
                            new_point.components[1] = point.components[4]
                        else
                            new_point.components[1] = 0.0
                        end
                        push!(result_points, new_point)
                    end

                    return result_points
                catch e
                    log_debug("Error in manifold_properties visualization: $(e)")
                    return points
                end
            else
                return points
            end

        elseif vis_type == "neural_network"
            # Apply a simple geometric neural network transformation
            try
                # Fallback to original points with color coding
                result_points = Vector{Multivector{3}}()

                for (i, point) in enumerate(points)
                    new_point = deepcopy(point)
                    # Use index as scalar value for coloring
                    new_point.components[1] = i / length(points)
                    push!(result_points, new_point)
                end

                return result_points
            catch e
                log_debug("Error in neural_network visualization: $(e)")
                return points
            end

        elseif vis_type == "geodesic"
            # Visualize geodesic paths using simpler approach
            log_debug("Creating geodesic visualization")

            # Select two random points
            if length(points) >= 2
                try
                    idx1 = rand(1:length(points))
                    idx2 = rand(1:length(points))
                    while idx2 == idx1 && length(points) > 1
                        idx2 = rand(1:length(points))
                    end

                    start_point = points[idx1]
                    end_point = points[idx2]

                    log_debug("Selected points $(idx1) and $(idx2) for geodesic")

                    # Generate points along the geodesic
                    n_steps = min(20, MAX_VERTICES_PER_MESH ÷ 4)  # Limit steps
                    geodesic_points = Vector{Multivector{3}}()

                    # Keep original points (limit to avoid overflow)
                    max_original = min(length(points), MAX_VERTICES_PER_MESH - n_steps - 1)
                    for i in 1:max_original
                        point = points[i]
                        # Mark normal points with 0
                        new_point = deepcopy(point)
                        new_point.components[1] = 0.0
                        push!(geodesic_points, new_point)
                    end

                    # Add geodesic points (linear interpolation for simplicity)
                    for i in 0:n_steps
                        t = i / max(1, n_steps)

                        # Simple linear interpolation instead of true geodesic
                        geodesic_point = linear_interpolate(start_point, end_point, t)

                        # Mark geodesic points with 1
                        geodesic_point.components[1] = 1.0
                        push!(geodesic_points, geodesic_point)
                    end

                    log_debug("Created geodesic with $(n_steps+1) points")
                    return geodesic_points
                catch e
                    log_debug("Error creating geodesic: $(e)")
                    return points
                end
            else
                return points
            end

        elseif vis_type == "time_series"
            # Visualize time series data on manifold
            try
                result_points = Vector{Multivector{3}}()

                # Create a simple time-varying pattern
                n_frames = min(20, MAX_VERTICES_PER_MESH ÷ length(points))
                n_frames = max(1, n_frames)  # Ensure at least 1 frame
                
                for i in 1:n_frames
                    t = (i - 1) / max(1, n_frames - 1)

                    # Create frame points
                    for point in points
                        if length(result_points) >= MAX_VERTICES_PER_MESH
                            break
                        end
                        
                        new_point = deepcopy(point)

                        # Apply time-varying transformation
                        if length(new_point.components) >= 4
                            x = new_point.components[2]
                            y = new_point.components[3]
                            z = new_point.components[4]

                            # Rotate around z-axis
                            angle = 2π * t
                            x_new = x * cos(angle) - y * sin(angle)
                            y_new = x * sin(angle) + y * cos(angle)

                            # Scale based on time
                            scale = 0.5 + 0.5 * t

                            new_point.components[2] = x_new * scale
                            new_point.components[3] = y_new * scale
                            new_point.components[4] = z

                            # Store time step in scalar component
                            new_point.components[1] = t
                        end

                        push!(result_points, new_point)
                    end
                    
                    if length(result_points) >= MAX_VERTICES_PER_MESH
                        break
                    end
                end

                return result_points
            catch e
                log_debug("Error in time_series visualization: $(e)")
                return points
            end
        else
            # Default to original points
            return points
        end
    catch e
        log_debug("Error in apply_visualization: $(e)")
        return points
    end
end

# Function to create mesh based on points and visualization mode with safety
function create_complete_mesh_from_points(points, vis_mode::String, params::Dict{String, Any})
    """Create complete triangulated meshes from points - backend does ALL the work"""
    
    if isempty(points)
        return Point3f0[], NTuple{3, Int}[], [safe_vector(Float64[0.0, 0.0, 0.0])]
    end

    try
        log_debug("Creating complete mesh for $(length(points)) points in mode: $(vis_mode)")
        
        # Convert points to 3D vertices
        vertices = Point3f0[]
        for point in points
            push!(vertices, multivector_to_point(point))
        end
        
        # Create triangulated mesh based on visualization mode
        indices = NTuple{3, Int}[]
        
        if vis_mode == "points"
            # ENHANCED: Create spheres around each point (backend does the work)
            sphere_vertices, sphere_indices = create_sphere_mesh_for_points(vertices)
            return sphere_vertices, sphere_indices, points
            
        elseif vis_mode == "surface" || vis_mode == "wireframe"
            # ENHANCED: Create proper surface triangulation
            surface_indices = create_surface_triangulation(vertices)
            return vertices, surface_indices, points
            
        elseif vis_mode == "heatmap"
            # ENHANCED: Create colored surface with triangulation
            colored_vertices, colored_indices = create_heatmap_mesh(vertices, points)
            return colored_vertices, colored_indices, points
            
        else
            # Default: create simple triangulation
            basic_indices = create_basic_triangulation(vertices)
            return vertices, basic_indices, points
        end
        
    catch e
        log_debug("Error in complete mesh creation: $(e)")
        return create_fallback_mesh()
    end
end

function create_sphere_mesh_for_points(center_points::Vector{Point3f})
    """Backend creates complete sphere geometry with enhanced visual styles"""

    all_vertices = Point3f[]
    all_indices = NTuple{3, Int}[]

    sphere_radius = 0.03f0  # Slightly larger spheres
    resolution = 12  # Higher resolution for smoother spheres (was 8)

    log_debug("Creating enhanced sphere mesh for $(length(center_points)) points")

    for (point_idx, center) in enumerate(center_points)
        base_vertex_index = length(all_vertices)

        # Generate smooth sphere vertices with improved geometry
        for lat in 0:resolution
            theta = lat * π / resolution  # 0 to π
            sin_theta = sin(theta)
            cos_theta = cos(theta)

            for lon in 0:resolution
                phi = lon * 2π / resolution  # 0 to 2π
                sin_phi = sin(phi)
                cos_phi = cos(phi)

                # Sphere surface point with slight perturbation for organic look
		x = center[1] + sphere_radius * sin_theta * cos_phi
		y = center[2] + sphere_radius * sin_theta * sin_phi
		z = center[3] + sphere_radius * cos_theta

                push!(all_vertices, Point3f(x, y, z))
            end
        end

        # Generate triangles for this sphere with proper winding
        for lat in 0:(resolution-1)
            for lon in 0:(resolution-1)
                # Calculate vertex indices
                v1 = base_vertex_index + lat * (resolution + 1) + lon + 1
                v2 = base_vertex_index + (lat + 1) * (resolution + 1) + lon + 1
                v3 = base_vertex_index + lat * (resolution + 1) + (lon + 1) + 1
                v4 = base_vertex_index + (lat + 1) * (resolution + 1) + (lon + 1) + 1

                # Two triangles per quad with consistent winding for proper normals
                push!(all_indices, (v1, v2, v3))
                push!(all_indices, (v2, v4, v3))
            end
        end
    end

    log_debug("Created enhanced sphere mesh: $(length(all_vertices)) vertices, $(length(all_indices)) triangles")
    return all_vertices, all_indices
end

function create_cubic_sphere_mesh_for_points(center_points::Vector{Point3f})
    """Creates cube-like spheres with a crystalline appearance"""
    
    all_vertices = Point3f[]
    all_indices = NTuple{3, Int}[]
    
    sphere_radius = 0.035f0
    
    log_debug("Creating cubic sphere mesh for $(length(center_points)) points")
    
    for (point_idx, center) in enumerate(center_points)
        base_vertex_index = length(all_vertices)
        
        # Create a cube-sphere hybrid (cubesphere)
        resolution = 12
        
        for lat in 0:resolution
            theta = lat * π / resolution
            sin_theta = sin(theta)
            cos_theta = cos(theta)
            
            for lon in 0:resolution
                phi = lon * 2π / resolution
                sin_phi = sin(phi)
                cos_phi = cos(phi)
                
                # Start with sphere coordinates
                x_sphere = sin_theta * cos_phi
                y_sphere = sin_theta * sin_phi
                z_sphere = cos_theta
                
                # Apply cubic transformation for more angular look
                # This creates a cube-sphere hybrid
                abs_x = abs(x_sphere)
                abs_y = abs(y_sphere)
                abs_z = abs(z_sphere)
                max_coord = max(abs_x, abs_y, abs_z)
                
                if max_coord > 0
                    cube_factor = 0.3f0  # Blend between sphere (0) and cube (1)
                    x_cube = x_sphere * (1 + cube_factor * (max_coord / abs_x - 1))
                    y_cube = y_sphere * (1 + cube_factor * (max_coord / abs_y - 1))
                    z_cube = z_sphere * (1 + cube_factor * (max_coord / abs_z - 1))
                else
                    x_cube = x_sphere
                    y_cube = y_sphere
                    z_cube = z_sphere
                end
                
                # Add crystalline faceting
                facet_intensity = 0.1f0
                x_faceted = x_cube * (1 + facet_intensity * sin(8 * phi) * cos(4 * theta))
                y_faceted = y_cube * (1 + facet_intensity * cos(6 * phi) * sin(4 * theta))
                z_faceted = z_cube * (1 + facet_intensity * sin(4 * phi) * cos(6 * theta))
                
                # Final position
                x = center[1] + sphere_radius * x_faceted
                y = center[2] + sphere_radius * y_faceted
                z = center[3] + sphere_radius * z_faceted
                
                push!(all_vertices, Point3f(x, y, z))
            end
        end
        
        # Generate triangles
        for lat in 0:(resolution-1)
            for lon in 0:(resolution-1)
                v1 = base_vertex_index + lat * (resolution + 1) + lon + 1
                v2 = base_vertex_index + (lat + 1) * (resolution + 1) + lon + 1
                v3 = base_vertex_index + lat * (resolution + 1) + (lon + 1) + 1
                v4 = base_vertex_index + (lat + 1) * (resolution + 1) + (lon + 1) + 1
                
                push!(all_indices, (v1, v2, v3))
                push!(all_indices, (v2, v4, v3))
            end
        end
    end
    
    log_debug("Created cubic sphere mesh: $(length(all_vertices)) vertices, $(length(all_indices)) triangles")
    return all_vertices, all_indices
end

function assign_holographic_color(point::Multivector{N}, colormap::String, point_index::Int, total_points::Int) where N
    # Use scalar component as base value
    base_value = length(point.components) > 0 ? point.components[1] : 0.0
    base_value = clamp(base_value, 0.0, 1.0)
    
    # Add holographic shimmer effect
    shimmer = 0.2 * sin(point_index * 0.1) * cos(point_index * 0.07)
    value = clamp(base_value + shimmer, 0.0, 1.0)
    
    # Enhanced alpha for translucent holographic effect
    base_alpha = 0.75f0  # Semi-transparent for holographic look
    alpha_variation = 0.15f0 * sin(point_index * 0.05)
    alpha = clamp(base_alpha + alpha_variation, 0.6f0, 0.9f0)
    
    r, g, b = 1.0, 1.0, 1.0  # Default
    
    try
        if colormap == "holographic"
            # Custom holographic color scheme with iridescent effects
            hue_base = value * 0.8
            hue_shift = 0.1 * sin(point_index * 0.03)  # Subtle hue variation
            hue = (hue_base + hue_shift) % 1.0
            
            saturation = 0.8 + 0.2 * cos(point_index * 0.02)  # Varying saturation
            brightness = 0.9 + 0.1 * sin(point_index * 0.04)  # Varying brightness
            
            # HSV to RGB with enhanced saturation
            c = brightness * saturation
            x = c * (1 - abs((hue * 6) % 2 - 1))
            m = brightness - c
            
            if hue < 1/6
                r, g, b = c, x, 0
            elseif hue < 2/6
                r, g, b = x, c, 0
            elseif hue < 3/6
                r, g, b = 0, c, x
            elseif hue < 4/6
                r, g, b = 0, x, c
            elseif hue < 5/6
                r, g, b = x, 0, c
            else
                r, g, b = c, 0, x
            end
            
            r, g, b = r+m, g+m, b+m
            
        elseif colormap == "neon"
            # Neon-style colors with high saturation
            if value <= 0.25
                r, g, b = 0.0, 1.0, 1.0  # Electric cyan
            elseif value <= 0.5
                r, g, b = 0.0, 1.0, 1.0  # Neon cyan
            elseif value <= 0.75
                r, g, b = 0.0, 1.0, 0.0  # Neon green
            else
                r, g, b = 1.0, 0.5, 0.0  # Neon orange
            end
            
            # Add electric glow effect
            glow_factor = 1.2 + 0.3 * sin(point_index * 0.1)
            r = min(r * glow_factor, 1.0)
            g = min(g * glow_factor, 1.0)
            b = min(b * glow_factor, 1.0)
            
        else
            # Enhanced viridis with holographic shimmer
            if value <= 0.0
                r, g, b = 0.267, 0.005, 0.329
            elseif value <= 0.25
                r, g, b = 0.253, 0.265, 0.529
            elseif value <= 0.5
                r, g, b = 0.163, 0.471, 0.558
            elseif value <= 0.75
                r, g, b = 0.134, 0.658, 0.517
            else
                r, g, b = 0.993, 0.906, 0.144
            end
            
            # Add subtle shimmer to standard colors
            # Add electric glow effect for sci-fi look
            glow_intensity = 1.3
            r = min(r * glow_intensity, 1.0)
            g = min(g * glow_intensity, 1.0)
            b = min(b * glow_intensity, 1.0)
            shimmer_intensity = 0.1
            r = min(r * (1 + shimmer_intensity * shimmer), 1.0)
            g = min(g * (1 + shimmer_intensity * shimmer), 1.0)
            b = min(b * (1 + shimmer_intensity * shimmer), 1.0)
        end
        
    catch e
        log_debug("Error in holographic color assignment: $(e)")
        r, g, b = 0.5, 0.5, 0.5
    end
    
    # Validate and clamp
    r = clamp(r, 0.0, 1.0)
    g = clamp(g, 0.0, 1.0)
    b = clamp(b, 0.0, 1.0)
    
    return (r, g, b, alpha)
end

function create_surface_triangulation(vertices::Vector{Point3f0})
    """Create triangulated surface from points"""
    
    indices = NTuple{3, Int}[]
    
    if length(vertices) < 3
        return indices
    end
    
    try
        # Simple triangulation approach: Delaunay-like
        log_debug("Creating surface triangulation for $(length(vertices)) vertices")
        
        # For small point sets, create triangles between nearby points
        max_triangles = min(1000, length(vertices) * 2)
        
        for i in 1:min(length(vertices)-2, max_triangles÷2)
            # Find nearby points to form triangles
            base_point = vertices[i]
            
            # Find closest points
            distances = []
            for j in (i+1):length(vertices)
                if j != i && j <= length(vertices)
                    dist = norm(vertices[j] - base_point)
                    push!(distances, (j, dist))
                end
            end
            
            # Sort by distance and take closest
            sort!(distances, by=x->x[2])
            
            # Create triangles with nearby points
            for k in 1:min(3, length(distances)-1)
                if length(indices) >= max_triangles
                    break
                end
                
                j1 = distances[k][1]
                j2 = distances[k+1][1]
                
                if j1 <= length(vertices) && j2 <= length(vertices)
                    push!(indices, (i, j1, j2))
                end
            end
        end
        
    catch e
        log_debug("Error in surface triangulation: $(e)")
        # Fallback: basic triangle fan
        if length(vertices) >= 3
            for i in 2:(length(vertices)-1)
                push!(indices, (1, i, i+1))
            end
        end
    end
    
    log_debug("Created $(length(indices)) triangles for surface")
    return indices
end

function create_basic_triangulation(vertices::Vector{Point3f0})
    """Simple triangulation for any point set"""
    
    indices = NTuple{3, Int}[]
    
    # Simple approach: triangle fan from first vertex
    if length(vertices) >= 3
        for i in 2:(length(vertices)-1)
            push!(indices, (1, i, i+1))
        end
    end
    
    return indices
end

function create_heatmap_mesh(vertices::Vector{Point3f0}, points::Vector{Multivector{3}})
    """Create mesh with heatmap coloring based on scalar values"""
    
    # Extract scalar values for coloring
    values = Float64[]
    for point in points
        scalar_val = length(point.components) > 0 ? point.components[1] : 0.0
        push!(values, scalar_val)
    end
    
    # Normalize values
    if !isempty(values)
        min_val, max_val = extrema(values)
        if min_val != max_val
            values = (values .- min_val) ./ (max_val - min_val)
        end
    end
    
    # Create triangulation
    indices = create_surface_triangulation(vertices)
    
    return vertices, indices
end

function create_fallback_mesh()
    """Minimal working mesh"""
    vertices = [Point3f0(0.0f0, 0.0f0, 0.0f0), Point3f0(0.1f0, 0.0f0, 0.0f0), Point3f0(0.0f0, 0.1f0, 0.0f0)]
    indices = [(1, 2, 3)]
    points = [safe_vector(Float64[0.0, 0.0, 0.0])]

    return vertices, indices, points
end

function prepare_enhanced_visualizations(points, vis_mode, params::Dict{String, Any})
    """Enhanced visualization preparation with complete mesh generation"""
    
    log_debug("Preparing enhanced visualizations for mode: $(vis_mode)")

    if isempty(points)
        return [(Point3f0[Point3f0(0.0, 0.0, 0.0)], NTuple{3, Int}[], [(1.0, 1.0, 1.0, 1.0)], "Empty")]
    end

    try
        # Create complete mesh from points (backend does ALL the work)
        vertices, indices, colored_points = create_complete_mesh_from_points(points, vis_mode, params)
        
        if isempty(vertices)
            log_debug("No vertices created, using fallback")
            vertices, indices, colored_points = create_fallback_mesh()
        end
        
        # Get colormap
        colormap = string(get(params, "color_map", "holographic"))
        
        # Create colors for vertices
        colors = []
        for point in colored_points
            color = assign_color(point, colormap)
            push!(colors, color)
        end
        
        # Ensure we have enough colors for all vertices
        while length(colors) < length(vertices)
            push!(colors, (0.7, 0.7, 0.7, 1.0))  # Default gray
        end
        
        log_debug("Enhanced visualization complete: $(length(vertices)) vertices, $(length(indices)) triangles")
        
        return [(vertices, indices, colors, "Enhanced Mesh")]
        
    catch e
        log_debug("Error in enhanced visualization: $(e)")
        fallback_vertices, fallback_indices, fallback_points = create_fallback_mesh()
        return [(fallback_vertices, fallback_indices, [(1.0, 0.0, 0.0, 1.0)], "Error Mesh")]
    end
end


# Create color based on point properties with validation
function assign_color(point::Multivector{N}, colormap::String) where N
    # Use scalar component as value for color mapping
    value = length(point.components) > 0 ? point.components[1] : 0.0
    
    # Validate and clamp value
    if !isfinite(value)
        value = 0.0
    else
        value = clamp(value, 0.0, 1.0)
    end

    # Default color
    r, g, b, a = 1.0, 1.0, 1.0, 1.0

    try
        if colormap == "viridis"
            # Simple approximation of viridis colormap
            if value <= 0.0
                r, g, b = 0.0, 1.0, 1.0  # Electric cyan
            elseif value <= 0.25
                r, g, b = 0.0, 0.8, 1.0  # Bright cyan
            elseif value <= 0.5
                r, g, b = 0.0, 0.9, 1.0  # Pure electric blue
            elseif value <= 0.75
                r, g, b = 0.0, 1.0, 0.8  # Cyan-green
            else
                r, g, b = 0.5, 1.0, 1.0  # Light cyan
            end
        elseif colormap == "plasma"
            # Simple approximation of plasma colormap
            if value <= 0.0
                r, g, b = 0.050, 0.030, 0.528  # Dark purple
            elseif value <= 0.25
                r, g, b = 0.437, 0.052, 0.860  # Purple
            elseif value <= 0.5
                r, g, b = 0.829, 0.098, 0.569  # Pink
            elseif value <= 0.75
                r, g, b = 0.979, 0.367, 0.230  # Orange
            else
                r, g, b = 0.940, 0.975, 0.131  # Yellow
            end
        elseif colormap == "jet"
            # Simple approximation of jet colormap
            if value <= 0.0
                r, g, b = 0.0, 0.0, 0.5  # Dark blue
            elseif value <= 0.25
                r, g, b = 0.0, 0.5, 1.0  # Blue
            elseif value <= 0.5
                r, g, b = 0.0, 1.0, 0.0  # Green
            elseif value <= 0.75
                r, g, b = 1.0, 0.5, 0.0  # Orange
            else
                r, g, b = 0.5, 0.0, 0.0  # Dark red
            end
        elseif colormap == "rainbow"
            # Simple rainbow colormap
            h = value * 0.8  # scale to avoid full loop
            s = 0.8
            v = 0.9

            # Simple HSV to RGB conversion
            c = v * s
            x = c * (1 - abs((h * 6) % 2 - 1))
            m = v - c

            if h < 1/6
                r, g, b = c, x, 0
            elseif h < 2/6
                r, g, b = x, c, 0
            elseif h < 3/6
                r, g, b = 0, c, x
            elseif h < 4/6
                r, g, b = 0, x, c
            elseif h < 5/6
                r, g, b = x, 0, c
            else
                r, g, b = c, 0, x
            end

            r, g, b = r+m, g+m, b+m
        else
            # Default gray colormap
            r = g = b = value
        end
    catch e
        log_debug("Error in color assignment: $(e)")
        r, g, b = 0.5, 0.5, 0.5  # Gray fallback
    end

    # Validate color components
    r = clamp(r, 0.0, 1.0)
    g = clamp(g, 0.0, 1.0) 
    b = clamp(b, 0.0, 1.0)
    a = 0.6f0  # More transparent holographic effect

    return (r, g, b, a)
end

# Function to prepare multiple meshes for visualization with safety
function prepare_visualizations(points, vis_mode, params::Dict{String, Any})
    log_debug("Preparing visualizations for mode: $(vis_mode)")

    if isempty(points)
        return [(Point3f0[Point3f0(0.0, 0.0, 0.0)], NTuple{3, Int}[], [(1.0, 1.0, 1.0, 1.0)], "Empty")]
    end

    try
        if vis_mode == "points" || vis_mode == "heatmap"
            # For point visualization, we might need to split by category
            vertices, indices, colored_points = create_complete_mesh_from_points(points, vis_mode, params)

            # Get colormap
            colormap = string(get(params, "color_map", "holographic"))

            # Check if points have scalar values that represent categories (like cluster IDs)
            if !isempty(colored_points) && length(colored_points) > 1
                try
                    scalar_values = [length(p.components) > 0 ? p.components[1] : 0.0 for p in colored_points]
                    categories = unique(scalar_values)

                    log_debug("Found $(length(categories)) categories in the data")

                    if length(categories) <= 10 && length(categories) > 1  # Only split if reasonable number of categories
                        meshes = []
                        category_count = 0

                        for category in categories
                            if category_count >= MAX_MESHES
                                break
                            end
                            
                            # Get points in this category
                            category_indices = findall(x -> isapprox(x, category, atol=1e-6), scalar_values)

                            if isempty(category_indices) || length(category_indices) > MAX_VERTICES_PER_MESH
                                continue
                            end

                            # Extract vertices for this category
                            category_vertices = vertices[category_indices]

                            # Generate a consistent color for this category
                            hue = (category * 0.618033988749895) % 1.0  # Golden ratio conjugate
                            saturation = 0.7
                            value = 0.9

                            # Simple HSV to RGB conversion
                            c = value * saturation
                            x = c * (1 - abs((hue * 6) % 2 - 1))
                            m = value - c

                            if hue < 1/6
                                r, g, b = c, x, 0
                            elseif hue < 2/6
                                r, g, b = x, c, 0
                            elseif hue < 3/6
                                r, g, b = 0, c, x
                            elseif hue < 4/6
                                r, g, b = 0, x, c
                            elseif hue < 5/6
                                r, g, b = x, 0, c
                            else
                                r, g, b = c, 0, x
                            end

                            r, g, b = r+m, g+m, b+m
                            color = (clamp(r, 0.0, 1.0), clamp(g, 0.0, 1.0), clamp(b, 0.0, 1.0), 1.0)

                            # Create colors for all vertices in this category
                            category_colors = [color for _ in category_vertices]

                            # Add this mesh to the result
                            category_label = "Category $(round(category, digits=2))"
                            push!(meshes, (category_vertices, NTuple{3, Int}[], category_colors, category_label))

                            log_debug("Added mesh for category $(category) with $(length(category_vertices)) vertices")
                            category_count += 1
                        end

                        if !isempty(meshes)
                            return meshes
                        end
                    end
                catch e
                    log_debug("Error in category splitting: $(e)")
                end
            end

            # If not splitting by category, return single mesh
            try
                colors = [assign_color(point, colormap) for point in colored_points]
                return [(vertices, indices, colors, "")]
            catch e
                log_debug("Error assigning colors: $(e)")
                colors = [(0.7, 0.7, 0.7, 1.0) for _ in vertices]
                return [(vertices, indices, colors, "")]
            end

        elseif vis_mode == "vector_field"
            # For vector fields, create paired visualization
            vertices, indices, colored_points = create_complete_mesh_from_points(points, vis_mode, params)

            # Check if we have vector field data
            if length(colored_points) >= 2
                try
                    # Check if points are marked with different scalar values (0 and 1)
                    scalar_values = [length(p.components) > 0 ? p.components[1] : 0.0 for p in colored_points]
                    if length(unique(scalar_values)) >= 2
                        # Separate start and end points based on scalar value
                        start_indices = findall(x -> isapprox(x, 0.0, atol=1e-6), scalar_values)
                        end_indices = findall(x -> isapprox(x, 1.0, atol=1e-6), scalar_values)

                        if !isempty(start_indices) && !isempty(end_indices) &&
                           all(1 .<= start_indices .<= length(vertices)) &&
                           all(1 .<= end_indices .<= length(vertices))
                            # Process start points
                            start_vertices = vertices[start_indices]
                            start_colors = [(0.2, 0.2, 0.8, 1.0) for _ in start_vertices]  # Blue for starts

                            # Process end points
                            end_vertices = vertices[end_indices]
                            end_colors = [(0.8, 0.2, 0.2, 1.0) for _ in end_vertices]  # Red for ends

                            # No indices needed for points
                            empty_indices = NTuple{3, Int}[]

                            return [
                                (start_vertices, empty_indices, start_colors, "Vector Origins"),
                                (end_vertices, empty_indices, end_colors, "Vector Endpoints")
                            ]
                        end
                    end

                    # Fallback: split vectors into pairs based on array indexing
                    if length(vertices) % 2 == 0  # Even number of vertices
                        half = length(vertices) ÷ 2
                        origin_vertices = vertices[1:half]
                        endpoint_vertices = vertices[half+1:end]

                        # Create colors
                        origin_colors = [(0.2, 0.2, 0.8, 1.0) for _ in origin_vertices]  # Blue for origins
                        endpoint_colors = [(0.8, 0.2, 0.2, 1.0) for _ in endpoint_vertices]  # Red for endpoints

                        empty_indices = NTuple{3, Int}[]

                        return [
                            (origin_vertices, empty_indices, origin_colors, "Vector Origins"),
                            (endpoint_vertices, empty_indices, endpoint_colors, "Vector Endpoints")
                        ]
                    end
                catch e
                    log_debug("Error in vector field visualization: $(e)")
                end
            end

            # Not enough points for vector field or no clear structure
            return [(vertices, indices, [(0.7, 0.7, 0.7, 1.0) for _ in vertices], "")]

        elseif vis_mode == "geodesic"
            # Special handling for geodesic visualization - create two meshes
            vertices, indices, colored_points = create_complete_mesh_from_points(points, "points", params)

            # Check for geodesic points (marked with scalar component 1.0)
            if !isempty(colored_points)
                try
                    scalar_values = [length(p.components) > 0 ? p.components[1] : 0.0 for p in colored_points]
                    if length(unique(scalar_values)) >= 2
                        # Separate base points and geodesic points by scalar value
                        base_indices = findall(x -> isapprox(x, 0.0, atol=1e-6), scalar_values)
                        geo_indices = findall(x -> isapprox(x, 1.0, atol=1e-6), scalar_values)

                        if !isempty(base_indices) && !isempty(geo_indices)
                            # Create base points mesh
                            base_vertices = vertices[base_indices]
                            base_colors = [(0.5, 0.5, 0.5, 0.5) for _ in base_vertices]  # Gray, semi-transparent

                            # Create geodesic mesh
                            geo_vertices = vertices[geo_indices]
                            geo_colors = [(1.0, 0.2, 0.2, 1.0) for _ in geo_vertices]  # Red

                            log_debug("Created separate geodesic mesh with $(length(geo_vertices)) points")

                            return [
                                (base_vertices, NTuple{3, Int}[], base_colors, "Base Points"),
                                (geo_vertices, NTuple{3, Int}[], geo_colors, "Geodesic Path")
                            ]
                        end
                    end
                catch e
                    log_debug("Error in geodesic visualization: $(e)")
                end
            end

            # Fallback
            colors = [(0.7, 0.7, 0.7, 1.0) for _ in vertices]
            return [(vertices, indices, colors, "")]

        elseif vis_mode == "surface" || vis_mode == "wireframe"
            # Process surface mesh
            vertices, indices, colored_points = create_complete_mesh_from_points(points, vis_mode, params)

            # Get colormap
            colormap = string(get(params, "color_map", "holographic"))

            # Create color for each vertex
            try
                colors = [assign_color(point, colormap) for point in colored_points]
                return [(vertices, indices, colors, "")]
            catch e
                log_debug("Error in surface color assignment: $(e)")
                colors = [(0.7, 0.7, 0.7, 1.0) for _ in vertices]
                return [(vertices, indices, colors, "")]
            end

        else

            # Default visualization (points)
            vertices, indices, colored_points = create_complete_mesh_from_points(points, "points", params)

            # Get colormap
            colormap = string(get(params, "color_map", "holographic"))

            # Create color for each point
            try
                colors = [assign_color(point, colormap) for point in colored_points]
                return [(vertices, indices, colors, "")]
            catch e
                log_debug("Error in default color assignment: $(e)")
                colors = [(0.7, 0.7, 0.7, 1.0) for _ in vertices]
                return [(vertices, indices, colors, "")]
            end
        end
    catch e
        log_debug("Error in prepare_visualizations: $(e)")
        # Return safe fallback
        return [(Point3f0[Point3f0(0.0, 0.0, 0.0)], NTuple{3, Int}[], [(1.0, 1.0, 1.0, 1.0)], "Error")]
    end
end

# CRITICAL: Fixed meshes_to_binary function with comprehensive bounds checking
function meshes_to_binary(meshes)
    log_debug("=== CONVERTING MESHES TO BINARY ===")
    log_debug("Input: $(length(meshes)) meshes")
    
    # CRITICAL: Limit number of meshes
    if length(meshes) > MAX_MESHES
        log_debug("Warning: Limiting $(length(meshes)) meshes to $(MAX_MESHES)")
        meshes = meshes[1:MAX_MESHES]
    end
    
    buffer = IOBuffer()
    
    try
        # Write number of meshes with validation
        mesh_count = UInt32(length(meshes))
        if mesh_count == 0
            log_debug("No meshes to convert")
            write(buffer, UInt32(0))
            return take!(buffer)
        end
        
        write(buffer, mesh_count)
        log_debug("Written mesh count: $(mesh_count)")
        log_debug("Buffer position after mesh count: $(position(buffer))")

        for (i, (vertices, indices, colors, label)) in enumerate(meshes)
            log_debug("--- Processing mesh $(i) for binary output ---")
            log_debug("  Vertices: $(length(vertices))")
            log_debug("  Indices: $(length(indices))")
            log_debug("  Colors: $(length(colors))")
            log_debug("  Label: '$(label)'")
            
            # CRITICAL: Validate vertex count
            vertex_count = length(vertices)
            if vertex_count == 0
                log_debug("Skipping empty mesh $(i)")
                continue
            end
            
            if vertex_count > MAX_VERTICES_PER_MESH
                log_debug("Error: Mesh $(i) has too many vertices: $(vertex_count)")
                return create_error_mesh()
            end
            
            # CRITICAL: Validate indices
            index_count = length(indices) * 3  # Each triangle has 3 indices
            if index_count > MAX_INDICES_PER_MESH
                log_debug("Error: Mesh $(i) has too many indices: $(index_count)")
                return create_error_mesh()
            end
            
            # Validate that all vertex indices are within bounds
            for face in indices
                if any(idx -> idx < 1 || idx > vertex_count, face)
                    log_debug("Error: Mesh $(i) has invalid face indices")
                    return create_error_mesh()
                end
            end
            
            # Write validated counts
            log_debug("Writing vertex_count=$(vertex_count) as UInt32")
            write(buffer, UInt32(vertex_count))
            log_debug("Writing index_count=$(index_count) as UInt32")
            write(buffer, UInt32(index_count))
            log_debug("Buffer position after counts: $(position(buffer))")
            
            # Write color (use first color or default)
            color = isempty(colors) ? (1.0, 1.0, 1.0, 1.0) : colors[1]
            
            # CRITICAL: Validate color values
            r = clamp(Float32(color[1]), 0.0f0, 1.0f0)
            g = clamp(Float32(color[2]), 0.0f0, 1.0f0)
            b = clamp(Float32(color[3]), 0.0f0, 1.0f0)
            a = clamp(Float32(color[4]), 0.0f0, 1.0f0)
            
            # Check for NaN/Inf in color values
            if !isfinite(r) || !isfinite(g) || !isfinite(b) || !isfinite(a)
                log_debug("Invalid color values in mesh $(i), using default")
                r, g, b, a = 1.0f0, 1.0f0, 1.0f0, 1.0f0
            end
            
            log_debug("Writing color: r=$(r), g=$(g), b=$(b), a=$(a)")
            write(buffer, r)
            write(buffer, g) 
            write(buffer, b)
            write(buffer, a)
            log_debug("Buffer position after color: $(position(buffer))")
            
            # Write label with length validation
            label_str = string(label)
            label_bytes = Vector{UInt8}(label_str)
            
            # CRITICAL: Limit label length
            if length(label_bytes) > 1000
                label_bytes = label_bytes[1:1000]
                log_debug("Truncated label for mesh $(i)")
            end
            
            log_debug("Writing label length: $(length(label_bytes))")
            write(buffer, UInt32(length(label_bytes)))
            log_debug("Writing label: '$(label_str)'")
            if !isempty(label_bytes)
                write(buffer, label_bytes)
            end
            log_debug("Buffer position after label: $(position(buffer))")
            
            # Write vertex data with validation
            log_debug("Writing $(length(vertices)) vertices...")
            for (j, vertex) in enumerate(vertices)
                if length(vertex) < 3
                    log_debug("Error: Vertex $(j) in mesh $(i) has insufficient dimensions")
                    return create_error_mesh()
                end
                
                # CRITICAL: Validate and clamp vertex coordinates
                x = Float32(clamp(vertex[1], -1000.0, 1000.0))
                y = Float32(clamp(vertex[2], -1000.0, 1000.0)) 
                z = Float32(clamp(vertex[3], -1000.0, 1000.0))
                
                # Check for NaN or Inf values
                if !isfinite(x) || !isfinite(y) || !isfinite(z)
                    log_debug("Error: Invalid vertex coordinates at $(j) in mesh $(i)")
                    return create_error_mesh()
                end
                
                if j <= 3  # Log first 3 vertices for debugging
                    log_debug("  Vertex $(j): x=$(x), y=$(y), z=$(z)")
                end
                
                write(buffer, x)
                write(buffer, y)
                write(buffer, z)
            end
            log_debug("Buffer position after vertices: $(position(buffer))")
            
            # Write index data with validation
            log_debug("Writing $(length(indices)) indices ($(index_count) total)...")
            for face in indices
                # Convert to 0-based indexing and validate
                idx1 = UInt16(clamp(face[1] - 1, 0, vertex_count - 1))
                idx2 = UInt16(clamp(face[2] - 1, 0, vertex_count - 1))
                idx3 = UInt16(clamp(face[3] - 1, 0, vertex_count - 1))
                
                write(buffer, idx1)
                write(buffer, idx2)
                write(buffer, idx3)
            end
            log_debug("Buffer position after indices: $(position(buffer))")
            
            log_debug("Mesh $(i) written successfully, total buffer size: $(position(buffer))")
            
            # CRITICAL: Check buffer size to prevent memory explosion
            if position(buffer) > MAX_BINARY_SIZE
                log_debug("Error: Binary data size exceeded limit")
                return create_error_mesh()
            end
        end
        
        result = take!(buffer)
        log_debug("=== BINARY CONVERSION COMPLETE ===")
        log_debug("Final binary size: $(length(result)) bytes")
        
        # Log first 32 bytes in hex for debugging
        if length(result) >= 32
            hex_bytes = join([string(b, base=16, pad=2) for b in result[1:32]], " ")
            log_debug("First 32 bytes (hex): $(hex_bytes)")
            
            # Verify mesh count
            mesh_count_readback = reinterpret(UInt32, result[1:4])[1]
            log_debug("Mesh count verification: wrote=$(mesh_count), readback=$(mesh_count_readback)")
        end
        
        # CRITICAL: Add comprehensive binary data verification
        log_debug("=== VERIFYING BINARY DATA ===")
        if !verify_binary_data(result)
            log_debug("ERROR: Binary data verification failed, using error mesh")
            return create_error_mesh()
        end
        
        log_debug("Binary data verification passed")
        return result
        
    catch e
        log_debug("Error in meshes_to_binary: $(e)")
        return create_error_mesh()
    end
end

function verify_binary_data(data::Vector{UInt8})
    try
        if length(data) < 4
            log_debug("Verification failed: Data too small")
            return false
        end
        
        # Read mesh count
        mesh_count = reinterpret(UInt32, data[1:4])[1]
        log_debug("Mesh count: $(mesh_count)")
        
        if mesh_count == 0 || mesh_count > 1000
            log_debug("Verification failed: Invalid mesh count $(mesh_count)")
            return false
        end
        
        pos = 5  # Start after mesh count (4 bytes), so pos is 1-indexed position
        
        for i in 1:mesh_count
            if pos + 8 > length(data)
                log_debug("Verification failed: Mesh $(i) header incomplete")
                return false
            end
            
            # Read vertex and index counts
            vertex_count = reinterpret(UInt32, data[pos:pos+3])[1]
            pos += 4
            index_count = reinterpret(UInt32, data[pos:pos+3])[1]
            pos += 4
            
            log_debug("Mesh $(i): vertices=$(vertex_count), indices=$(index_count)")
            
            if vertex_count > MAX_VERTICES_PER_MESH || index_count > MAX_INDICES_PER_MESH
                log_debug("Verification failed: Mesh $(i) too large")
                return false
            end
            
            # Skip color (16 bytes: 4 floats * 4 bytes each)
            if pos + 16 > length(data)
                log_debug("Verification failed: Mesh $(i) color incomplete")
                return false
            end
            pos += 16
            
            # Read label length
            if pos + 4 > length(data)
                log_debug("Verification failed: Mesh $(i) label length incomplete")
                return false
            end
            label_length = reinterpret(UInt32, data[pos:pos+3])[1]
            pos += 4
            
            # Skip label
            if pos + label_length > length(data)
                log_debug("Verification failed: Mesh $(i) label incomplete")
                return false
            end
            pos += label_length
            
            # Calculate required data size
            vertex_data_size = vertex_count * 12  # 3 position floats * 4 bytes each
            index_data_size = index_count * 2     # uint16 * 2 bytes each
            required_data = vertex_data_size + index_data_size
            
            # CRITICAL FIX: Calculate available bytes correctly
            # pos is currently the 1-indexed position where data should start
            # length(data) is the total length
            # So available bytes = total_length - (current_position - 1)
            available_data = length(data) - (pos - 1)
            
            log_debug("Position before data: $(pos), Total length: $(length(data))")
            log_debug("Available data: $(available_data) bytes")
            log_debug("Required data: $(required_data) bytes")
            log_debug("Vertex data: $(vertex_data_size) bytes ($(vertex_count) vertices)")
            log_debug("Index data: $(index_data_size) bytes ($(index_count) indices)")
            
            if required_data > available_data
                log_debug("Verification failed: Mesh $(i) data incomplete")
                log_debug("Need $(required_data) bytes, have $(available_data) available")
                return false
            end
            
            # Skip vertex and index data
            pos += required_data
        end
        
        log_debug("Verification passed: processed $(mesh_count) meshes, used $(pos-1)/$(length(data)) bytes")
        return true
        
    catch e
        log_debug("Verification failed with exception: $(e)")
        return false
    end
end

# Function to parse query parameters from POST data
function parse_params(data::String)
    params = Dict{String, String}()
    try
        pairs = split(data, '&')
        for pair in pairs
            if occursin('=', pair)
                key, value = split(pair, '=', limit=2)
                params[key] = value
            end
        end
    catch e
        log_debug("Error parsing parameters: $(e)")
    end
    return params
end

function parse_multipart_form(headers, body)
    if !haskey(headers, "Content-Type") || !startswith(headers["Content-Type"], "multipart/form-data")
        return nothing
    end
    
    log_debug("Parsing multipart form data")
    
    try
        # Extract boundary from Content-Type header
        content_type = headers["Content-Type"]
        boundary_match = match(r"boundary=([^;,\s]+)", content_type)
        if boundary_match === nothing
            log_debug("No boundary found in Content-Type header")
            return nothing
        end
        
        boundary = "--" * boundary_match.captures[1]
        log_debug("Using boundary: $(boundary)")
        
        # Split by boundary
        parts = split(body, boundary)
        log_debug("Found $(length(parts)) parts")
        
        form_data = Dict{String, Any}()
        
        # Process each part (skip first and last which are empty)
        for (i, part) in enumerate(parts[2:end-1])
            if isempty(strip(part))
                continue
            end
            
            # Find the double newline that separates headers from content
            header_end = findfirst("\r\n\r\n", part)
            if header_end === nothing
                header_end = findfirst("\n\n", part)
            end
            if header_end === nothing
                log_debug("No header separator found in part $(i)")
                continue
            end
            
            headers_text = part[1:header_end[1]-1]
            content = part[header_end[end]+1:end]
            
            # Remove any trailing carriage returns/newlines from content
            content = rstrip(content, ['\r', '\n'])
            
            log_debug("Part $(i) headers: $(headers_text)")
            log_debug("Part $(i) content length: $(length(content))")
            
            # Extract field name from Content-Disposition header
            name_match = match(r"name=\"([^\"]+)\"", headers_text)
            if name_match !== nothing
                field_name = name_match.captures[1]
                log_debug("Field name: $(field_name)")
                
                # Check if this is a file field
                if occursin("filename=", headers_text)
                    # This is a file upload - save to temporary file
                    filename_match = match(r"filename=\"([^\"]*)\"", headers_text)
                    original_filename = filename_match !== nothing ? filename_match.captures[1] : "uploaded_file"
                    
                    log_debug("Processing file upload: $(original_filename)")
                    
                    # CRITICAL: Validate file size before saving
                    if length(content) > MAX_CSV_SIZE
                        log_debug("File too large: $(length(content)) bytes")
                        continue
                    end
                    
                    # Create a temporary file with proper extension
                    temp_file = tempname() * ".csv"
                    
                    # Write the file content
                    try
                        write(temp_file, content)
                        log_debug("Saved uploaded file to: $(temp_file)")
                        form_data[field_name] = temp_file
                    catch e
                        log_debug("Error saving uploaded file: $(e)")
                    end
                else
                    # This is a regular form field
                    form_data[field_name] = String(content)
                    log_debug("Added form field $(field_name): $(String(content))")
                end
            else
                log_debug("No field name found in part $(i)")
            end
        end
        
        log_debug("Parsed form data: $(keys(form_data))")
        return form_data
        
    catch e
        log_debug("Error parsing multipart form: $(e)")
        return nothing
    end
end

# Function to handle visualization requests with comprehensive safety
function handle_visualization(params::Dict{String, Any})
    try
        # Extract parameters - convert to String where needed
        data_source = string(get(params, "data_source", "point_cloud"))
        vis_type = string(get(params, "visualization_type", "embedding"))
        vis_mode = string(get(params, "visualization_mode", "points"))
        csv_file = string(get(params, "csv_file", ""))

        log_debug("Processing visualization: Data source=$(data_source), Type=$(vis_type), Mode=$(vis_mode), CSV file=$(csv_file)")

        # Generate dataset based on source
        points = Vector{Multivector{3}}()

        if !isempty(csv_file) && isfile(csv_file)
            # Handle CSV file
            log_debug("Processing CSV file for visualization")
            points = handle_csv_upload(csv_file)
        else
            # Generate a simple point cloud as fallback
            log_debug("No valid CSV file provided, generating fallback point cloud")
            try
                num_points = min(500, MAX_VERTICES_PER_MESH)
                for _ in 1:num_points
                    x = 2 * rand() - 1
                    y = 2 * rand() - 1
                    z = 2 * rand() - 1
            
                    mv = safe_vector(Float64[x, y, z])
                    push!(points, mv)
                end
            catch e
                log_debug("Error generating fallback points: $(e)")
                points = [safe_vector(Float64[0.0, 0.0, 0.0])]
            end
        end	

        # Ensure we have valid points
        if isempty(points)
            log_debug("No points generated, using single safe point")
            points = [safe_vector(Float64[0.0, 0.0, 0.0])]
        end

        log_debug("Generated dataset with $(length(points)) points")

        # Apply visualization type with safety
        transformed_points = apply_visualization(points, vis_type, vis_mode, params)
        log_debug("Applied visualization, resulting in $(length(transformed_points)) points")

        # Ensure transformed points are valid
        if isempty(transformed_points)
            log_debug("No transformed points, using original")
            transformed_points = points
        end

        # Create visualization meshes
        meshes = prepare_enhanced_visualizations(transformed_points, vis_mode, params)

        log_debug("Created $(length(meshes)) visualization meshes")

        # Ensure we have valid meshes
        if isempty(meshes)
            log_debug("No meshes created, using fallback")
            meshes = [(Point3f0[Point3f0(0.0, 0.0, 0.0)], NTuple{3, Int}[], [(1.0, 1.0, 1.0, 1.0)], "Fallback")]
        end

        # Convert to binary format
        binary_data = meshes_to_binary(meshes)
        log_debug("Generated binary data: $(length(binary_data)) bytes")

	if !verify_binary_data(binary_data)
            log_debug("ERROR: Binary data verification failed, using error mesh")
            binary_data = create_error_mesh()
        end
        return binary_data
    catch e
        println("Error in handle_visualization: ", e)
        println(stacktrace(catch_backtrace()))

        # Return a minimal valid binary format as fallback
        return create_error_mesh()
    end
end

# Function to handle an HTTP request with comprehensive error handling
# CRITICAL FIX: Update the response handling in BOTH backends
# This goes in both VRAlgorithmBuilderBackend.jl AND DataVisualizationServiceBackend.jl
# FIXED: Correct function name and routing for DataVisualizationServiceBackend.jl
# Replace the handle_request function in your DataVisualizationServiceBackend.jl with this:

function handle_request(client)
    try
        request = readline(client)
        
        if isempty(request)
            close(client)
            return
        end
        
        method, path, _ = split(request, ' ', limit=3)
        
        # Read headers
        headers = Dict{String, String}()
        while true
            line = readline(client)
            (line == "" || line == "\r\n") && break
            if occursin(':', line)
                key, value = split(line, ':', limit=2)
                headers[strip(key)] = strip(value)
            end
        end
        
        # Read body if present
        body = ""
        if method == "POST" && haskey(headers, "Content-Length")
            try
                content_length = parse(Int, headers["Content-Length"])
                if content_length > 0
                    body = String(read(client, content_length))
                end
            catch e
                println("Error reading request body: $(e)")
            end
        end
        
        println("Received $(method) request for $(path)")
        
        # Route requests
        response_body = nothing  # Use nothing to distinguish binary vs text
        content_type = "application/json"
        is_binary = false  # Track if response is binary
        
        if path == "/visualize_data" && method == "POST"
            # FIXED: Handle CSV visualization request
            log_debug("Content-Type: $(get(headers, "Content-Type", "unknown"))")
            
            # Parse form data (including file uploads)
            form_data = parse_multipart_form(headers, body)
            if form_data !== nothing
                log_debug("Parsing multipart form data")
                response_body = handle_visualization(form_data)
                content_type = "application/octet-stream"
                is_binary = true
            else
                # Fallback to URL-encoded parameters
                log_debug("Processing URL-encoded parameters")
                params = parse_params(body)
                response_body = handle_visualization(params)
                content_type = "application/octet-stream" 
                is_binary = true
            end
            
            # Clean up any temporary files
            if form_data !== nothing
                for (key, value) in form_data
                    if key == "csv_file" && isfile(string(value))
                        try
                            rm(string(value))
                            log_debug("Cleaned up temporary file: $(value)")
                        catch e
                            log_debug("Error cleaning up file: $(e)")
                        end
                    end
                end
            end
            
        elseif path == "/" && method == "GET"
            response_body = """
            {
                "service": "CSV Geometric Visualization Server",
                "version": "1.0.0",
                "status": "running",
                "port": 8000,
                "endpoints": [
                    "POST /visualize_data - Upload CSV and get 3D visualization"
                ],
                "safety_limits": {
                    "max_csv_size_mb": $(MAX_CSV_SIZE ÷ (1024*1024)),
                    "max_vertices": $(MAX_VERTICES_PER_MESH),
                    "max_binary_mb": $(MAX_BINARY_SIZE ÷ (1024*1024))
                }
            }
            """
        else
            response_body = """{"error": "Not found"}"""
        end
        
        # CRITICAL FIX: Handle binary vs text responses differently
        try
            write(client, "HTTP/1.1 200 OK\r\n")
            write(client, "Content-Type: $(content_type)\r\n")
            write(client, "Access-Control-Allow-Origin: *\r\n")
            write(client, "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n")
            write(client, "Access-Control-Allow-Headers: Content-Type\r\n")
            
            if is_binary && response_body isa Vector{UInt8}
                # FIXED: Handle binary data properly
                println("Sending binary response: $(length(response_body)) bytes")
                write(client, "Content-Length: $(length(response_body))\r\n")
                write(client, "\r\n")
                # CRITICAL: Write binary data as-is, don't convert to string
                write(client, response_body)
            else
                # Handle text responses
                response_str = string(response_body)
                write(client, "Content-Length: $(length(response_str))\r\n")
                write(client, "\r\n")
                write(client, response_str)
            end
        catch e
            println("Error sending response: $(e)")
        end
        
    catch e
        println("Error handling request: $(e)")
        try
            write(client, "HTTP/1.1 500 Internal Server Error\r\n")
            write(client, "Content-Type: application/json\r\n")
            write(client, "Content-Length: 25\r\n")
            write(client, "\r\n")
            write(client, """{"error": "Internal server error"}""")
        catch
            println("Unable to send error response")
        end
    finally
        try
            close(client)
        catch e
            println("Error closing client connection: $(e)")
        end
    end
end




# Start the server with enhanced error handling
function run_server(port=8000)
    try
        server = Sockets.listen(Sockets.IPv4(0, 0, 0, 0), port)
        println("Starting CSV Geometric Visualization Server on port $(port)...")
        println("Memory Safety Limits:")
        println("  - Max CSV size: $(MAX_CSV_SIZE ÷ (1024*1024)) MB")
        println("  - Max vertices per mesh: $(MAX_VERTICES_PER_MESH)")
        println("  - Max binary output: $(MAX_BINARY_SIZE ÷ (1024*1024)) MB")
        println("Available at: http://localhost:$(port)/")
        println("Server ready and waiting for connections...")

        while true
            try
                client = Sockets.accept(server)
                @async try
                    handle_request(client)
                catch e
                    println("Error handling request: ", e)
                    try
                        close(client)
                    catch
                        # Ignore close errors
                    end
                end
            catch e
                println("Error accepting connection: ", e)
                # Don't break the server loop for connection errors
                sleep(0.1)  # Brief pause before retrying
            end
        end
    catch e
        println("Fatal server error: ", e)
        println("Server shutting down...")
    end
end

# Main execution with error handling
try
    println("Initializing CSV Geometric Visualization Server...")
    println("Loading required packages and setting up safety limits...")
    
    # Validate that all required packages are available
    println("✓ GeometryBasics, Colors, LinearAlgebra loaded")
    println("✓ CSV, DataFrames, Statistics, MultivariateStats loaded") 
    println("✓ GeometricAI libraries loaded")
    println("✓ Safety constants initialized")
    println("✓ All validation functions ready")
    
    # Run the server
    run_server()
catch e
    println("Failed to start server: ", e)
    println("Please check that all required packages are installed:")
    println("  - GeometryBasics")
    println("  - Colors") 
    println("  - CSV")
    println("  - DataFrames")
    println("  - Statistics")
    println("  - MultivariateStats")
    println("  - GeometricAI (and submodules)")
    exit(1)
end
