# =====================================================
# UNIFIED VR-ML BACKEND - Core Structure & Imports
# Combines CSV Data Visualization + VR Algorithm Building
# Port: 8000 (Single unified service)
# =====================================================

using Sockets
using HTTP
using JSON3
using GeometryBasics
using Colors
using LinearAlgebra
using StaticArrays
using Random
using Dates
using UUIDs

# Import from GeometricAI library
using GeometricAI
using GeometricAI.GeometricManifolds
using GeometricAI.GeometricNeuralNetwork
using GeometricAI.GeometricVisualization
using GeometricAI.LieGroups
using GeometricAI.GeometricOptimizers
using GeometricAI: Multivector, scalar, vector
using GeometricAI: geometric_product, wedge_product, inner_product  
using GeometricAI: reverse, grade
using LinearAlgebra: norm, normalize, dot, cross
using GeometricAI.GeometricNeuralNetwork: ManifoldLinearLayer, GeometricReLU, forward
using GeometricAI.GeometricBackprop: backward, geometric_mse_loss, train!
using GeometricAI.GeometricOptimizers: RiemannianAdamManifold, register_parameters!, update!

# Add CSV utilities 
using CSV
using DataFrames
using Statistics
using MultivariateStats  # For PCA

# =====================================================
# UNIFIED CONSTANTS & SAFETY LIMITS
# =====================================================

# Geometric types
const Point3f0 = Point3{Float32}

# Safety limits for memory and processing
const MAX_VERTICES_PER_MESH = 100000
const MAX_INDICES_PER_MESH = 300000
const MAX_MESHES = 100
const MAX_BINARY_SIZE = 100 * 1024 * 1024  # 100MB limit
const MAX_CSV_SIZE = 10 * 1024 * 1024      # 10MB CSV limit
const MAX_CSV_ROWS = 10000                  # Maximum rows to process
const MAX_CSV_COLS = 50                     # Maximum columns to process

# VR Algorithm limits
const MAX_HYPERPLANES = 20
const MAX_SUPPORT_VECTORS = 1000
const MAX_GESTURE_HISTORY = 1000

# Visualization quality settings
const DEFAULT_SPHERE_RESOLUTION = 12
const DEFAULT_PLANE_GRID_SIZE = 10
const DEFAULT_SPHERE_RADIUS = 0.03f0

# =====================================================
# UNIFIED DATA STRUCTURES
# =====================================================

"""
VR Gesture data structure for capturing user interactions
"""
struct VRGesture
    id::String
    type::Symbol  # :hyperplane_cut, :margin_adjust, :support_vector_select, :kernel_shape, :data_sculpt
    position::Vector{Float64}  # 3D position in VR space
    orientation::Vector{Float64}  # Quaternion [x,y,z,w]
    magnitude::Float64  # Gesture intensity/size
    duration::Float64  # How long the gesture lasted
    timestamp::Float64  # When it occurred
    metadata::Dict{String, Any}  # Additional gesture-specific data
end

"""
Unified state that tracks both data visualization and algorithm construction
"""
mutable struct UnifiedMLState
    # === DATA VISUALIZATION STATE ===
    # Original CSV data
    raw_csv_data::DataFrame
    csv_metadata::Dict{String, Any}
    
    # Processed geometric data
    curve_points::Vector{Multivector{3}}
    labels::Vector{Int}
    class_names::Vector{String}
    geometric_form::String
    geometric_patterns::Dict{String, Any}
    
    # Data visualization meshes (the sculptable substrate)
    data_meshes::Vector{Dict{String, Any}}
    
    # === ALGORITHM CONSTRUCTION STATE ===
    algorithm_type::Symbol
    
    # Algorithm components built by gestures
    hyperplanes::Vector{Dict{String, Any}}
    support_vectors::Vector{Int}
    margins::Vector{Float64}
    kernel_params::Dict{String, Float64}
    
    # Algorithm visualization meshes (overlaid on data)
    algorithm_meshes::Vector{Dict{String, Any}}
    
    # === CODE GENERATION STATE ===
    algorithm_code::String
    training_code::String
    
    # === TRAINING STATE ===
    is_trained::Bool
    accuracy::Float64
    training_metrics::Dict{String, Any}
    
    # === INTERACTION STATE ===
    gesture_history::Vector{VRGesture}
    last_updated::Float64
    
    # === UNIFIED VISUALIZATION STATE ===
    # Combined meshes for VR rendering (data + algorithm)
    combined_meshes::Vector{Dict{String, Any}}
    visualization_mode::String  # "data_only", "algorithm_only", "combined"
end

"""
Initialize empty unified ML state
"""
function UnifiedMLState()
    UnifiedMLState(
        # Data visualization
        DataFrame(),
        Dict{String, Any}(),
        Multivector{3}[],
        Int[],
        String[],
        "point_cloud",
        Dict{String, Any}(),
        Dict{String, Any}[],
        
        # Algorithm construction
        :geometric_curve_svm,
        Dict{String, Any}[],
        Int[],
        Float64[],
        Dict{String, Float64}(),
        Dict{String, Any}[],
        
        # Code generation
        "",
        "",
        
        # Training
        false,
        0.0,
        Dict{String, Any}(),
        
        # Interaction
        VRGesture[],
        time(),
        
        # Unified visualization
        Dict{String, Any}[],
        "data_only"
    )
end

# Global unified state
const ML_STATE = UnifiedMLState()

# =====================================================
# LOGGING & DEBUGGING UTILITIES
# =====================================================

"""
Enhanced debug logging with timestamps and categories
"""
function log_debug(message::String, category::String = "GENERAL")
    timestamp = Dates.format(now(), "HH:MM:SS.sss")
    println("[$timestamp][$category] $message")
end

function log_error(message::String, error::Exception)
    timestamp = Dates.format(now(), "HH:MM:SS.sss")
    println("[$timestamp][ERROR] $message")
    println("  Exception: $error")
    println("  Stack trace:")
    for (exc, bt) in Base.catch_stack()
        showerror(stdout, exc, bt)
        println()
    end
end

function log_performance(operation::String, duration_ms::Float64, data_size::Int = 0)
    timestamp = Dates.format(now(), "HH:MM:SS.sss")
    if data_size > 0
        println("[$timestamp][PERF] $operation: $(duration_ms)ms ($(data_size) items)")
    else
        println("[$timestamp][PERF] $operation: $(duration_ms)ms")
    end
end

# =====================================================
# SAFETY & VALIDATION UTILITIES
# =====================================================

"""
Validate and clamp numerical values to prevent overflow
"""
function safe_clamp(value::Real, min_val::Real = -1000.0, max_val::Real = 1000.0)
    if !isfinite(value)
        return 0.0
    end
    return clamp(Float64(value), Float64(min_val), Float64(max_val))
end

"""
Validate multivector before creating points
"""
function validate_multivector(mv::Multivector{N}) where N
    for component in mv.components
        if !isfinite(component)
            log_debug("Invalid multivector component: $component", "VALIDATION")
            return false
        end
        if abs(component) > 1000.0
            log_debug("Multivector component out of bounds: $component", "VALIDATION")
            return false
        end
    end
    return true
end

"""
Safe multivector creation with validation and fallback
"""
function safe_vector(components::Vector{Float64})
    # Validate and clamp components
    safe_components = Float64[]
    for comp in components
        push!(safe_components, safe_clamp(comp))
    end
    
    try
        # CORRECT: Use the vector() function from your GeometricAI module
        mv = vector(safe_components)
        if validate_multivector(mv)
            return mv
        else
            log_debug("Multivector validation failed, using fallback", "VALIDATION")
            # CORRECT: Return identity multivector
            identity_components = zeros(8)
            identity_components[1] = 1.0
            return Multivector(3, identity_components)
        end
    catch e
        log_error("Error creating multivector", e)
        # CORRECT: Return identity multivector
        identity_components = zeros(8)
        identity_components[1] = 1.0
        return Multivector(3, identity_components)
    end
end

"""
Validate mesh data before processing
"""
function validate_mesh_data(vertices::Vector, indices::Vector, colors::Vector)
    # Check vertices
    if length(vertices) > MAX_VERTICES_PER_MESH
        log_debug("Too many vertices: $(length(vertices))", "VALIDATION")
        return false
    end
    
    # Check indices
    if length(indices) * 3 > MAX_INDICES_PER_MESH
        log_debug("Too many indices: $(length(indices) * 3)", "VALIDATION")
        return false
    end
    
    # Validate index bounds
    for face in indices
        if any(idx -> idx < 1 || idx > length(vertices), face)
            log_debug("Index out of bounds in face: $face", "VALIDATION")
            return false
        end
    end
    
    return true
end

"""
Create error mesh for fallback situations
"""
function create_error_mesh()
    log_debug("Creating error mesh fallback", "SAFETY")
    buffer = IOBuffer()
    
    # Write minimal valid mesh: single triangle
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
    write(buffer, Float32(0.0))   # V1: X, Y, Z
    write(buffer, Float32(0.0))
    write(buffer, Float32(0.0))
    
    write(buffer, Float32(0.1))   # V2: X, Y, Z
    write(buffer, Float32(0.0))
    write(buffer, Float32(0.0))
    
    write(buffer, Float32(0.0))   # V3: X, Y, Z
    write(buffer, Float32(0.1))
    write(buffer, Float32(0.0))
    
    # Triangle indices (0-based)
    write(buffer, UInt16(0))
    write(buffer, UInt16(1))
    write(buffer, UInt16(2))
    
    return take!(buffer)
end

# =====================================================
# GEOMETRIC UTILITY FUNCTIONS
# =====================================================

"""
Convert quaternion [x,y,z,w] to rotation matrix
"""
function rotation_from_quaternion(q::SVector{4})
    x, y, z, w = q[1], q[2], q[3], q[4]
    
    # Normalize quaternion
    norm_q = sqrt(x*x + y*y + z*z + w*w)
    if norm_q > 0
        x, y, z, w = x/norm_q, y/norm_q, z/norm_q, w/norm_q
    end
    
    # Convert to rotation matrix
    R = [
        1-2*(y*y+z*z)  2*(x*y-z*w)    2*(x*z+y*w);
        2*(x*y+z*w)    1-2*(x*x+z*z)  2*(y*z-x*w);
        2*(x*z-y*w)    2*(y*z+x*w)    1-2*(x*x+y*y)
    ]
    
    return (matrix = R,)
end

"""
Convert multivector to 3D point with validation
"""
function multivector_to_point(mv::Multivector{N}) where N
    # Extract vector components (using first 3 dimensions)
    x = length(mv.components) > 1 ? mv.components[2] : 0.0
    y = length(mv.components) > 2 ? mv.components[3] : 0.0
    z = length(mv.components) > 3 ? mv.components[4] : 0.0

    # Validate and clamp coordinates
    x = safe_clamp(x)
    y = safe_clamp(y)
    z = safe_clamp(z)

    return Point3f0(x, y, z)
end

"""
Calculate distance between two 3D points
"""
function point_distance(p1::Vector{Float64}, p2::Vector{Float64})
    if length(p1) < 3 || length(p2) < 3
        return Inf
    end
    return sqrt((p1[1] - p2[1])^2 + (p1[2] - p2[2])^2 + (p1[3] - p2[3])^2)
end

# =====================================================
# CORE INITIALIZATION MESSAGE COMPLETE
# =====================================================

println("✓ Unified VR-ML Backend Core Structure Loaded")
println("  - Safety limits and constants configured")
println("  - Unified data structures defined") 
println("  - Logging and validation utilities ready")
println("  - Geometric utility functions loaded")
println("Ready for Message 2: CSV Processing & Data Analysis...")

# =====================================================
# UNIFIED VR-ML BACKEND - CSV Processing & Data Analysis
# Message 2: Enhanced CSV handling with algorithm preparation
# =====================================================

# =====================================================
# CSV FILE PROCESSING WITH UNIFIED STATE INTEGRATION
# =====================================================

"""
Process CSV file with comprehensive validation and error handling
Integrates directly with unified ML state for seamless data→algorithm pipeline
"""
function process_csv_file!(state::UnifiedMLState, file_path::String)
    log_debug("Processing CSV file: $(file_path)", "CSV")
    
    # Reset previous data state
    state.raw_csv_data = DataFrame()
    state.csv_metadata = Dict{String, Any}()
    
    # File existence and basic validation
    if !isfile(file_path)
        log_debug("CSV file does ! exist: $(file_path)", "CSV")
        return false
    end
    
    # Check file size
    file_size = filesize(file_path)
    if file_size > MAX_CSV_SIZE
        log_debug("CSV file too large: $(file_size) bytes (max $(MAX_CSV_SIZE))", "CSV")
        return false
    end
    
    if file_size == 0
        log_debug("CSV file is empty", "CSV")
        return false
    end
    
    # Store file metadata
    state.csv_metadata["file_path"] = file_path
    state.csv_metadata["file_size"] = file_size
    state.csv_metadata["upload_timestamp"] = time()
    
    try
        start_time = time()
        
        # Read CSV with safety limits
        df = CSV.read(file_path, DataFrame, limit=MAX_CSV_ROWS)
        
        # Validate DataFrame
        if size(df, 1) == 0
            log_debug("CSV resulted in empty DataFrame", "CSV")
            return false
        end
        
        # Limit columns if too many
        if size(df, 2) > MAX_CSV_COLS
            log_debug("Too many columns ($(size(df, 2))), taking first $(MAX_CSV_COLS)", "CSV")
            df = df[:, 1:MAX_CSV_COLS]
        end
        
        # Store processed data
        state.raw_csv_data = df
        state.csv_metadata["rows"] = size(df, 1)
        state.csv_metadata["columns"] = size(df, 2)
        state.csv_metadata["column_names"] = names(df)
        
        processing_time = (time() - start_time) * 1000
        log_performance("CSV Processing", processing_time, size(df, 1))
        log_debug("Successfully read CSV with $(size(df,1)) rows and $(size(df,2)) columns", "CSV")
        
        return true
        
    catch e
        log_error("Error reading CSV file", e)
        return false
    end
end

"""
Enhanced mesh creation that combines the old backend's visual quality
with the new backend's algorithm construction capabilities
"""
function create_enhanced_sculptable_mesh_from_points(points::Vector{Multivector{3}}, vis_mode::String, params::Dict{String, Any})
    log_debug("Creating holographic surface mesh (no spheres): $(length(points)) points", "ENHANCED_MESH")
    
    if isempty(points)
        return create_fallback_mesh_data()
    end

    try
        # Convert multivectors to 3D vertices - preserve algorithm state
        vertices = Point3f0[]
        for point in points
            # Extract geometric coordinates (transformed by gestures)
            x = length(point.components) > 1 ? Float32(point.components[2]) : 0.0f0
            y = length(point.components) > 2 ? Float32(point.components[3]) : 0.0f0  
            z = length(point.components) > 3 ? Float32(point.components[4]) : 0.0f0
            
            # Validate and clamp (preserve safety)
            x = clamp(x, -10.0f0, 10.0f0)
            y = clamp(y, -10.0f0, 10.0f0)
            z = clamp(z, -10.0f0, 10.0f0)
            
            push!(vertices, Point3f0(x, y, z))
        end
        
        # FORCE SURFACE MODE - NO SPHERES EVER
        if vis_mode == "points"
            # Override points mode to create surface instead
            return create_holographic_surface_mesh(vertices, points)
        elseif vis_mode == "surface" || vis_mode == "wireframe"
            return create_holographic_surface_mesh(vertices, points)
        elseif vis_mode == "heatmap"
            return create_holographic_heatmap_mesh(vertices, points)
        else
            return create_holographic_surface_mesh(vertices, points)
        end
        
    catch e
        log_error("Error creating holographic mesh", e)
        return create_fallback_mesh_data()
    end
end

function create_holographic_surface_mesh(vertices::Vector{Point3f0}, source_points::Vector{Multivector{3}})
    if length(vertices) < 3
        return create_fallback_mesh_data()
    end
    
    log_debug("Creating enhanced holographic surface mesh for $(length(vertices)) vertices", "HOLOGRAPHIC")
    
    try
        # Use the SIMPLE triangulation from first backend
        indices = create_simple_surface_triangulation(vertices)
        
        # ENHANCED: Calculate Z-range for height-based coloring
        z_values = [length(p.components) > 3 ? p.components[4] : 0.0 for p in source_points]
        z_range = (minimum(z_values), maximum(z_values))
        
        # Generate ENHANCED holographic colors with height gradients
        colors = NTuple{4, Float32}[]
        for (i, point) in enumerate(source_points)
            if i <= length(vertices)
                color = assign_enhanced_plane_color(point, i, length(source_points), z_range)
                push!(colors, color)
            end
        end
        
        # Ensure we have colors for all vertices
        while length(colors) < length(vertices)
            push!(colors, (0.0f0, 1.0f0, 1.0f0, 0.6f0))  # Default holographic cyan
        end
        
        return (
            vertices = vertices,
            indices = indices,
            colors = colors,
            metadata = Dict(
                "type" => "enhanced_holographic_surface",
                "enhanced_3d" => true,
                "triangle_count" => length(indices),
                "holographic" => true,
                "height_gradient" => true,
                "sculptable" => true,  # Keep VR capabilities
                "supports_hyperplane_gestures" => true,
                "algorithm_ready" => true
            )
        )
        
    catch e
        log_error("Error creating enhanced holographic surface mesh", e)
        return create_fallback_mesh_data()
    end
end

# 3. ADD simple triangulation (copy from first backend)
function create_simple_surface_triangulation(vertices::Vector{Point3f0})
    indices = NTuple{3, Int}[]
    n_vertices = length(vertices)
    
    if n_vertices < 3
        return indices
    end
    
    try
        # ENHANCED: Better triangulation for 3D surfaces
        if n_vertices <= 100
            log_debug("Using enhanced proximity triangulation for 3D surface", "HOLOGRAPHIC")
            
            # Improved triangulation that respects 3D structure
            for i in 1:min(n_vertices-2, 60)  # Slightly more triangles for smoother surface
                base_point = vertices[i]
                
                # Find closest neighbors with 3D distance
                distances = []
                for j in (i+1):n_vertices
                    if j != i && j <= length(vertices)
                        # Use full 3D distance for better surface representation
                        dist = sqrt((vertices[j][1] - base_point[1])^2 + 
                                   (vertices[j][2] - base_point[2])^2 + 
                                   (vertices[j][3] - base_point[3])^2)
                        push!(distances, (j, dist))
                    end
                end
                
                sort!(distances, by=x->x[2])
                
                # Create triangles with improved connectivity
                for k in 1:min(4, length(distances)-1)  # More connections for smoother surface
                    j1, _ = distances[k]
                    j2, _ = distances[k+1]
                    
                    if j1 <= n_vertices && j2 <= n_vertices
                        push!(indices, (i, j1, j2))
                    end
                end
            end
        else
            # For larger datasets, use improved fan triangulation
            log_debug("Using enhanced fan triangulation for large 3D surface", "HOLOGRAPHIC")
            center_idx = n_vertices ÷ 2
            
            # Create multiple fans for better coverage
            fan_centers = [center_idx, n_vertices ÷ 4, 3 * n_vertices ÷ 4]
            
            for center in fan_centers
                if center <= n_vertices
                    for i in 1:(n_vertices-1)
                        if i != center
                            next_i = i == n_vertices ? 1 : i + 1
                            if next_i != center && length(indices) < 200  # Limit for performance
                                push!(indices, (center, i, next_i))
                            end
                        end
                    end
                end
            end
        end
        
    catch e
        log_debug("Enhanced triangulation failed, using basic fallback: $(e)", "HOLOGRAPHIC")
        # Simple fallback: triangle fan
        for i in 2:(n_vertices-1)
            push!(indices, (1, i, i+1))
        end
    end
    
    log_debug("Created enhanced 3D triangulation: $(length(indices)) triangles", "HOLOGRAPHIC")
    return indices
end

# 4. ADD simple holographic coloring (copy from first backend)
function assign_holographic_color_simple(point::Multivector{N}, index::Int, total_points::Int) where N
    # Use scalar component as base value
    base_value = length(point.components) > 0 ? point.components[1] : 0.0
    base_value = clamp(base_value, 0.0, 1.0)
    
    # Add holographic shimmer effect
    shimmer = 0.2 * sin(index * 0.1) * cos(index * 0.07)
    value = clamp(base_value + shimmer, 0.0, 1.0)
    
    # HOLOGRAPHIC BLUE-CYAN COLOR SCHEME (from first backend)
    if value <= 0.25
        r, g, b = 0.0, 0.8, 1.0  # Electric cyan
    elseif value <= 0.5
        r, g, b = 0.0, 0.9, 1.0  # Pure electric blue
    elseif value <= 0.75
        r, g, b = 0.0, 1.0, 0.8  # Cyan-green
    else
        r, g, b = 0.5, 1.0, 1.0  # Light cyan
    end
    
    # Enhanced alpha for translucent holographic effect
    base_alpha = 0.6f0  # Perfect holographic transparency
    alpha_variation = 0.15f0 * sin(index * 0.05)
    alpha = clamp(base_alpha + alpha_variation, 0.5f0, 0.8f0)
    
    return (Float32(r), Float32(g), Float32(b), alpha)
end

# 5. ADD holographic heatmap version
function create_holographic_heatmap_mesh(vertices::Vector{Point3f0}, source_points::Vector{Multivector{3}})
    log_debug("Creating holographic heatmap mesh", "HOLOGRAPHIC")
    
    # Extract scalar values for heat mapping (preserve algorithm state)
    scalar_values = Float64[]
    for point in source_points
        scalar_val = length(point.components) > 0 ? point.components[1] : 0.0
        push!(scalar_values, scalar_val)
    end
    
    # Normalize scalar values
    if !isempty(scalar_values)
        min_val, max_val = extrema(scalar_values)
        if min_val != max_val
            scalar_values = (scalar_values .- min_val) ./ (max_val - min_val)
        else
            scalar_values = zeros(length(scalar_values))
        end
    end
    
    # Create triangulation using simple approach
    indices = create_simple_surface_triangulation(vertices)
    
    # Generate HOLOGRAPHIC heat-mapped colors
    colors = NTuple{4, Float32}[]
    for (i, scalar_val) in enumerate(scalar_values)
        if i <= length(vertices)
            # HOLOGRAPHIC heatmap color calculation
            heat_color = calculate_holographic_heatmap_color(scalar_val)
            
            # Add holographic transparency zones
            if scalar_val < 0.3
                zone_color = (heat_color[1], heat_color[2], heat_color[3], 0.7f0)  # More opaque
            elseif scalar_val > 0.7
                zone_color = (heat_color[1], heat_color[2], heat_color[3], 0.8f0)  # High opacity  
            else
                zone_color = (heat_color[1], heat_color[2], heat_color[3], 0.5f0)  # Translucent
            end
            
            push!(colors, zone_color)
        end
    end
    
    # Ensure we have colors for all vertices
    while length(colors) < length(vertices)
        push!(colors, (0.0f0, 0.8f0, 1.0f0, 0.6f0))  # Default holographic
    end
    
    return (
        vertices = vertices,
        indices = indices,
        colors = colors,
        metadata = Dict(
            "type" => "holographic_heatmap_zones",
            "old_style" => true,
            "zone_count" => 3,
            "sculptable" => true,
            "supports_zone_gestures" => true,
            "scalar_range" => (minimum(scalar_values), maximum(scalar_values)),
            "algorithm_ready" => true,
            "holographic" => true
        )
    )
end

# 6. ADD holographic heatmap coloring
function calculate_holographic_heatmap_color(scalar_value::Float64)
    # Clamp and normalize value
    value = clamp(scalar_value, 0.0, 1.0)
    
    # Create HOLOGRAPHIC heat map gradient: blue -> cyan -> bright cyan -> white-cyan
    if value <= 0.25
        # Deep blue to cyan
        t = value * 4
        r, g, b = 0.0, 0.4 + 0.4*t, 1.0
    elseif value <= 0.5
        # Cyan to bright cyan
        t = (value - 0.25) * 4
        r, g, b = 0.0, 0.8 + 0.2*t, 1.0
    elseif value <= 0.75
        # Bright cyan to cyan-white
        t = (value - 0.5) * 4
        r, g, b = 0.2*t, 1.0, 1.0
    else
        # Cyan-white to bright white-cyan
        t = (value - 0.75) * 4
        r, g, b = 0.2 + 0.3*t, 1.0, 1.0
    end
    
    return (Float32(r), Float32(g), Float32(b), 0.7f0)
end

"""
Create sphere mesh using old backend's high-quality approach
while preserving algorithm construction data
"""
function create_old_style_sphere_mesh(center_points::Vector{Point3f0}, source_points::Vector{Multivector{3}})
    # REDIRECT to surface mesh instead of creating spheres
    log_debug("Redirecting sphere creation to holographic surface", "HOLOGRAPHIC")
    return create_holographic_surface_mesh(center_points, source_points)
end

"""
Create surface mesh using old backend's triangulation approach
"""
function create_old_style_surface_mesh(vertices::Vector{Point3f0}, source_points::Vector{Multivector{3}})
    if length(vertices) < 3
        return create_fallback_mesh_data()
    end
    
    log_debug("Creating old-style surface mesh for $(length(vertices)) vertices", "ENHANCED_MESH")
    
    try
        # Use old backend's enhanced triangulation approach
        indices = create_old_style_surface_triangulation(vertices)
        
        # Generate colors with algorithm state preservation
        colors = NTuple{4, Float32}[]
        for (i, point) in enumerate(source_points)
            if i <= length(vertices)
                color = calculate_enhanced_holographic_color(point, i, length(source_points))
                push!(colors, color)
            end
        end
        
        # Ensure we have colors for all vertices
        while length(colors) < length(vertices)
            push!(colors, (0.7f0, 0.7f0, 0.7f0, 1.0f0))
        end
        
        return (
            vertices = vertices,
            indices = indices,
            colors = colors,
            metadata = Dict(
                "type" => "enhanced_sculptable_surface",
                "old_style" => true,
                "triangle_count" => length(indices),
                "cuttable" => true,
                "supports_hyperplane_gestures" => true,
                "algorithm_ready" => true
            )
        )
        
    catch e
        log_error("Error creating old-style surface mesh", e)
        return create_fallback_mesh_data()
    end
end

"""
Enhanced triangulation using old backend's approach but optimized for algorithm construction
"""
function create_old_style_surface_triangulation(vertices::Vector{Point3f0})
    indices = NTuple{3, Int}[]
    n_vertices = length(vertices)
    
    if n_vertices < 3
        return indices
    end
    
    try
        # Old backend's approach: proximity-based triangulation for small datasets
        if n_vertices <= 100
            log_debug("Using old-style proximity triangulation", "ENHANCED_MESH")
            
            # Find triangulation based on proximity (exact old backend approach)
            for i in 1:min(n_vertices-2, 50)  # Limit triangles for performance
                base_point = vertices[i]
                
                # Find closest neighbors
                distances = [(j, norm(vertices[j] - base_point)) for j in (i+1):n_vertices]
                sort!(distances, by=x->x[2])
                
                # Create triangles with nearby points
                for k in 1:min(3, length(distances)-1)
                    j1, _ = distances[k]
                    j2, _ = distances[k+1]
                    
                    if j1 <= n_vertices && j2 <= n_vertices
                        push!(indices, (i, j1, j2))
                    end
                end
            end
        else
            # For larger datasets, use fan triangulation (old backend fallback)
            log_debug("Using old-style fan triangulation", "ENHANCED_MESH")
            center_idx = n_vertices ÷ 2
            for i in 1:(n_vertices-1)
                if i != center_idx
                    next_i = i == n_vertices ? 1 : i + 1
                    if next_i != center_idx
                        push!(indices, (center_idx, i, next_i))
                    end
                end
            end
        end
        
    catch e
        log_debug("Enhanced triangulation failed, using simple fallback: $(e)", "ENHANCED_MESH")
        # Simple fallback: triangle fan
        for i in 2:(n_vertices-1)
            push!(indices, (1, i, i+1))
        end
    end
    
    log_debug("Created old-style triangulation: $(length(indices)) triangles", "ENHANCED_MESH")
    return indices
end

"""
Create heatmap mesh using old backend's approach with enhanced algorithm awareness
"""
function create_old_style_heatmap_mesh(vertices::Vector{Point3f0}, source_points::Vector{Multivector{3}})
    log_debug("Creating old-style heatmap mesh with algorithm awareness", "ENHANCED_MESH")
    
    # Extract scalar values for heat mapping (preserve algorithm state)
    scalar_values = Float64[]
    for point in source_points
        scalar_val = length(point.components) > 0 ? point.components[1] : 0.0
        push!(scalar_values, scalar_val)
    end
    
    # Normalize scalar values (old backend approach)
    if !isempty(scalar_values)
        min_val, max_val = extrema(scalar_values)
        if min_val != max_val
            scalar_values = (scalar_values .- min_val) ./ (max_val - min_val)
        else
            scalar_values = zeros(length(scalar_values))
        end
    end
    
    # Create triangulation using old backend approach
    indices = create_old_style_surface_triangulation(vertices)
    
    # Generate heat-mapped colors with old backend's approach
    colors = NTuple{4, Float32}[]
    for (i, scalar_val) in enumerate(scalar_values)
        if i <= length(vertices)
            # Old backend's heatmap color calculation (enhanced)
            heat_color = calculate_old_style_heatmap_color(scalar_val)
            
            # Add algorithm-aware transparency zones
            if scalar_val < 0.3
                zone_color = (heat_color[1], heat_color[2], heat_color[3], 0.8f0)  # High opacity
            elseif scalar_val > 0.7
                zone_color = (heat_color[1], heat_color[2], heat_color[3], 0.9f0)  # High opacity  
            else
                zone_color = (heat_color[1], heat_color[2], heat_color[3], 0.6f0)  # Medium opacity
            end
            
            push!(colors, zone_color)
        end
    end
    
    # Ensure we have colors for all vertices
    while length(colors) < length(vertices)
        push!(colors, (0.5f0, 0.5f0, 0.5f0, 0.7f0))
    end
    
    return (
        vertices = vertices,
        indices = indices,
        colors = colors,
        metadata = Dict(
            "type" => "enhanced_heatmap_zones",
            "old_style" => true,
            "zone_count" => 3,
            "sculptable" => true,
            "supports_zone_gestures" => true,
            "scalar_range" => (minimum(scalar_values), maximum(scalar_values)),
            "algorithm_ready" => true
        )
    )
end

"""
Enhanced holographic coloring that combines old backend's visual appeal
with new backend's algorithm awareness
"""
function calculate_enhanced_holographic_color(point::Multivector{N}, index::Int, total_points::Int) where N
    # Use scalar component as base value (algorithm state)
    base_value = length(point.components) > 0 ? point.components[1] : 0.0
    base_value = clamp(base_value, 0.0, 1.0)
    
    # Old backend's holographic shimmer effect (exact replica)
    shimmer = 0.2 * sin(index * 0.1) * cos(index * 0.07)
    value = clamp(base_value + shimmer, 0.0, 1.0)
    
    # Enhanced alpha for translucent holographic effect (old backend style)
    base_alpha = 0.75f0  # Semi-transparent for holographic look
    alpha_variation = 0.15f0 * sin(index * 0.05)
    alpha = clamp(base_alpha + alpha_variation, 0.6f0, 0.9f0)
    
    # Initialize RGB values with defaults
    r, g, b = 0.5, 0.5, 0.5  # Default fallback values
    
    # Old backend's holographic color scheme with algorithm awareness
    try
        # Custom holographic color scheme with iridescent effects (old backend)
        hue_base = value * 0.8
        hue_shift = 0.1 * sin(index * 0.03)  # Subtle hue variation
        hue = (hue_base + hue_shift) % 1.0
        
        saturation = 0.8 + 0.2 * cos(index * 0.02)  # Varying saturation
        brightness = 0.9 + 0.1 * sin(index * 0.04)  # Varying brightness
        
        # HSV to RGB with enhanced saturation (old backend approach)
        c = brightness * saturation
        x = c * (1 - abs((hue * 6) % 2 - 1))
        m = brightness - c
        
        r, g, b = if hue < 1/6
            c, x, 0
        elseif hue < 2/6
            x, c, 0
        elseif hue < 3/6
            0, c, x
        elseif hue < 4/6
            0, x, c
        elseif hue < 5/6
            x, 0, c
        else
            c, 0, x
        end
        
        r, g, b = r+m, g+m, b+m
        
        # Add electric glow effect for sci-fi look (old backend)
        glow_intensity = 1.3
        r = min(r * glow_intensity, 1.0)
        g = min(g * glow_intensity, 1.0)
        b = min(b * glow_intensity, 1.0)
        
    catch e
        log_debug("Error in enhanced holographic color assignment: $(e)", "ENHANCED_MESH")
        r, g, b = 0.5, 0.5, 0.5  # Set fallback values again inside catch block
    end
    
    # Validate and clamp (safety from new backend)
    final_r = clamp(Float32(r), 0.0f0, 1.0f0)
    final_g = clamp(Float32(g), 0.0f0, 1.0f0)
    final_b = clamp(Float32(b), 0.0f0, 1.0f0)
    
    return (final_r, final_g, final_b, alpha)
end

"""
Old backend's heatmap color calculation (exact replica)
"""
function calculate_old_style_heatmap_color(scalar_value::Float64)
    # Clamp and normalize value (old backend)
    value = clamp(scalar_value, 0.0, 1.0)
    
    # Create smooth heat map gradient: blue -> cyan -> green -> yellow -> red (old backend)
    if value <= 0.25
        # Blue to cyan
        t = value * 4
        r, g, b = 0.0, t, 1.0
    elseif value <= 0.5
        # Cyan to green
        t = (value - 0.25) * 4
        r, g, b = 0.0, 1.0, 1.0 - t
    elseif value <= 0.75
        # Green to yellow
        t = (value - 0.5) * 4
        r, g, b = t, 1.0, 0.0
    else
        # Yellow to red
        t = (value - 0.75) * 4
        r, g, b = 1.0, 1.0 - t, 0.0
    end
    
    return (Float32(r), Float32(g), Float32(b), 0.8f0)
end

"""
Enhanced binary export that preserves old backend's exact format
while supporting algorithm construction
"""
function export_enhanced_meshes_binary(state::UnifiedMLState)
    log_debug("Exporting enhanced meshes with old visual style", "ENHANCED_EXPORT")
    
    try
        start_time = time()
        
        # Get meshes for export (preserve new backend logic)
        meshes_to_export = get_meshes_for_export(state)
        
        if isempty(meshes_to_export)
            log_debug("No meshes to export", "ENHANCED_EXPORT")
            return create_empty_binary_mesh()
        end
        
        # Convert meshes using enhanced approach
        enhanced_meshes = []
        for mesh in meshes_to_export
            enhanced_mesh = convert_to_enhanced_mesh(mesh)
            push!(enhanced_meshes, enhanced_mesh)
        end
        
        # Use old backend's exact binary format
        binary_data = convert_enhanced_meshes_to_old_binary_format(enhanced_meshes)
        
        # Verify with old backend's verification approach
        if !verify_old_style_binary_data(binary_data)
            log_debug("Enhanced binary data verification failed, using fallback", "ENHANCED_EXPORT")
            return create_error_mesh_binary()
        end
        
        export_time = (time() - start_time) * 1000
        log_performance("Enhanced Binary Export", export_time, length(enhanced_meshes))
        
        log_debug("Exported $(length(enhanced_meshes)) enhanced meshes ($(length(binary_data)) bytes)", "ENHANCED_EXPORT")
        
        return binary_data
        
    catch e
        log_error("Error exporting enhanced meshes", e)
        return create_error_mesh_binary()
    end
end

"""
Convert new backend mesh to enhanced format with old visual style
"""
function convert_to_enhanced_mesh(mesh::Dict{String, Any})
    try
        vertices = get(mesh, "vertices", Vector{Vector{Float64}}())
        indices = get(mesh, "indices", Vector{UInt16}())
        colors = get(mesh, "colors", Vector{NTuple{4, Float32}}())
        label = get(mesh, "label", "Enhanced_Mesh")
        
        # Convert to old backend format while preserving algorithm data
        enhanced_vertices = [Point3f0(v[1], v[2], v[3]) for v in vertices if length(v) >= 3]
        
        # Handle both tuple and flat index formats (preserve new backend logic)
        enhanced_indices = NTuple{3, Int}[]
        if !isempty(indices)
            if typeof(indices[1]) <: Tuple
                enhanced_indices = indices
            else
                # Convert flat to tuple format
                for i in 1:3:length(indices)
                    if i + 2 <= length(indices)
                        push!(enhanced_indices, (Int(indices[i]), Int(indices[i+1]), Int(indices[i+2])))
                    end
                end
            end
        end
        
        # Preserve colors from algorithm state
        enhanced_colors = colors
        
        return (enhanced_vertices, enhanced_indices, enhanced_colors, label)
        
    catch e
        log_error("Error converting to enhanced mesh", e)
        return create_fallback_enhanced_mesh()
    end
end

"""
Convert enhanced meshes to old backend's exact binary format
"""
function convert_enhanced_meshes_to_old_binary_format(meshes)
    log_debug("Converting enhanced meshes to old binary format", "ENHANCED_EXPORT")
    
    buffer = IOBuffer()
    
    try
        # Old backend's exact header format
        write(buffer, UInt32(length(meshes)))
        
        for (i, (vertices, indices, colors, label)) in enumerate(meshes)
            log_debug("Processing enhanced mesh $i: $(length(vertices)) vertices", "ENHANCED_EXPORT")
            
            # Old backend's exact mesh format
            write(buffer, UInt32(length(vertices)))
            write(buffer, UInt32(length(indices) * 3))  # Total indices
            
            # Primary color (old backend approach)
            primary_color = isempty(colors) ? (0.7f0, 0.7f0, 0.7f0, 1.0f0) : colors[1]
            
            write(buffer, Float32(primary_color[1]))
            write(buffer, Float32(primary_color[2]))
            write(buffer, Float32(primary_color[3]))
            write(buffer, Float32(primary_color[4]))
            
            # Label (old backend format)
            label_bytes = Vector{UInt8}(label)
            write(buffer, UInt32(length(label_bytes)))
            write(buffer, label_bytes)
            
            # Vertices (old backend format)
            for vertex in vertices
                write(buffer, Float32(vertex[1]))
                write(buffer, Float32(vertex[2]))
                write(buffer, Float32(vertex[3]))
            end
            
            # Indices (old backend format)
            for triangle in indices
                write(buffer, UInt16(triangle[1] - 1))  # 0-based
                write(buffer, UInt16(triangle[2] - 1))
                write(buffer, UInt16(triangle[3] - 1))
            end
        end
        
        result = take!(buffer)
        log_debug("Generated enhanced binary: $(length(result)) bytes", "ENHANCED_EXPORT")
        
        return result
        
    catch e
        log_error("Error in enhanced binary conversion", e)
        return create_error_mesh_binary()
    end
end

"""
Verify binary data using old backend's approach
"""
function verify_old_style_binary_data(data::Vector{UInt8})
    try
        if length(data) < 4
            return false
        end
        
        mesh_count = reinterpret(UInt32, data[1:4])[1]
        if mesh_count == 0 || mesh_count > MAX_MESHES
            return false
        end
        
        pos = 5
        for i in 1:mesh_count
            if pos + 8 > length(data)
                return false
            end
            
            vertex_count = reinterpret(UInt32, data[pos:pos+3])[1]
            pos += 4
            index_count = reinterpret(UInt32, data[pos:pos+3])[1]
            pos += 4
            
            if vertex_count > MAX_VERTICES_PER_MESH || index_count > MAX_INDICES_PER_MESH
                return false
            end
            
            # Skip color and label
            pos += 16  # Color
            if pos + 4 > length(data) return false end
            label_length = reinterpret(UInt32, data[pos:pos+3])[1]
            pos += 4 + label_length
            
            # Skip vertex and index data
            vertex_data_size = vertex_count * 12
            index_data_size = index_count * 2
            pos += vertex_data_size + index_data_size
            
            if pos > length(data)
                return false
            end
        end
        
        return true
        
    catch e
        log_debug("Enhanced binary verification failed: $(e)", "ENHANCED_EXPORT")
        return false
    end
end

function create_fallback_enhanced_mesh()
    vertices = [Point3f0(0.0f0, 0.0f0, 0.0f0), Point3f0(0.1f0, 0.0f0, 0.0f0), Point3f0(0.0f0, 0.1f0, 0.0f0)]
    indices = [(1, 2, 3)]
    colors = [(1.0f0, 0.0f0, 0.0f0, 1.0f0), (1.0f0, 0.0f0, 0.0f0, 1.0f0), (1.0f0, 0.0f0, 0.0f0, 1.0f0)]
    return (vertices, indices, colors, "Fallback")
end


"""
Enhanced geometric pattern analysis with algorithm construction hints
Analyzes data structure to guide both visualization and algorithm building
"""
function analyze_geometric_patterns!(state::UnifiedMLState)
    log_debug("Analyzing geometric patterns in unified state", "ANALYSIS")
    
    df = state.raw_csv_data
    
    # Check if DataFrame is valid
    if size(df, 1) == 0 || size(df, 2) == 0
        log_debug("DataFrame is empty || invalid", "ANALYSIS")
        state.geometric_form = "point_cloud"
        state.geometric_patterns = Dict{String, Any}()
        return false
    end
    
    # Extract numerical columns only
    numeric_cols = names(df)[eltype.(eachcol(df)) .<: Number]
    if isempty(numeric_cols)
        log_debug("No numeric columns found in data", "ANALYSIS")
        state.geometric_form = "point_cloud"
        state.geometric_patterns = Dict{String, Any}()
        return false
    end
    
    try
        start_time = time()
        
        # Create numeric data matrix
        numeric_data = Matrix(df[:, numeric_cols])
        
        # Initialize patterns dictionary
        patterns = Dict{String, Any}()
        patterns["numeric_columns"] = numeric_cols
        patterns["original_column_count"] = size(df, 2)
        patterns["numeric_column_count"] = length(numeric_cols)
        
        # === DATA CLEANING & VALIDATION ===
        
        # Handle missing values
        missing_count = 0
        for i in 1:size(numeric_data, 2)
            col = numeric_data[:, i]
            missing_indices = ismissing.(col)
            if any(missing_indices)
                valid_vals = filter(!ismissing, col)
                if !isempty(valid_vals)
                    col_mean = mean(valid_vals)
                    numeric_data[missing_indices, i] .= col_mean
                    missing_count += sum(missing_indices)
                else
                    numeric_data[:, i] .= 0.0
                    missing_count += length(col)
                end
            end
        end
        patterns["missing_values_filled"] = missing_count
        
        # Handle NaN/Inf values
        invalid_count = 0
        if any(isnan, numeric_data) || any(isinf, numeric_data)
            log_debug("Data contains NaN || Inf values, cleaning...", "ANALYSIS")
            
            for i in 1:size(numeric_data, 2)
                col = numeric_data[:, i]
                valid_indices = .!isnan.(col) .&& .!isinf.(col)
                
                if any(valid_indices)
                    col_mean = mean(col[valid_indices])
                    invalid_indices = .!valid_indices
                    numeric_data[invalid_indices, i] .= col_mean
                    invalid_count += sum(invalid_indices)
                else
                    numeric_data[:, i] .= 0.0
                    invalid_count += length(col)
                end
            end
        end
        patterns["invalid_values_fixed"] = invalid_count
        
        # === BASIC STATISTICAL ANALYSIS ===
        
        n_rows, n_cols = size(numeric_data)
        patterns["dimensions"] = n_cols
        patterns["num_points"] = n_rows
        patterns["data_density"] = n_rows / (n_cols * 1000.0)  # Points per dimension per 1000
        
        # Statistical properties
        col_means = mean(numeric_data, dims=1)[:]
        col_stds = std(numeric_data, dims=1)[:]
        col_mins = minimum(numeric_data, dims=1)[:]
        col_maxs = maximum(numeric_data, dims=1)[:]
        col_ranges = col_maxs - col_mins
        
        patterns["col_means"] = col_means
        patterns["col_stds"] = col_stds
        patterns["col_mins"] = col_mins
        patterns["col_maxs"] = col_maxs
        patterns["col_ranges"] = col_ranges
        
        # Data spread analysis
        patterns["max_range"] = maximum(col_ranges)
        patterns["min_range"] = minimum(col_ranges)
        patterns["range_ratio"] = patterns["max_range"] / max(patterns["min_range"], 1e-10)
        patterns["coefficient_of_variation"] = mean(col_stds ./ max.(abs.(col_means), 1e-10))
        
        # === CORRELATION & STRUCTURE ANALYSIS ===
        
        if n_cols > 1
            try
                corr_matrix = cor(numeric_data)
                patterns["correlation_matrix"] = corr_matrix
                
                # Calculate correlation metrics
                upper_triangle_mask = triu(ones(Bool, n_cols, n_cols), 1)
                correlations = abs.(corr_matrix[upper_triangle_mask])
                
                patterns["avg_correlation"] = mean(correlations)
                patterns["max_correlation"] = maximum(correlations)
                patterns["min_correlation"] = minimum(correlations)
                patterns["correlation_std"] = std(correlations)
                
                # Structure classification
                patterns["is_structured"] = patterns["avg_correlation"] > 0.5
                patterns["is_highly_correlated"] = patterns["max_correlation"] > 0.8
                patterns["is_weakly_correlated"] = patterns["avg_correlation"] < 0.2
                
                # Algorithm hints based on correlation structure
                if patterns["avg_correlation"] > 0.7
                    patterns["algorithm_hint"] = "linear_separable"
                elseif patterns["max_correlation"] > 0.8
                    patterns["algorithm_hint"] = "feature_selection_needed"
                else
                    patterns["algorithm_hint"] = "nonlinear_required"
                end
                
            catch e
                log_debug("Correlation analysis failed: $(e)", "ANALYSIS")
                patterns["is_structured"] = false
                patterns["algorithm_hint"] = "unknown"
            end
        else
            patterns["is_structured"] = false
            patterns["algorithm_hint"] = "single_feature"
        end
        
        # === PRINCIPAL COMPONENT ANALYSIS ===
        
        if n_rows > 2 && n_cols > 1
            try
                # Standardize data for PCA
                standardized_data = (numeric_data .- col_means') ./ max.(col_stds', 1e-10)
                
                pca_model = fit(PCA, standardized_data', maxoutdim=min(3, n_cols))
                explained_var = principalvars(pca_model) ./ tvar(pca_model)
                
                patterns["pca_explained_var"] = explained_var
                patterns["pca_components"] = projection(pca_model)
                patterns["pca_loadings"] = loadings(pca_model)
                
                # Cumulative variance for dimensionality assessment
                cumulative_var = cumsum(explained_var)
                patterns["pca_cumulative_var"] = cumulative_var
                
                # Effective dimensionality
                effective_dim = findfirst(x -> x >= 0.9, cumulative_var)
                patterns["effective_dimensionality"] = effective_dim !== nothing ? effective_dim : n_cols
                
                # Primary structure classification for visualization
                if explained_var[1] > 0.8
                    patterns["primary_structure"] = "linear"
                    patterns["suggested_visualization"] = "curve"
                elseif length(explained_var) >= 2 && cumulative_var[2] > 0.85
                    patterns["primary_structure"] = "planar"
                    patterns["suggested_visualization"] = "surface"
                elseif length(explained_var) >= 3 && cumulative_var[3] > 0.90
                    patterns["primary_structure"] = "volumetric"
                    patterns["suggested_visualization"] = "structured_manifold"
                else
                    patterns["primary_structure"] = "complex"
                    patterns["suggested_visualization"] = "point_cloud"
                end
                
                # Algorithm construction hints from PCA
                if patterns["effective_dimensionality"] <= 2
                    patterns["svm_hint"] = "linear_kernel_suitable"
                    patterns["complexity_hint"] = "low"
                elseif patterns["effective_dimensionality"] <= 5
                    patterns["svm_hint"] = "rbf_kernel_recommended"
                    patterns["complexity_hint"] = "medium"
                else
                    patterns["svm_hint"] = "polynomial_or_custom_kernel"
                    patterns["complexity_hint"] = "high"
                end
                
            catch e
                log_debug("PCA analysis failed: $(e)", "ANALYSIS")
                patterns["primary_structure"] = "point_cloud"
                patterns["suggested_visualization"] = "point_cloud"
                patterns["svm_hint"] = "rbf_kernel_recommended"
            end
        else
            patterns["primary_structure"] = "insufficient_data"
            patterns["suggested_visualization"] = "point_cloud"
            patterns["svm_hint"] = "insufficient_data"
        end
        
        # === CLUSTERING ANALYSIS FOR LABEL GENERATION ===
        
        # Attempt to detect natural clusters in the data
        if n_rows >= 10 && n_cols >= 2
            try
                # Simple k-means clustering to suggest class labels
                # Use elbow method for k selection (simplified)
                max_k = min(10, n_rows ÷ 3)
                if max_k >= 2
                    # For now, use k=2 as default (binary classification)
                    # In a full implementation, you'd do proper cluster analysis
                    k = 2
                    
                    # Simple centroid-based clustering approximation
                    # (Full k-means would require additional dependencies)
                    data_center = mean(numeric_data, dims=1)[:]
                    distances_from_center = [norm(numeric_data[i, :] - data_center) for i in 1:n_rows]
                    median_distance = median(distances_from_center)
                    
                    # Create binary labels based on distance from center
                    suggested_labels = [dist > median_distance ? 2 : 1 for dist in distances_from_center]
                    patterns["suggested_labels"] = suggested_labels
                    patterns["suggested_num_classes"] = 2
                    patterns["clustering_method"] = "distance_based"
                    
                    # Class balance analysis
                    class_counts = [sum(suggested_labels .== i) for i in 1:2]
                    patterns["class_balance"] = minimum(class_counts) / maximum(class_counts)
                    patterns["is_balanced"] = patterns["class_balance"] > 0.3
                    
                else
                    patterns["suggested_labels"] = ones(Int, n_rows)
                    patterns["suggested_num_classes"] = 1
                    patterns["clustering_method"] = "insufficient_data"
                end
                
            catch e
                log_debug("Clustering analysis failed: $(e)", "ANALYSIS")
                patterns["suggested_labels"] = ones(Int, n_rows)
                patterns["suggested_num_classes"] = 1
                patterns["clustering_method"] = "failed"
            end
        else
            patterns["suggested_labels"] = ones(Int, n_rows)
            patterns["suggested_num_classes"] = 1
            patterns["clustering_method"] = "insufficient_data"
        end
        
        # === PERIODICITY & CIRCULAR STRUCTURE DETECTION ===
        
        patterns["circular_dimensions"] = Int[]
        patterns["has_circular_structure"] = false
        
        try
            for i in 1:min(3, n_cols)
                if n_rows > 10
                    # Check for circular/periodic patterns
                    sorted_indices = sortperm(numeric_data[:, i])
                    
                    # Sample points from start and end of sorted dimension
                    sample_size = min(5, n_rows ÷ 4)
                    start_indices = sorted_indices[1:sample_size]
                    end_indices = sorted_indices[end-sample_size+1:end]
                    
                    # Calculate distances between start and end points in all dimensions
                    start_points = numeric_data[start_indices, :]
                    end_points = numeric_data[end_indices, :]
                    
                    avg_distance = 0.0
                    for j in 1:sample_size
                        avg_distance += norm(start_points[j, :] - end_points[j, :])
                    end
                    avg_distance /= sample_size
                    
                    # Compare to typical data range
                    avg_range = mean(col_ranges)
                    
                    # If start and end points are closer than 20% of range, might be circular
                    if avg_distance < 0.2 * avg_range
                        push!(patterns["circular_dimensions"], i)
                        patterns["has_circular_structure"] = true
                        log_debug("Detected circular structure in dimension $i", "ANALYSIS")
                    end
                end
            end
        catch e
            log_debug("Circular pattern analysis failed: $(e)", "ANALYSIS")
        end
        
        # === DETERMINE OPTIMAL GEOMETRIC FORM ===
        
        geometric_form = determine_optimal_geometric_form(patterns)
        patterns["selected_geometric_form"] = geometric_form
        
        # Store results in state
        state.geometric_patterns = patterns
        state.geometric_form = geometric_form
        
        # Update labels with suggestions
        if haskey(patterns, "suggested_labels")
            state.labels = patterns["suggested_labels"]
            state.class_names = ["Class_$i" for i in 1:patterns["suggested_num_classes"]]
        end
        
        processing_time = (time() - start_time) * 1000
        log_performance("Geometric Analysis", processing_time, n_rows)
        log_debug("Geometric pattern analysis complete. Selected form: $(geometric_form)", "ANALYSIS")
        
        return true
        
    catch e
        log_error("Error in geometric pattern analysis", e)
        state.geometric_form = "point_cloud"
        state.geometric_patterns = Dict{String, Any}()
        return false
    end
end

"""
Determine optimal geometric form based on comprehensive pattern analysis
"""
function determine_optimal_geometric_form(patterns::Dict{String, Any})
    if isempty(patterns)
        return "point_cloud"
    end
    
    try
        # Priority 1: Circular/periodic structure
        if get(patterns, "has_circular_structure", false)
            circular_dims = get(patterns, "circular_dimensions", Int[])
            
            if length(circular_dims) >= 2
                # Multiple circular dimensions suggest torus
                if get(patterns, "is_structured", false)
                    return "torus"
                else
                    return "cylinder"
                end
            elseif length(circular_dims) == 1
                # Single circular dimension suggests sphere || cylinder
                primary_structure = get(patterns, "primary_structure", "unknown")
                if primary_structure == "planar"
                    return "cylinder"
                else
                    return "sphere"
                end
            end
        end
        
        # Priority 2: Primary structure from PCA
        primary_structure = get(patterns, "primary_structure", "unknown")
        suggested_viz = get(patterns, "suggested_visualization", "point_cloud")
        
        if primary_structure == "linear"
            return "curve"
        elseif primary_structure == "planar"
            # Check correlation strength for surface type
            avg_correlation = get(patterns, "avg_correlation", 0.0)
            if avg_correlation > 0.7
                return "smooth_surface"
            else
                return "plane"
            end
        elseif primary_structure == "volumetric"
            return "structured_manifold"
        else
            return suggested_viz
        end
        
    catch e
        log_debug("Error determining geometric form: $(e)", "ANALYSIS")
        return "point_cloud"
    end
end

# =====================================================
# DATA TO GEOMETRIC POINTS CONVERSION
# =====================================================

"""
Generate 3D multivector points from CSV data with unified state integration
This creates the 'sculptable substrate' for VR algorithm construction
"""
function generate_points_from_csv!(state::UnifiedMLState)
    log_debug("Generating 3D points from CSV data", "GENERATION")
    
    # Clear previous points
    state.curve_points = Multivector{3}[]
    
    csv_data = state.raw_csv_data
    geometric_form = state.geometric_form
    patterns = state.geometric_patterns
    
    if size(csv_data, 1) == 0 || size(csv_data, 2) == 0
        log_debug("Empty CSV data, creating fallback point", "GENERATION")
        state.curve_points = [safe_vector(Float64[0.0, 0.0, 0.0])]
        return false
    end
    
    try
        start_time = time()
        
        # Extract numerical columns
        numeric_cols = get(patterns, "numeric_columns", String[])
        if isempty(numeric_cols)
            log_debug("No numeric columns available", "GENERATION")
            state.curve_points = [safe_vector(Float64[0.0, 0.0, 0.0])]
            return false
        end
        
        # Limit data size for performance
        max_rows = min(MAX_VERTICES_PER_MESH, size(csv_data, 1))
        csv_subset = csv_data[1:max_rows, :]
        
        # Create numeric data matrix
        numeric_data = Matrix(csv_subset[:, numeric_cols])
        numeric_data = convert(Matrix{Float64}, numeric_data)
        
        # Data normalization and validation
        data_3d = prepare_3d_data(numeric_data, patterns)
        
        # Generate points based on geometric form
        points = generate_geometric_points(data_3d, geometric_form, size(numeric_data, 1))
        
        # Store results
        state.curve_points = points
        
        processing_time = (time() - start_time) * 1000
        log_performance("Point Generation", processing_time, length(points))
        log_debug("Generated $(length(points)) 3D points for visualization and sculpting", "GENERATION")
        
        return true
        
    catch e
        log_error("Error generating points from CSV", e)
        state.curve_points = [safe_vector(Float64[0.0, 0.0, 0.0])]
        return false
    end
end

"""
Prepare 3D data from higher-dimensional numeric data using PCA || direct mapping
"""
function prepare_3d_data(numeric_data::Matrix{Float64}, patterns::Dict{String, Any})
    n_rows, n_cols = size(numeric_data)
    
    # Normalize data to [-1, 1] range
    col_mins = minimum(numeric_data, dims=1)
    col_maxs = maximum(numeric_data, dims=1)
    col_ranges = col_maxs - col_mins
    
    # Avoid division by zero
    for i in 1:size(col_ranges, 2)
        if col_ranges[i] < 1e-10
            col_ranges[i] = 1.0
        end
    end
    
    normalized_data = 2.0 * (numeric_data .- col_mins) ./ col_ranges .- 1.0
    
    # Reduce to 3D if necessary
    if n_cols > 3
        # Use PCA from pattern analysis if available
        if haskey(patterns, "pca_components") && !isempty(patterns["pca_components"])
            try
                pca_comp = patterns["pca_components"]
                n_comp = min(3, size(pca_comp, 2))
                data_3d = normalized_data * pca_comp[:, 1:n_comp]
                
                # Pad if needed
                if n_comp < 3
                    data_3d = hcat(data_3d, zeros(n_rows, 3 - n_comp))
                end
            catch e
                log_debug("Error using PCA components: $(e)", "GENERATION")
                # Fallback to first 3 columns
                data_3d = normalized_data[:, 1:min(3, n_cols)]
                if n_cols < 3
                    data_3d = hcat(data_3d, zeros(n_rows, 3 - n_cols))
                end
            end
        else
            # Simple fallback - use first 3 columns
            data_3d = normalized_data[:, 1:min(3, n_cols)]
            if n_cols < 3
                data_3d = hcat(data_3d, zeros(n_rows, 3 - n_cols))
            end
        end
    else
        # If 3 || fewer columns, pad with zeros if needed
        if n_cols < 3
            data_3d = hcat(normalized_data, zeros(n_rows, 3 - n_cols))
        else
            data_3d = normalized_data[:, 1:3]
        end
    end
    
    # Final validation and cleaning
    if any(isnan, data_3d) || any(isinf, data_3d)
        log_debug("3D data contains invalid values, cleaning...", "GENERATION")
        data_3d = replace(data_3d, NaN => 0.0, Inf => 1.0, -Inf => -1.0)
    end
    
    return data_3d
end

println("✓ CSV Processing & Data Analysis Module Loaded")
println("  - Enhanced CSV processing with unified state integration")
println("  - Comprehensive geometric pattern analysis")
println("  - Algorithm construction hints and suggestions")
println("  - PCA-based dimensionality reduction")
println("  - Clustering and label suggestion")
println("Ready for Message 3: 3D Mesh Generation...")

# =====================================================
# UNIFIED VR-ML BACKEND - 3D Mesh Generation & Geometric Forms
# Message 3: Advanced mesh creation with sculptable data visualization
# =====================================================

# =====================================================
# GEOMETRIC POINT GENERATION FROM DATA
# =====================================================

"""
Generate geometric points based on the determined form with enhanced sculptability
Creates the base 'clay' that VR gestures will mold into algorithms
"""
function generate_geometric_points(data_3d::Matrix{Float64}, geometric_form::String, n_rows::Int)
    points = Vector{Multivector{3}}()
    
    log_debug("Generating $(geometric_form) points for $(n_rows) data points", "MESH")
    
    try
        if geometric_form == "point_cloud"
            # Direct 3D mapping - most sculptable form
            for i in 1:n_rows
                if i <= size(data_3d, 1) && size(data_3d, 2) >= 3
                    # Store original index in scalar component for gesture targeting
                    mv = safe_vector([data_3d[i, 1], data_3d[i, 2], data_3d[i, 3]])
                    push!(points, mv)
                end
            end
            
        elseif geometric_form == "curve"
            # Parametric curve - good for linear data
            sorted_indices = sortperm(data_3d[:, 1])
            
            for i in 1:n_rows
                if i <= length(sorted_indices)
                    idx = sorted_indices[i]
                    t = (i - 1) / max(1, n_rows - 1)  # Parameter from 0 to 1
                    
                    # Enhanced curve with data-driven curvature
                    x = data_3d[idx, 1]
                    y = data_3d[idx, 2] * (1 + 0.2 * sin(2π * t))  # Gentle sinusoidal variation
                    z = data_3d[idx, 3] * (1 + 0.2 * cos(3π * t))  # Different frequency for z
                    
                    # Store curve parameter in scalar for gesture interaction
                    mv = safe_vector([x, y, z])
                    push!(points, mv)
                end
            end
            
        elseif geometric_form == "plane"
    # Enhanced planar surface - visually appealing while mathematically accurate
    log_debug("Generating enhanced 3D plane for $(n_rows) data points", "MESH")
    
    for i in 1:n_rows
        if i <= size(data_3d, 1)
            x = data_3d[i, 1]
            y = data_3d[i, 2]
            
            # ENHANCED: Reduce flattening from 10% to 30% for more depth
            base_z = data_3d[i, 3] * 0.3  # Was 0.1, now 0.3 for better depth
            
            # ADD: Gentle surface curvature based on data variance
            # Calculate local data density/variance for surface ripples
            curvature_intensity = 0.05  # Subtle ripple effect
            curvature = curvature_intensity * sin(x * 4π) * cos(y * 4π)
            
            # ADD: Data-driven height variation for visual interest
            # Use the original z-component to create gentle elevation changes
            elevation_factor = 0.1
            elevation = elevation_factor * sin(x * 2π + y * 2π)
            
            # COMBINE: Base plane + curvature + elevation for beautiful 3D surface
            z = base_z + curvature + elevation
            
            # Store enhanced plane coordinates
            mv = safe_vector([x, y, z])
            push!(points, mv)
        end
    end
	    
        elseif geometric_form == "smooth_surface"
            # Smooth manifold - advanced sculptability
            for i in 1:n_rows
                if i <= size(data_3d, 1)
                    x = data_3d[i, 1]
                    y = data_3d[i, 2]
                    
                    # Create smooth surface with data-driven height
                    base_height = 0.3 * (x^2 + y^2) - 0.15  # Paraboloid base
                    data_variation = 0.3 * data_3d[i, 3]  # Data-driven variation
                    z = base_height + data_variation
                    
                    # Store surface curvature info for advanced gestures
                    curvature = 2 * sqrt(x^2 + y^2)  # Distance from center
                    mv = safe_vector([x, y, z])
                    push!(points, mv)
                end
            end
            
        elseif geometric_form == "sphere"
            # Spherical mapping - excellent for rotational gestures
            for i in 1:n_rows
                if i <= size(data_3d, 1)
                    # Map to spherical coordinates
                    longitude = π * data_3d[i, 1]  # -π to π
                    latitude = π/2 * data_3d[i, 2]  # -π/2 to π/2
                    
                    # Variable radius based on third dimension
                    base_radius = 0.8
                    radius_variation = 0.3 * data_3d[i, 3]
                    radius = base_radius + radius_variation
                    
                    # Convert to Cartesian coordinates
                    x = radius * cos(latitude) * cos(longitude)
                    y = radius * cos(latitude) * sin(longitude)
                    z = radius * sin(latitude)
                    
                    # Store spherical info for rotational gestures
                    mv = safe_vector([x, y, z])
                    push!(points, mv)
                end
            end
            
        elseif geometric_form == "cylinder"
            # Cylindrical mapping - good for wrapping gestures
            for i in 1:n_rows
                if i <= size(data_3d, 1)
                    # Map first component to angle around cylinder
                    angle = 2π * (data_3d[i, 1] + 1) / 2  # Map [-1,1] to [0,2π]
                    height = data_3d[i, 2]  # Direct height mapping
                    
                    # Variable radius for visual interest
                    base_radius = 0.6
                    radius_variation = 0.2 * data_3d[i, 3]
                    radius = base_radius + radius_variation
                    
                    x = radius * cos(angle)
                    y = radius * sin(angle)
                    z = height
                    
                    # Store cylindrical coordinates for wrapping gestures
                    mv = safe_vector([x, y, z])
                    push!(points, mv)
                end
            end
            
        elseif geometric_form == "torus"
            # Toroidal mapping - advanced topology for complex algorithms
            R = 0.6  # Major radius
            r = 0.25  # Minor radius
            
            for i in 1:n_rows
                if i <= size(data_3d, 1)
                    # Map to toroidal coordinates
                    u = 2π * (data_3d[i, 1] + 1) / 2  # Major angle
                    v = 2π * (data_3d[i, 2] + 1) / 2  # Minor angle
                    
                    # Variable minor radius based on data
                    r_variable = r * (1 + 0.3 * data_3d[i, 3])
                    
                    x = (R + r_variable * cos(v)) * cos(u)
                    y = (R + r_variable * cos(v)) * sin(u)
                    z = r_variable * sin(v)
                    
                    # Store toroidal parameters for complex gestures
                    mv = safe_vector([x, y, z])  # Combined parameter
                    push!(points, mv)
                end
            end
            
        elseif geometric_form == "structured_manifold"
            # Complex 3D manifold with data-driven topology
            for i in 1:n_rows
                if i <= size(data_3d, 1)
                    x = data_3d[i, 1]
                    y = data_3d[i, 2]
                    
                    # Create complex topology with multiple frequency components
                    freq_x = 2.0 + data_3d[i, 3]
                    freq_y = 2.0 - data_3d[i, 3]
                    
                    # Multi-frequency surface for rich sculptability
                    z_base = 0.3 * sin(freq_x * π * x) * cos(freq_y * π * y)
                    z_detail = 0.1 * sin(5 * π * x) * sin(5 * π * y)  # Fine detail
                    z = z_base + z_detail
                    
                    # Store complexity measure for adaptive gestures
                    complexity = abs(freq_x - freq_y)
                    mv = safe_vector([x, y, z])
                    push!(points, mv)
                end
            end
            
        else
            # Fallback to point cloud
            log_debug("Unknown geometric form '$(geometric_form)', using point_cloud", "MESH")
            return generate_geometric_points(data_3d, "point_cloud", n_rows)
        end
        
        # Ensure we don't exceed vertex limits
        if length(points) > MAX_VERTICES_PER_MESH
            log_debug("Limiting points from $(length(points)) to $(MAX_VERTICES_PER_MESH)", "MESH")
            points = points[1:MAX_VERTICES_PER_MESH]
        end
        
        # Ensure we have at least one point
        if isempty(points)
            points = [safe_vector(Float64[0.0, 0.0, 0.0, 0.0])]
        end
        
        return points
        
    catch e
        log_error("Error in geometric point generation", e)
        return [safe_vector(Float64[0.0, 0.0, 0.0, 0.0])]
    end
end

function assign_enhanced_plane_color(point::Multivector{N}, index::Int, total_points::Int, z_range::Tuple{Float64, Float64}) where N
    # Get height for color mapping
    z_value = length(point.components) > 3 ? point.components[4] : 0.0
    z_min, z_max = z_range
    
    # Normalize height to [0, 1] for color mapping
    height_factor = if z_max > z_min
        clamp((z_value - z_min) / (z_max - z_min), 0.0, 1.0)
    else
        0.5
    end
    
    # Create HEIGHT-BASED holographic gradient
    # Low areas: Deep blue-cyan
    # High areas: Bright cyan-white
    if height_factor <= 0.3
        # Deep areas: Rich blue-cyan
        r, g, b = 0.0, 0.6 + 0.2 * height_factor, 1.0
    elseif height_factor <= 0.7
        # Middle areas: Electric cyan
        t = (height_factor - 0.3) / 0.4
        r, g, b = 0.1 * t, 0.8 + 0.2 * t, 1.0
    else
        # High areas: Bright cyan-white
        t = (height_factor - 0.7) / 0.3
        r, g, b = 0.1 + 0.4 * t, 0.9 + 0.1 * t, 1.0
    end
    
    # Add holographic shimmer based on position
    shimmer = 0.1 * sin(index * 0.1) * cos(index * 0.07)
    r = clamp(r + shimmer, 0.0, 1.0)
    g = clamp(g + shimmer, 0.0, 1.0)
    b = clamp(b + shimmer, 0.0, 1.0)
    
    # Enhanced transparency for 3D depth effect
    base_alpha = 0.6f0 + 0.2f0 * Float32(height_factor)  # Higher areas more opaque
    alpha_variation = 0.1f0 * sin(index * 0.05)
    alpha = clamp(base_alpha + alpha_variation, 0.5f0, 0.9f0)
    
    return (Float32(r), Float32(g), Float32(b), alpha)
end

# =====================================================
# ADVANCED MESH CREATION FOR VR SCULPTING
# =====================================================

"""
Create complete sculptable meshes from points with enhanced VR interaction support
"""
function create_sculptable_mesh_from_points(points::Vector{Multivector{3}}, vis_mode::String, params::Dict{String, Any})
    # Use the enhanced version that provides old visual style + new algorithm capabilities
    return create_enhanced_sculptable_mesh_from_points(points, vis_mode, params)
end

function create_geometric_evolution_spheres(vertices::Vector{Point3f0}, points::Vector{Multivector{3}})
    all_vertices = Point3f0[]
    all_indices = NTuple{3, Int}[]
    all_colors = NTuple{4, Float32}[]
    
    sphere_radius = 0.04f0  # Slightly larger to show transformation
    resolution = 16  # Higher resolution for transformed data
    
    for (point_idx, center) in enumerate(vertices)
        base_vertex_index = length(all_vertices)
        
        # Extract transformation information from multivector
        source_point = point_idx <= length(points) ? points[point_idx] : safe_vector([0.0, 0.0, 0.0])
        
        # Calculate transformation intensity from multivector magnitude
        transformation_intensity = norm(source_point.components[5:end])  # Higher-order components
        
        # Create sphere with transformation-based variation
        for lat in 0:resolution
            theta = lat * π / resolution
            sin_theta = sin(theta)
            cos_theta = cos(theta)
            
            for lon in 0:resolution
                phi = lon * 2π / resolution
                sin_phi = sin(phi)
                cos_phi = cos(phi)
                
                # Vary radius based on transformation intensity
                actual_radius = sphere_radius * (1.0f0 + 0.3f0 * transformation_intensity)
                
                x = center[1] + actual_radius * sin_theta * cos_phi
                y = center[2] + actual_radius * sin_theta * sin_phi
                z = center[3] + actual_radius * cos_theta
                
                push!(all_vertices, Point3f0(x, y, z))
                
                # Color based on geometric transformation
                color = calculate_transformation_color(transformation_intensity, point_idx)
                push!(all_colors, color)
            end
        end
        
        # Generate triangulation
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
    
    return (
        vertices = all_vertices,
        indices = all_indices,
        colors = all_colors,
        metadata = Dict(
            "type" => "geometric_evolution_spheres",
            "transformation_applied" => true,
            "geometric_algorithm" => "active"
        )
    )
end

function calculate_transformation_color(transformation_intensity::Real, index::Int)
    # Base color on transformation intensity
    intensity = clamp(Float32(transformation_intensity), 0.0f0, 1.0f0)
    
    # Geometric transformation color scheme
    if intensity < 0.2f0
        # Low transformation - blue (original-like)
        return (0.2f0, 0.4f0, 1.0f0, 0.9f0)
    elseif intensity < 0.6f0
        # Medium transformation - green (algorithm active)
        return (0.2f0, 1.0f0, 0.4f0, 0.9f0)
    else
        # High transformation - golden (heavily transformed)
        return (1.0f0, 0.8f0, 0.2f0, 0.9f0)
    end
end

"""
Create enhanced sphere mesh with improved VR interaction
"""
function create_enhanced_sphere_mesh(center_points::Vector{Point3f0}, source_points::Vector{Multivector{3}})
    # REDIRECT to surface mesh instead of creating spheres  
    log_debug("Redirecting enhanced sphere creation to holographic surface", "HOLOGRAPHIC")
    return create_holographic_surface_mesh(center_points, source_points)
end

"""
Create sculptable surface mesh optimized for hyperplane cutting gestures
"""
function create_sculptable_surface_mesh(vertices::Vector{Point3f0}, source_points::Vector{Multivector{3}})
    if length(vertices) < 3
        return create_fallback_mesh_data()
    end
    
    log_debug("Creating sculptable surface mesh for $(length(vertices)) vertices", "MESH")
    
    try
        # Enhanced Delaunay-style triangulation for cutting
        indices = create_enhanced_triangulation(vertices)
        
        # Generate colors based on source data
        colors = NTuple{4, Float32}[]
        for (i, point) in enumerate(source_points)
            if i <= length(vertices)
                scalar_value = length(point.components) > 0 ? point.components[1] : 0.0
                color = calculate_data_driven_color(scalar_value, i, length(source_points))
                push!(colors, color)
            end
        end
        
        # Ensure we have colors for all vertices
        while length(colors) < length(vertices)
            push!(colors, (0.7f0, 0.7f0, 0.7f0, 1.0f0))
        end
        
        return (
            vertices = vertices,
            indices = indices,
            colors = colors,
            metadata = Dict(
                "type" => "sculptable_surface",
                "triangle_count" => length(indices),
                "cuttable" => true,
                "supports_hyperplane_gestures" => true
            )
        )
        
    catch e
        log_error("Error creating sculptable surface mesh", e)
        return create_fallback_mesh_data()
    end
end

"""
Create heatmap mesh with sculpting zones for advanced interaction
"""
function create_heatmap_mesh_with_zones(vertices::Vector{Point3f0}, source_points::Vector{Multivector{3}})
    log_debug("Creating heatmap mesh with sculpting zones", "MESH")
    
    # Extract scalar values for heat mapping
    scalar_values = Float64[]
    for point in source_points
        scalar_val = length(point.components) > 0 ? point.components[1] : 0.0
        push!(scalar_values, scalar_val)
    end
    
    # Normalize scalar values for consistent heat mapping
    if !isempty(scalar_values)
        min_val, max_val = extrema(scalar_values)
        if min_val != max_val
            scalar_values = (scalar_values .- min_val) ./ (max_val - min_val)
        else
            scalar_values = zeros(length(scalar_values))
        end
    end
    
    # Create triangulation
    indices = create_enhanced_triangulation(vertices)
    
    # Generate heat-mapped colors with zone indicators
    colors = NTuple{4, Float32}[]
    for (i, scalar_val) in enumerate(scalar_values)
        if i <= length(vertices)
            # Heat map with zone-based transparency
            heat_color = calculate_heatmap_color(scalar_val)
            
            # Create sculpting zones based on scalar value ranges
            if scalar_val < 0.3
                zone_color = (heat_color[1], heat_color[2], heat_color[3], 0.8f0)  # High opacity for low values
            elseif scalar_val > 0.7
                zone_color = (heat_color[1], heat_color[2], heat_color[3], 0.9f0)  # High opacity for high values
            else
                zone_color = (heat_color[1], heat_color[2], heat_color[3], 0.6f0)  # Medium opacity for middle values
            end
            
            push!(colors, zone_color)
        end
    end
    
    # Ensure we have colors for all vertices
    while length(colors) < length(vertices)
        push!(colors, (0.5f0, 0.5f0, 0.5f0, 0.7f0))
    end
    
    return (
        vertices = vertices,
        indices = indices,
        colors = colors,
        metadata = Dict(
            "type" => "heatmap_zones",
            "zone_count" => 3,
            "sculptable" => true,
            "supports_zone_gestures" => true,
            "scalar_range" => (minimum(scalar_values), maximum(scalar_values))
        )
    )
end

"""
Create clustered mesh for support vector selection
"""
function create_clustered_mesh(vertices::Vector{Point3f0}, source_points::Vector{Multivector{3}})
    log_debug("Creating clustered mesh for support vector selection", "MESH")
    
    # Simple clustering based on spatial proximity
    clusters = perform_spatial_clustering(vertices, 3)  # Max 3 clusters
    
    # Create sphere mesh with cluster-based coloring
    all_vertices = Point3f0[]
    all_indices = NTuple{3, Int}[]
    all_colors = NTuple{4, Float32}[]
    
    sphere_radius = 0.03f0
    resolution = 12
    
    # Define cluster colors
    cluster_colors = [
        (0.2f0, 0.6f0, 1.0f0, 0.8f0),  # Blue
        (1.0f0, 0.4f0, 0.2f0, 0.8f0),  # Orange
        (0.2f0, 1.0f0, 0.4f0, 0.8f0),  # Green
    ]
    
    for (point_idx, center) in enumerate(vertices)
        cluster_id = clusters[point_idx]
        cluster_color = cluster_colors[min(cluster_id, length(cluster_colors))]
        
        base_vertex_index = length(all_vertices)
        
        # Create sphere for this point
        for lat in 0:resolution
            theta = lat * π / resolution
            for lon in 0:resolution
                phi = lon * 2π / resolution
                
                x = center[1] + sphere_radius * sin(theta) * cos(phi)
                y = center[2] + sphere_radius * sin(theta) * sin(phi)
                z = center[3] + sphere_radius * cos(theta)
                
                push!(all_vertices, Point3f0(x, y, z))
                push!(all_colors, cluster_color)
            end
        end
        
        # Generate triangulation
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
    
    return (
        vertices = all_vertices,
        indices = all_indices,
        colors = all_colors,
        metadata = Dict(
            "type" => "clustered_mesh",
            "cluster_count" => maximum(clusters),
            "supports_selection_gestures" => true,
            "cluster_assignments" => clusters
        )
    )
end

# =====================================================
# MESH UTILITY FUNCTIONS
# =====================================================

"""
Enhanced triangulation with better connectivity for sculpting
"""
function create_enhanced_triangulation(vertices::Vector{Point3f0})
    indices = NTuple{3, Int}[]
    n_vertices = length(vertices)
    
    if n_vertices < 3
        return indices
    end
    
    try
        # For small datasets, use improved neighbor-based triangulation
        if n_vertices <= 100
            # Find triangulation based on proximity
            for i in 1:min(n_vertices-2, 50)  # Limit triangles for performance
                base_point = vertices[i]
                
                # Find closest neighbors
                distances = [(j, norm(vertices[j] - base_point)) for j in (i+1):n_vertices]
                sort!(distances, by=x->x[2])
                
                # Create triangles with nearby points
                for k in 1:min(3, length(distances)-1)
                    j1, _ = distances[k]
                    j2, _ = distances[k+1]
                    
                    if j1 <= n_vertices && j2 <= n_vertices
                        push!(indices, (i, j1, j2))
                    end
                end
            end
        else
            # For larger datasets, use simpler fan triangulation
            center_idx = n_vertices ÷ 2
            for i in 1:(n_vertices-1)
                if i != center_idx
                    next_i = i == n_vertices ? 1 : i + 1
                    if next_i != center_idx
                        push!(indices, (center_idx, i, next_i))
                    end
                end
            end
        end
        
    catch e
        log_debug("Enhanced triangulation failed, using fallback: $(e)", "MESH")
        # Fallback: simple triangle fan
        for i in 2:(n_vertices-1)
            push!(indices, (1, i, i+1))
        end
    end
    
    log_debug("Created enhanced triangulation: $(length(indices)) triangles", "MESH")
    return indices
end

"""
Perform spatial clustering for mesh organization
"""
function perform_spatial_clustering(vertices::Vector{Point3f0}, max_clusters::Int)
    n_points = length(vertices)
    
    if n_points <= max_clusters
        return collect(1:n_points)
    end
    
    # Simple k-means style clustering
    try
        # Initialize cluster centers
        cluster_centers = vertices[1:max_clusters]
        assignments = ones(Int, n_points)
        
        # Simple assignment based on distance
        for (i, vertex) in enumerate(vertices)
            best_cluster = 1
            best_distance = Inf
            
            for (j, center) in enumerate(cluster_centers)
                distance = norm(vertex - center)
                if distance < best_distance
                    best_distance = distance
                    best_cluster = j
                end
            end
            
            assignments[i] = best_cluster
        end
        
        return assignments
        
    catch e
        log_debug("Clustering failed: $(e)", "MESH")
        # Fallback: assign clusters based on index
        return [((i-1) % max_clusters) + 1 for i in 1:n_points]
    end
end

"""
Calculate data-driven color for enhanced visualization
"""
function calculate_data_driven_color(scalar_value::Float64, index::Int, total_points::Int)
    # Normalize scalar value
    normalized_value = isfinite(scalar_value) ? clamp(scalar_value, 0.0, 1.0) : 0.5
    
    # Create holographic effect with data-driven hue
    hue = normalized_value * 0.8  # Map to hue range
    saturation = 0.7 + 0.3 * sin(index * 0.1)  # Varying saturation
    brightness = 0.8 + 0.2 * cos(index * 0.07)  # Varying brightness
    
    # Add shimmer effect
    shimmer = 0.1 * sin(index * 0.05) * cos(index * 0.03)
    final_brightness = clamp(brightness + shimmer, 0.0, 1.0)
    
    # HSV to RGB conversion
    c = final_brightness * saturation
    x = c * (1 - abs((hue * 6) % 2 - 1))
    m = final_brightness - c
    
    r, g, b = if hue < 1/6
        c, x, 0
    elseif hue < 2/6
        x, c, 0
    elseif hue < 3/6
        0, c, x
    elseif hue < 4/6
        0, x, c
    elseif hue < 5/6
        x, 0, c
    else
        c, 0, x
    end
    
    # Add base RGB values and ensure valid range
    final_r = clamp(Float32(r + m), 0.0f0, 1.0f0)
    final_g = clamp(Float32(g + m), 0.0f0, 1.0f0)
    final_b = clamp(Float32(b + m), 0.0f0, 1.0f0)
    final_a = 0.8f0  # Semi-transparent for depth
    
    return (final_r, final_g, final_b, final_a)
end

"""
Calculate heatmap color based on scalar value
"""
function calculate_heatmap_color(scalar_value::Float64)
    # Clamp and normalize value
    value = clamp(scalar_value, 0.0, 1.0)
    
    # Create smooth heat map gradient: blue -> cyan -> green -> yellow -> red
    if value <= 0.25
        # Blue to cyan
        t = value * 4
        r, g, b = 0.0, t, 1.0
    elseif value <= 0.5
        # Cyan to green
        t = (value - 0.25) * 4
        r, g, b = 0.0, 1.0, 1.0 - t
    elseif value <= 0.75
        # Green to yellow
        t = (value - 0.5) * 4
        r, g, b = t, 1.0, 0.0
    else
        # Yellow to red
        t = (value - 0.75) * 4
        r, g, b = 1.0, 1.0 - t, 0.0
    end
    
    return (Float32(r), Float32(g), Float32(b), 0.8f0)
end

"""
Create fallback mesh data for error cases
"""
function create_fallback_mesh_data()
    vertices = [Point3f0(0.0f0, 0.0f0, 0.0f0), Point3f0(0.1f0, 0.0f0, 0.0f0), Point3f0(0.0f0, 0.1f0, 0.0f0)]
    indices = [(1, 2, 3)]
    colors = [(1.0f0, 0.0f0, 0.0f0, 1.0f0), (1.0f0, 0.0f0, 0.0f0, 1.0f0), (1.0f0, 0.0f0, 0.0f0, 1.0f0)]
    
    return (
        vertices = vertices,
        indices = indices,
        colors = colors,
        metadata = Dict("type" => "fallback", "error" => true)
    )
end

println("✓ 3D Mesh Generation & Geometric Forms Module Loaded")
println("  - Advanced geometric point generation with sculptability")
println("  - Enhanced sphere meshes for VR interaction")
println("  - Sculptable surface meshes for hyperplane cutting")
println("  - Heatmap zones and clustering support")
println("  - Data-driven coloring and visual feedback")
println("Ready for Message 4: VR Gesture Processing Core...")

# =====================================================
# UNIFIED VR-ML BACKEND - VR Gesture Processing Core
# Message 4: Advanced gesture recognition and data sculpting
# =====================================================

# =====================================================
# GESTURE VALIDATION AND PARSING
# =====================================================

"""
Validate and parse incoming VR gesture data with comprehensive error checking
"""
function parse_vr_gesture(gesture_data::Dict{String, Any})
    try
        # Extract required fields with validation
        gesture_id = get(gesture_data, "id", string(uuid4()))
        gesture_type = Symbol(get(gesture_data, "type", "unknown"))
        
        # Validate position (must be 3D coordinates)
        position_raw = get(gesture_data, "position", [0.0, 0.0, 0.0])
	if length(position_raw) < 3
    		log_debug("Invalid gesture position format: $(position_raw)", "GESTURE")
    		return nothing
	end
        
        # FIXED: Don't clamp VR coordinates to [-1000, 1000] - VR uses different scales
        position = [Float64(x) for x in position_raw[1:3]]
        
        # Validate orientation (quaternion [x,y,z,w])
        orientation_raw = get(gesture_data, "orientation", [0.0, 0.0, 0.0, 1.0])
	if length(orientation_raw) < 4
	    log_debug("Invalid gesture orientation format: $(orientation_raw)", "GESTURE")
            return nothing
        end
        orientation = [Float64(x) for x in orientation_raw[1:4]]
        
        # Normalize quaternion
        quat_magnitude = sqrt(sum(orientation.^2))
        if quat_magnitude > 0
            orientation = orientation ./ quat_magnitude
        else
            orientation = [0.0, 0.0, 0.0, 1.0]  # Default quaternion
        end
        
        # Validate magnitude and duration with more reasonable bounds
        magnitude = clamp(Float64(get(gesture_data, "magnitude", 1.0)), 0.0, 100.0)  # Increased max
        duration = clamp(Float64(get(gesture_data, "duration", 0.0)), 0.0, 30.0)
        
        # Parse metadata safely
        metadata = Dict{String, Any}()
        if haskey(gesture_data, "metadata") && isa(gesture_data["metadata"], Dict)
            for (key, value) in gesture_data["metadata"]
                metadata[string(key)] = string(value)
            end
        end
        
        # Create gesture object
        gesture = VRGesture(
            gesture_id,
            gesture_type,
            position,
            orientation,
            magnitude,
            duration,
            time(),
            metadata
        )
        
        log_debug("✅ Parsed VR gesture: $(gesture_type) at $(position) with magnitude $(magnitude)", "GESTURE")
        return gesture
        
    catch e
        log_error("Error parsing VR gesture", e)
        return nothing
    end
end

"""
Parse VR gesture from JSON3.Object - converts to Dict for compatibility
"""
function parse_vr_gesture(gesture_data::JSON3.Object)
    try
        # Convert JSON3.Object to Dict, handling Symbol keys
        gesture_dict = Dict{String, Any}()
        
        # Iterate through the JSON3.Object and convert keys to strings
        for (key, value) in gesture_data
            string_key = string(key)  # Convert Symbol to String
            gesture_dict[string_key] = value
        end
        
        return parse_vr_gesture(gesture_dict)
        
    catch e
        log_error("Error converting JSON3.Object to Dict", e)
        return nothing
    end
end

# =============================================================================
# DEBUGGING HELPER
# =============================================================================

"""
Debug function to test gesture processing with sample VR coordinates
"""
function test_gesture_processing()
    log_debug("=== TESTING GESTURE PROCESSING ===", "TEST")
    
    # Test with typical VR hand tracking coordinates
    test_positions = [
        [0.388173, 0.71722, 0.0666294],    # Actual failed coordinate from log
        [0.0700655, -0.24066, -0.102394],  # Another failed coordinate
        [0.471149, 1.48219, -0.729847],   # Third failed coordinate
        [0.0, 1.6, -0.5],                 # Typical head-relative position
        [-0.3, 1.4, -0.8],                # Left hand position
        [0.3, 1.4, -0.8]                  # Right hand position
    ]
    
    for (i, pos) in enumerate(test_positions)
        log_debug("Testing position $i: $pos", "TEST")
        
        # Test coordinate mapping if we have data
        if !isempty(ML_STATE.curve_points)
            mapped = map_vr_to_data_coordinates(pos, ML_STATE)
            log_debug("  Mapped to: $mapped", "TEST")
        else
            log_debug("  No data loaded for mapping test", "TEST")
        end
        
        # Test gesture validation
        test_gesture = VRGesture(
            "test_$i",
            :hyperplane_cut,
            pos,
            [0.0, 0.0, 0.0, 1.0],  # Default orientation
            1.0,                    # Default magnitude
            0.5,                    # Default duration
            time(),
            Dict{String, Any}()
        )
        
        is_valid = validate_gesture_context(test_gesture, ML_STATE)
        log_debug("  Validation result: $is_valid", "TEST")
        
        if !is_valid
            log_debug("  ❌ This coordinate would be rejected", "TEST")
        else
            log_debug("  ✅ This coordinate would be accepted", "TEST")
        end
    end
    
    log_debug("=== TEST COMPLETE ===", "TEST")
end


"""
Validate gesture against current data state and safety limits
"""
function validate_gesture_context(gesture::VRGesture, state::UnifiedMLState)
    # Check if we have data to work with
    if isempty(state.curve_points)
        log_debug("No data points available for gesture processing", "GESTURE")
        return false
    end
    
    # Check gesture history limits
    if length(state.gesture_history) >= MAX_GESTURE_HISTORY
        log_debug("Gesture history limit reached, removing oldest", "GESTURE")
        deleteat!(state.gesture_history, 1)
    end
    
    # Validate gesture type
    valid_types = [:hyperplane_cut, :hyperplane_move, :hyperplane_rotate, 
                   :margin_adjust, :support_vector_select, :kernel_shape, 
                   :data_sculpt, :region_select, :cluster_merge, :train_algorithm, :stop_training,
                   :svm_hyperplane, :support_vector_selection, :margin_adjustment, :kernel_adjustment]
    
    if !(Symbol(gesture.type) in valid_types)
        log_debug("Unknown gesture type: $(gesture.type)", "GESTURE")
        return false
    end
    
    # FIXED: Don't validate VR coordinates here - they'll be mapped automatically
    # VR coordinates are in world space (around user's head) and are perfectly valid
    # The coordinate mapping happens in map_vr_to_data_coordinates()
    
    # Basic sanity checks for obviously invalid data
    if any(isnan, gesture.position) || any(isinf, gesture.position)
        log_debug("Gesture position contains NaN or Inf values", "GESTURE")
        return false
    end
    
    if any(isnan, gesture.orientation) || any(isinf, gesture.orientation)
        log_debug("Gesture orientation contains NaN or Inf values", "GESTURE")
        return false
    end
    
    # Check reasonable VR coordinate bounds (much more generous)
    # VR coordinates can be anywhere in a room-scale area
    if any(abs.(gesture.position) .> 50.0)  # Very generous 50 meter bound
        log_debug("Gesture position extremely far from origin: $(gesture.position)", "GESTURE")
        return false
    end
    
    log_debug("✅ Gesture validated - VR coordinates $(gesture.position) will be auto-mapped", "GESTURE")
    
    return true
end


"""
Automatically map VR gesture coordinates to data coordinate space
"""
function map_vr_to_data_coordinates(vr_position::Vector{Float64}, state::UnifiedMLState)
    if isempty(state.curve_points)
        log_debug("No data points for coordinate mapping, using default", "COORDINATE_MAPPING")
        return [0.0, 0.0, 0.0]
    end
    
    try
        # Calculate data bounds
        data_bounds = calculate_data_bounds(state.curve_points)
        data_min = data_bounds["min"]
        data_max = data_bounds["max"]
        data_center = (data_min + data_max) / 2
        data_size = data_max - data_min
        
        # VR space assumptions (typical Quest coordinates)
        # User's head is usually around (0, 1.6, 0) in world space
        # Hand tracking gives coordinates relative to this
        vr_center = [0.0, 1.6, 0.0]  # Typical head height
        vr_interaction_volume = 1.0   # Typical arm reach
        
        # Map VR coordinates to data space
        # Normalize VR position relative to center
        normalized_vr = (vr_position - vr_center) / vr_interaction_volume
        
        # Scale to data space (use 80% of data range to stay inside bounds)
        scale_factor = 0.8
        mapped_position = data_center + (normalized_vr .* data_size * scale_factor)
        
        # Clamp to data bounds with small margin
        margin_factor = 0.05  # 5% margin
        margin = data_size * margin_factor
        
        final_position = [
            clamp(mapped_position[1], data_min[1] - margin[1], data_max[1] + margin[1]),
            clamp(mapped_position[2], data_min[2] - margin[2], data_max[2] + margin[2]),
            clamp(mapped_position[3], data_min[3] - margin[3], data_max[3] + margin[3])
        ]
        
        log_debug("✅ VR→Data mapping: $(vr_position) → $(final_position)", "COORDINATE_MAPPING")
        log_debug("   Data bounds: $(data_min) to $(data_max)", "COORDINATE_MAPPING")
        log_debug("   Data center: $(data_center)", "COORDINATE_MAPPING")
        
        return final_position
        
    catch e
        log_error("Error in coordinate mapping", e)
        log_debug("Using fallback mapping for VR position $(vr_position)", "COORDINATE_MAPPING")
        
        # Fallback: simple scaling
        return vr_position * 0.5  # Just scale down VR coordinates
    end
end

"""
Calculate spatial bounds of current data points
"""
function calculate_data_bounds(curve_points::Vector{Multivector{3}})
    if isempty(curve_points)
        return Dict("min" => [0.0, 0.0, 0.0], "max" => [1.0, 1.0, 1.0])
    end
    
    # Extract 3D coordinates from multivectors
    coords = []
    for point in curve_points
        if length(point.components) >= 4
            # Multivector components: [scalar, x, y, z, ...]
            push!(coords, [point.components[2], point.components[3], point.components[4]])
        end
    end
    
    if isempty(coords)
        return Dict("min" => [0.0, 0.0, 0.0], "max" => [1.0, 1.0, 1.0])
    end
    
    # Initialize bounds with first point
    data_min = copy(coords[1])
    data_max = copy(coords[1])
    
    # Find actual bounds
    for coord in coords
        for i in 1:min(length(coord), 3)  # Only use first 3 dimensions
            data_min[i] = min(data_min[i], coord[i])
            data_max[i] = max(data_max[i], coord[i])
        end
    end
    
    # Ensure we have 3D bounds
    while length(data_min) < 3
        push!(data_min, 0.0)
        push!(data_max, 1.0)
    end
    
    return Dict("min" => data_min[1:3], "max" => data_max[1:3])
end

# =====================================================
# MAIN GESTURE DISPATCHER
# =====================================================

"""
Main gesture processing dispatcher - routes gestures to appropriate handlers
"""
function process_gesture!(state::UnifiedMLState, gesture::VRGesture)
    log_debug("Processing gesture: $(gesture.type) at $(gesture.position)", "GESTURE")
    
    # Validate gesture context
    if !validate_gesture_context(gesture, state)
        log_debug("Gesture failed validation", "GESTURE")
        return false
    end
    
    # AUTOMATIC COORDINATE MAPPING - NOW WORKS CORRECTLY
    original_position = gesture.position
    mapped_position = map_vr_to_data_coordinates(original_position, state)
    
    # Create new gesture with mapped coordinates
    mapped_gesture = VRGesture(
        gesture.id,
        gesture.type,
        mapped_position,
        gesture.orientation,
        gesture.magnitude,
        gesture.duration,
        gesture.timestamp,
        merge(gesture.metadata, Dict("original_vr_position" => string(original_position)))
    )
    
    log_debug("✅ Mapped VR coordinates $(original_position) → $(mapped_position)", "GESTURE")
    
    # Add to gesture history
    push!(state.gesture_history, mapped_gesture)
    state.last_updated = time()
    
    # Track processing time
    start_time = time()
    success = false
    
    try
        # Route to appropriate processor based on gesture type
        if Symbol(mapped_gesture.type) == :hyperplane_cut || Symbol(mapped_gesture.type) == :svm_hyperplane
            success = process_hyperplane_cut_gesture!(state, mapped_gesture)
        elseif Symbol(mapped_gesture.type) == :hyperplane_move
            success = process_hyperplane_move_gesture!(state, mapped_gesture)
        elseif Symbol(mapped_gesture.type) == :hyperplane_rotate
            success = process_hyperplane_rotate_gesture!(state, mapped_gesture)
        elseif Symbol(mapped_gesture.type) == :margin_adjust || Symbol(mapped_gesture.type) == :margin_adjustment
            success = process_margin_adjust_gesture!(state, mapped_gesture)
        elseif Symbol(mapped_gesture.type) == :support_vector_select || Symbol(mapped_gesture.type) == :support_vector_selection
            success = process_support_vector_select_gesture!(state, mapped_gesture)
        elseif Symbol(mapped_gesture.type) == :kernel_shape || Symbol(mapped_gesture.type) == :kernel_adjustment
            success = process_kernel_shape_gesture!(state, mapped_gesture)
        elseif Symbol(mapped_gesture.type) == :data_sculpt
            success = process_data_sculpt_gesture!(state, mapped_gesture)
        elseif Symbol(mapped_gesture.type) == :region_select
            success = process_region_select_gesture!(state, mapped_gesture)
        elseif Symbol(mapped_gesture.type) == :cluster_merge
            success = process_cluster_merge_gesture!(state, mapped_gesture)
        elseif Symbol(mapped_gesture.type) == :train_algorithm
            success = process_training_gesture!(state, mapped_gesture)
        elseif Symbol(mapped_gesture.type) == :stop_training
            success = process_stop_training_gesture!(state, mapped_gesture)
        else
            log_debug("Unknown gesture type: $(mapped_gesture.type)", "GESTURE")
            success = false
        end
        
        # Update visualization if gesture was successful
        if success
            log_debug("✅ Gesture processed successfully, updating visualization", "GESTURE")
            update_combined_visualization!(state)
            
            # Regenerate algorithm code if this was an algorithm gesture
            algorithm_gestures = [:hyperplane_cut, :hyperplane_move, :hyperplane_rotate, 
                                :margin_adjust, :support_vector_select, :kernel_shape,
                                :svm_hyperplane, :support_vector_selection, :margin_adjustment, :kernel_adjustment]
            if Symbol(mapped_gesture.type) in algorithm_gestures
                regenerate_algorithm_code!(state)
            end
        else
            log_debug("❌ Gesture processing failed", "GESTURE")
        end
        
        processing_time = (time() - start_time) * 1000
        log_performance("Gesture Processing", processing_time)
        
        return success
        
    catch e
        log_error("Error processing gesture $(mapped_gesture.type)", e)
        return false
    end
end

# =====================================================
# DATA SCULPTING GESTURES
# =====================================================

"""
Process data sculpting gesture - modifies the underlying data visualization
"""
function process_data_sculpt_gesture!(state::UnifiedMLState, gesture::VRGesture)
    log_debug("Processing geometric data sculpting - direct manifold manipulation", "GEOMETRIC")
    
    if isempty(state.curve_points)
        return false
    end
    
    try
        sculpt_type = get(gesture.metadata, "sculpt_type", "geometric_flow")
        
        # Create sculpting transformation multivector
        sculpting_mv = gesture_to_multivector(gesture)
        influence_radius = gesture.magnitude * 0.25
        
        transformed_points = copy(state.curve_points)
        
        for (i, point) in enumerate(state.curve_points)
            point_pos = [point.components[2], point.components[3], point.components[4]]
            distance = point_distance(point_pos, gesture.position)
            
            if distance <= influence_radius
                try
                    if sculpt_type == "geometric_flow"
                        # Apply geometric flow transformation
                        influence = max(0.0, 1.0 - distance / influence_radius)
                        flow_strength = gesture.magnitude * 0.1 * influence
                        
                        # Create flow vector toward/away from gesture
                        direction = normalize(point_pos - gesture.position)
                        flow_vector = vector(flow_strength * direction)
                        
                        # Add geometric flow to point
                        flowed_point = point + flow_vector
                        transformed_points[i] = flowed_point
                        
                    elseif sculpt_type == "geometric_twist"
                        # Apply geometric rotation around gesture axis
                        twist_rotor = sculpting_mv
                        rotor_reverse = reverse(twist_rotor)
                        
                        # Rotor action with falloff
                        influence = max(0.0, 1.0 - distance / influence_radius)
                        
                        if influence > 0.1
                            twisted = geometric_product(
                                geometric_product(twist_rotor, point),
                                rotor_reverse
                            )
                            
                            # Blend based on influence
                            final_components = (1 - influence) * point.components + 
                                             influence * twisted.components
                            
                            transformed_points[i] = Multivector(3, final_components)
                        end
                    end
                    
                catch e
                    log_debug("Sculpting transformation failed for point $i", "GEOMETRIC")
                end
            end
        end
        
        # Update the data points - DIRECT GEOMETRIC SCULPTING APPLIED
        state.curve_points = transformed_points
        
        # Regenerate meshes from sculpted data
        regenerate_data_meshes!(state)
        
        log_debug("Geometric sculpting applied: $(sculpt_type)", "GEOMETRIC")
        return true
        
    catch e
        log_error("Error in geometric data sculpting", e)
        return false
    end
end

"""
Apply push sculpting - move points away from gesture position
"""
function apply_push_sculpting!(state::UnifiedMLState, affected_points::Vector{Int}, gesture::VRGesture)
    push_strength = gesture.magnitude * 0.1
    
    for i in affected_points
        if i <= length(state.curve_points)
            point = state.curve_points[i]
            if length(point.components) >= 4
                # Get current position
                current_pos = [point.components[2], point.components[3], point.components[4]]
                
                # Calculate push direction (away from gesture)
                direction = current_pos - gesture.position
                distance = norm(direction)
                
                if distance > 1e-6  # Avoid division by zero
                    direction = direction / distance
                    
                    # Apply push with falloff based on distance
                    influence = max(0.0, 1.0 - distance / (gesture.magnitude * 0.2))
                    push_vector = direction * push_strength * influence
                    
                    # Update point position
                    new_pos = current_pos + push_vector
                    state.curve_points[i] = safe_vector([point.components[1], new_pos[1], new_pos[2], new_pos[3]])
                end
            end
        end
    end
end

"""
Apply pull sculpting - move points toward gesture position
"""
function apply_pull_sculpting!(state::UnifiedMLState, affected_points::Vector{Int}, gesture::VRGesture)
    pull_strength = gesture.magnitude * 0.1
    
    for i in affected_points
        if i <= length(state.curve_points)
            point = state.curve_points[i]
            if length(point.components) >= 4
                # Get current position
                current_pos = [point.components[2], point.components[3], point.components[4]]
                
                # Calculate pull direction (toward gesture)
                direction = gesture.position - current_pos
                distance = norm(direction)
                
                if distance > 1e-6
                    direction = direction / distance
                    
                    # Apply pull with falloff
                    influence = max(0.0, 1.0 - distance / (gesture.magnitude * 0.2))
                    pull_vector = direction * pull_strength * influence
                    
                    # Update point position
                    new_pos = current_pos + pull_vector
                    state.curve_points[i] = safe_vector([point.components[1], new_pos[1], new_pos[2], new_pos[3]])
                end
            end
        end
    end
end

"""
Apply smooth sculpting - average positions for smoothing effect
"""
function apply_smooth_sculpting!(state::UnifiedMLState, affected_points::Vector{Int}, gesture::VRGesture)
    smooth_strength = gesture.magnitude * 0.3
    
    if length(affected_points) < 2
        return
    end
    
    # Calculate average position of affected points
    avg_pos = [0.0, 0.0, 0.0]
    valid_count = 0
    
    for i in affected_points
        if i <= length(state.curve_points)
            point = state.curve_points[i]
            if length(point.components) >= 4
                avg_pos += [point.components[2], point.components[3], point.components[4]]
                valid_count += 1
            end
        end
    end
    
    if valid_count > 0
        avg_pos = avg_pos / valid_count
        
        # Move each point toward the average
        for i in affected_points
            if i <= length(state.curve_points)
                point = state.curve_points[i]
                if length(point.components) >= 4
                    current_pos = [point.components[2], point.components[3], point.components[4]]
                    
                    # Blend toward average
                    new_pos = current_pos + smooth_strength * (avg_pos - current_pos)
                    state.curve_points[i] = safe_vector([point.components[1], new_pos[1], new_pos[2], new_pos[3]])
                end
            end
        end
    end
end

"""
Apply twist sculpting - rotate points around gesture axis
"""
function apply_twist_sculpting!(state::UnifiedMLState, affected_points::Vector{Int}, gesture::VRGesture)
    twist_angle = gesture.magnitude * 0.5  # Twist strength
    
    # Extract twist axis from gesture orientation
    quat = SVector{4}(gesture.orientation)
    rotation_matrix = rotation_from_quaternion(quat)
    twist_axis = rotation_matrix.matrix[:, 3]  # Z-axis of gesture
    
    for i in affected_points
        if i <= length(state.curve_points)
            point = state.curve_points[i]
            if length(point.components) >= 4
                current_pos = [point.components[2], point.components[3], point.components[4]]
                
                # Vector from gesture position to point
                rel_pos = current_pos - gesture.position
                distance = norm(rel_pos)
                
                if distance > 1e-6
                    # Calculate rotation around twist axis
                    # Use Rodrigues' rotation formula
                    cos_angle = cos(twist_angle)
                    sin_angle = sin(twist_angle)
                    
                    rotated_rel_pos = rel_pos * cos_angle + 
                                    cross(twist_axis, rel_pos) * sin_angle + 
                                    twist_axis * dot(twist_axis, rel_pos) * (1 - cos_angle)
                    
                    # Apply influence falloff
                    influence = max(0.0, 1.0 - distance / (gesture.magnitude * 0.2))
                    final_rel_pos = rel_pos + influence * (rotated_rel_pos - rel_pos)
                    
                    # Update point position
                    new_pos = gesture.position + final_rel_pos
                    state.curve_points[i] = safe_vector([point.components[1], new_pos[1], new_pos[2], new_pos[3]])
                end
            end
        end
    end
end

# =====================================================
# REGION SELECTION GESTURES
# =====================================================

"""
Process region selection gesture - selects multiple points for batch operations
"""
function process_region_select_gesture!(state::UnifiedMLState, gesture::VRGesture)
    log_debug("Processing region selection gesture", "REGION")
    
    selection_type = get(gesture.metadata, "selection_type", "sphere")
    selection_radius = gesture.magnitude * 0.3
    
    selected_indices = Int[]
    
    try
        if selection_type == "sphere"
            # Spherical selection
            for (i, point) in enumerate(state.curve_points)
                if length(point.components) >= 4
                    point_pos = [point.components[2], point.components[3], point.components[4]]
                    distance = point_distance(point_pos, gesture.position)
                    
                    if distance <= selection_radius
                        push!(selected_indices, i)
                    end
                end
            end
            
        elseif selection_type == "box"
            # Box selection based on gesture orientation
            quat = SVector{4}(gesture.orientation)
            rotation_matrix = rotation_from_quaternion(quat)
            
            # Define box dimensions
            box_size = [gesture.magnitude * 0.2, gesture.magnitude * 0.2, gesture.magnitude * 0.1]
            
            for (i, point) in enumerate(state.curve_points)
                if length(point.components) >= 4
                    point_pos = [point.components[2], point.components[3], point.components[4]]
                    
                    # Transform to gesture local coordinates
                    rel_pos = point_pos - gesture.position
                    local_pos = rotation_matrix.matrix' * rel_pos
                    
                    # Check if within box bounds
                    if all(abs.(local_pos) .<= box_size)
                        push!(selected_indices, i)
                    end
                end
            end
            
        else
            log_debug("Unknown selection type: $(selection_type)", "REGION")
            return false
        end
        
        # Store selection in metadata for future operations
        if !haskey(state.csv_metadata, "selections")
            state.csv_metadata["selections"] = Dict{String, Vector{Int}}()
        end
        
        selection_id = "selection_$(length(state.csv_metadata["selections"]) + 1)"
        state.csv_metadata["selections"][selection_id] = selected_indices
        
        log_debug("Selected $(length(selected_indices)) points in region $(selection_id)", "REGION")
        
        # Update visualization to highlight selected region
        update_selection_visualization!(state, selected_indices)
        
        return true
        
    catch e
        log_error("Error in region selection", e)
        return false
    end
end

# =====================================================
# UTILITY FUNCTIONS FOR GESTURE PROCESSING
# =====================================================

"""
Regenerate data meshes after sculpting operations
"""
function regenerate_data_meshes!(state::UnifiedMLState)
    log_debug("Regenerating data meshes after sculpting", "MESH")
    
    try
        # Clear existing data meshes
        state.data_meshes = Dict{String, Any}[]
        
        # Recreate meshes from modified points
        if !isempty(state.curve_points)
            # Determine current visualization mode
            vis_mode = get(state.csv_metadata, "visualization_mode", "points")
            params = get(state.csv_metadata, "visualization_params", Dict{String, Any}())
            
            # Create new sculptable mesh
            mesh_data = create_sculptable_mesh_from_points(state.curve_points, vis_mode, params)
            
            # Store as data mesh
            data_mesh = Dict{String, Any}(
                "vertices" => [collect(v) for v in mesh_data.vertices],
                "indices" => collect(mesh_data.indices),
                "colors" => collect(mesh_data.colors),
                "metadata" => mesh_data.metadata,
                "label" => "Sculpted_Data",
                "type" => "data_visualization"
            )
            
            push!(state.data_meshes, data_mesh)
        end
        
    catch e
        log_error("Error regenerating data meshes", e)
    end
end

"""
Update selection visualization to highlight selected regions
"""
function update_selection_visualization!(state::UnifiedMLState, selected_indices::Vector{Int})
    log_debug("Updating selection visualization for $(length(selected_indices)) points", "VISUALIZATION")
    
    try
        # Create selection mesh for highlighted points
        if !isempty(selected_indices)
            selected_points = [state.curve_points[i] for i in selected_indices if i <= length(state.curve_points)]
            
            if !isempty(selected_points)
                # Create highlighted mesh
                selected_vertices = [multivector_to_point(p) for p in selected_points]
                
                # Create selection mesh with bright highlight color
                selection_mesh_data = create_enhanced_sphere_mesh(selected_vertices, selected_points)
                
                # Override colors for highlight
                highlight_color = (1.0f0, 1.0f0, 0.0f0, 1.0f0)  # Bright yellow
                highlight_colors = [highlight_color for _ in selection_mesh_data.colors]
                
                selection_mesh = Dict{String, Any}(
                    "vertices" => [collect(v) for v in selection_mesh_data.vertices],
                    "indices" => collect(selection_mesh_data.indices),
                    "colors" => highlight_colors,
                    "metadata" => Dict("type" => "selection_highlight", "selected_count" => length(selected_indices)),
                    "label" => "Selected_Region",
                    "type" => "selection_visualization"
                )
                
                # Add || update selection mesh in data meshes
                # Remove existing selection meshes first
                filter!(mesh -> get(mesh["metadata"], "type", "") != "selection_highlight", state.data_meshes)
                push!(state.data_meshes, selection_mesh)
            end
        end
        
    catch e
        log_error("Error updating selection visualization", e)
    end
end

"""
Update combined visualization after gesture processing
"""
function update_combined_visualization!(state::UnifiedMLState)
    log_debug("Updating combined visualization", "VISUALIZATION")
    
    try
        # Clear existing combined meshes
        state.combined_meshes = Dict{String, Any}[]
        
        # Add data meshes
        if state.visualization_mode in ["data_only", "combined"]
            for mesh in state.data_meshes
                push!(state.combined_meshes, mesh)
            end
        end
        
        # Add algorithm meshes
        if state.visualization_mode in ["algorithm_only", "combined"]
            for mesh in state.algorithm_meshes
                push!(state.combined_meshes, mesh)
            end
        end
        
        log_debug("Combined visualization updated: $(length(state.combined_meshes)) total meshes", "VISUALIZATION")
        
    catch e
        log_error("Error updating combined visualization", e)
    end
end

println("✓ VR Gesture Processing Core Module Loaded")
println("  - Comprehensive gesture validation and parsing")
println("  - Data sculpting with push/pull/smooth/twist operations")
println("  - Region selection with sphere and box modes")
println("  - Real-time mesh regeneration after sculpting")
println("  - Selection highlighting and visualization updates")
println("Ready for Message 5: Algorithm Construction Gestures...")

"""
Convert VR gesture to geometric algebra multivector
"""
function gesture_to_multivector(gesture::VRGesture)
    try
        log_debug("Creating cutting bivector from gesture: pos=$(gesture.position), orient=$(gesture.orientation), mag=$(gesture.magnitude)", "GEOMETRIC")
        
        # Instead of using SO3/rotor conversion, create a bivector directly from gesture data
        # This will give us actual geometric transformations
        
        components = zeros(8)
        
        # Extract meaningful direction from gesture orientation
        quat = gesture.orientation
        x, y, z, w = quat[1], quat[2], quat[3], quat[4]
        
        # Normalize quaternion
        norm_q = sqrt(x*x + y*y + z*z + w*w)
        if norm_q > 1e-10
            x, y, z, w = x/norm_q, y/norm_q, z/norm_q, w/norm_q
        else
            # If quaternion is degenerate, use gesture position to create direction
            pos_norm = norm(gesture.position)
            if pos_norm > 1e-10
                dir = normalize(gesture.position)
                x, y, z = dir[1], dir[2], dir[3]
                w = 0.0
            else
                x, y, z, w = 0.0, 0.0, 1.0, 0.0  # Default to z-direction
            end
        end
        
        # Scale factor for meaningful transformations
        scale = gesture.magnitude * 0.2  # Reasonable scale for cutting operations
        
        # Create bivector components that will actually cause transformations
        # Bivectors in 3D GA: e12, e23, e31 (indices 6, 7, 8)
        
        # Map quaternion components to bivector components
        # This creates a bivector that represents the cutting plane orientation
        components[6] = z * scale  # e12 component (rotation around z-axis)
        components[7] = x * scale  # e23 component (rotation around x-axis)  
        components[8] = y * scale  # e31 component (rotation around y-axis)
        
        # Add small scalar component to ensure well-defined multivector
        components[1] = 1.0
        
        bivector = Multivector(3, components)
        
        log_debug("Created bivector: scalar=$(components[1]), e12=$(components[6]), e23=$(components[7]), e31=$(components[8])", "GEOMETRIC")
        
        # Verify the bivector will cause meaningful transformations
        bivector_magnitude = sqrt(components[6]^2 + components[7]^2 + components[8]^2)
        if bivector_magnitude < 1e-6
            log_debug("Bivector magnitude too small, enhancing for visibility", "GEOMETRIC")
            # Ensure minimum transformation strength
            min_scale = 0.1
            components[6] = min_scale * (abs(z) > 1e-6 ? sign(z) : 1.0)
            bivector = Multivector(3, components)
        end
        
        return bivector
        
    catch e
        log_error("Error creating cutting bivector", e)
        # Fallback: create a simple bivector that will cause some transformation
        components = zeros(8)
        components[1] = 1.0
        components[6] = 0.1  # e12 component - will cause rotation around z-axis
        return Multivector(3, components)
    end
end

function apply_proper_geometric_reflection(point::Multivector{3}, cutting_bivector::Multivector{3}, 
                                         reflection_strength::Float64)
    try
        log_debug("Applying reflection with bivector: $(cutting_bivector.components[6:8])", "GEOMETRIC")
        
        # Extract bivector part for transformation
        bivector_part = cutting_bivector.components[6:8]  # e12, e23, e31 components
        bivector_norm = sqrt(sum(bivector_part.^2))
        
        if bivector_norm < 1e-10
            log_debug("Bivector too small for meaningful reflection", "GEOMETRIC")
            return point
        end
        
        # Create a more direct geometric transformation
        # Extract point position
        if length(point.components) < 4
            return point
        end
        
        point_pos = [point.components[2], point.components[3], point.components[4]]
        
        # Use bivector to define reflection plane normal
        # In 3D, bivector dual gives plane normal
        plane_normal = normalize([
            cutting_bivector.components[7],  # e23 -> x normal
            cutting_bivector.components[8],  # e31 -> y normal  
            cutting_bivector.components[6]   # e12 -> z normal
        ])
        
        log_debug("Reflection plane normal: $(plane_normal)", "GEOMETRIC")
        
        # Apply reflection: p' = p - 2(p·n)n where n is the plane normal
        dot_product = dot(point_pos, plane_normal)
        reflection_vector = 2 * dot_product * plane_normal
        reflected_pos = point_pos - reflection_strength * reflection_vector
        
        # Create transformed multivector
        new_components = copy(point.components)
        new_components[2] = reflected_pos[1]  # x
        new_components[3] = reflected_pos[2]  # y
        new_components[4] = reflected_pos[3]  # z
        
        transformed = Multivector(3, new_components)
        
        # Log the transformation for debugging
        transformation_magnitude = norm(reflected_pos - point_pos)
        log_debug("Transformation magnitude: $(transformation_magnitude)", "GEOMETRIC")
        
        if transformation_magnitude > 1e-6
            log_debug("Meaningful transformation applied!", "GEOMETRIC")
        else
            log_debug("Transformation too small", "GEOMETRIC")
        end
        
        return transformed
        
    catch e
        log_debug("Geometric reflection failed: $e", "GEOMETRIC")
        return point
    end
end

# =====================================================
# UNIFIED VR-ML BACKEND - Algorithm Construction Gestures
# Message 5: Hyperplane cutting, support vectors, and algorithm building
# =====================================================

# =====================================================
# HYPERPLANE CUTTING GESTURES
# =====================================================

"""
Process hyperplane cutting gesture - creates decision boundaries by slicing through data
"""
function process_hyperplane_cut_gesture!(state::UnifiedMLState, gesture::VRGesture)
    log_debug("Processing advanced geometric hyperplane cut with proper GA", "GEOMETRIC")
    
    if isempty(state.curve_points)
        return false
    end
    
    try
        # Convert gesture to cutting bivector using PROPER geometric algebra
        cutting_bivector = gesture_to_multivector(gesture)
        
        # Log the bivector for debugging
        log_debug("Cutting bivector components: $(cutting_bivector.components)", "GEOMETRIC")
        
        # Apply geometric reflection to all data points
        transformed_points = Multivector{3}[]
        reflection_strength = clamp(gesture.magnitude * 0.1, 0.01, 0.5)  # Controlled strength
        
        successful_transformations = 0
        
        for (i, point) in enumerate(state.curve_points)
            # Apply proper geometric reflection using advanced math
            transformed_point = apply_proper_geometric_reflection(point, cutting_bivector, reflection_strength)
            
            # Check if transformation was meaningful
            diff_norm = norm(transformed_point.components - point.components)
            if diff_norm > 1e-8
                successful_transformations += 1
                log_debug("Point $i transformed successfully (diff: $diff_norm)", "GEOMETRIC")
            else
                log_debug("Point $i: minimal transformation", "GEOMETRIC")
            end
            
            push!(transformed_points, transformed_point)
        end
        
        # Update the data points - THE MANIFOLD HAS EVOLVED using proper GA
        state.curve_points = transformed_points
        
        # Extract hyperplane normal from bivector using dual relationship
        # In 3D GA: bivector B corresponds to normal n via Hodge dual
        normal = if norm(cutting_bivector.components[6:8]) > 1e-10
            normalize([cutting_bivector.components[7],   # e23 → x
                      cutting_bivector.components[8],   # e31 → y  
                      cutting_bivector.components[6]])  # e12 → z
        else
            [0.0, 0.0, 1.0]  # Default normal
        end
        
        # Create hyperplane record with proper geometric information
        hyperplane = Dict{String, Any}(
            "id" => gesture.id,
            "cutting_bivector" => cutting_bivector,
            "normal" => normal,
            "position" => gesture.position,
            "offset" => -dot(normal, gesture.position),
            "geometric_type" => "rotor_reflection",
            "reflection_strength" => reflection_strength,
            "successful_transformations" => successful_transformations,
            "total_points" => length(transformed_points),
            "thickness" => 0.05
        )
        
        push!(state.hyperplanes, hyperplane)
        
        # Regenerate meshes from transformed data
        regenerate_data_meshes!(state)
        
        log_debug("Advanced GA hyperplane cut applied: $successful_transformations/$(length(transformed_points)) points transformed", "GEOMETRIC")
        return true
        
    catch e
        log_error("Error in advanced geometric hyperplane cutting", e)
        return false
    end
end

"""
Analyze how well a hyperplane separates the data points
"""
function analyze_hyperplane_separation(state::UnifiedMLState, hyperplane::Dict{String, Any})
    analysis = Dict{String, Any}()
    
    try
        plane_normal = hyperplane["normal"]
        plane_position = hyperplane["position"]
        
        # Classify each data point relative to the hyperplane
        positive_side = Int[]
        negative_side = Int[]
        on_plane = Int[]
        
        tolerance = get(hyperplane, "thickness", 0.05) / 2
        
        for (i, point) in enumerate(state.curve_points)
            if length(point.components) >= 4
                point_pos = [point.components[2], point.components[3], point.components[4]]
                
                # Calculate signed distance to plane
                signed_distance = dot(plane_normal, point_pos - plane_position)
                
                if abs(signed_distance) <= tolerance
                    push!(on_plane, i)
                elseif signed_distance > 0
                    push!(positive_side, i)
                else
                    push!(negative_side, i)
                end
            end
        end
        
        # Calculate separation metrics
        total_points = length(state.curve_points)
        analysis["positive_count"] = length(positive_side)
        analysis["negative_count"] = length(negative_side)
        analysis["on_plane_count"] = length(on_plane)
        analysis["positive_ratio"] = length(positive_side) / total_points
        analysis["negative_ratio"] = length(negative_side) / total_points
        
        # Calculate separation quality score
        balance = min(length(positive_side), length(negative_side)) / max(length(positive_side), length(negative_side), 1)
        clarity = (length(positive_side) + length(negative_side)) / total_points
        analysis["separation_score"] = balance * clarity
        
        # Assess quality categories
        if analysis["separation_score"] > 0.8
            analysis["quality"] = "excellent"
        elseif analysis["separation_score"] > 0.6
            analysis["quality"] = "good"
        elseif analysis["separation_score"] > 0.4
            analysis["quality"] = "fair"
        else
            analysis["quality"] = "poor"
        end
        
        # Store point classifications for future use
        analysis["positive_indices"] = positive_side
        analysis["negative_indices"] = negative_side
        analysis["on_plane_indices"] = on_plane
        
        return analysis
        
    catch e
        log_error("Error analyzing hyperplane separation", e)
        return Dict("separation_score" => 0.0, "quality" => "error")
    end
end

"""
Generate visual mesh for a hyperplane
"""
function generate_hyperplane_mesh(hyperplane::Dict{String, Any})
    try
        normal = hyperplane["normal"]
        position = hyperplane["position"]
        thickness = get(hyperplane, "thickness", 0.05)
        
        # Create coordinate system for the plane
        n = normalize(normal)
        
        # Find two orthogonal vectors to the normal
        if abs(n[1]) < 0.9
            u = normalize(cross(n, [1.0, 0.0, 0.0]))
        else
            u = normalize(cross(n, [0.0, 1.0, 0.0]))
        end
        v = normalize(cross(n, u))
        
        # Create plane mesh
        plane_size = 2.0  # Size of visual plane
        grid_resolution = 15  # Higher resolution for smooth cutting visualization
        
        vertices = Vector{Vector{Float64}}()
        indices = UInt16[]
        
        # Generate vertices for both sides of the thick plane
        for side in [-1, 1]
            offset_position = position + side * (thickness / 2) * n
            
            for i in -grid_resolution:grid_resolution
                for j in -grid_resolution:grid_resolution
                    local_u = (i / grid_resolution) * plane_size
                    local_v = (j / grid_resolution) * plane_size
                    
                    world_pos = offset_position + local_u * u + local_v * v
                    push!(vertices, [world_pos[1], world_pos[2], world_pos[3]])
                end
            end
        end
        
        # Generate indices for triangulation
        points_per_side = (2 * grid_resolution + 1)^2
        
        for side in 0:1
            base_offset = side * points_per_side
            
            for i in 0:(2*grid_resolution-1)
                for j in 0:(2*grid_resolution-1)
                    # Calculate vertex indices for this quad
                    v1 = base_offset + i * (2*grid_resolution + 1) + j
                    v2 = base_offset + (i + 1) * (2*grid_resolution + 1) + j
                    v3 = base_offset + i * (2*grid_resolution + 1) + (j + 1)
                    v4 = base_offset + (i + 1) * (2*grid_resolution + 1) + (j + 1)
                    
                    # Two triangles per quad
                    push!(indices, v1)
                    push!(indices, v2)
                    push!(indices, v3)
                    
                    push!(indices, v2)
                    push!(indices, v4)
                    push!(indices, v3)
                end
            end
        end
        
        # Create semi-transparent cutting plane color
        plane_color = [0.2, 0.8, 1.0, 0.4]  # Cyan with transparency
        
        # Add glow effect based on separation quality
        if haskey(hyperplane, "separation_quality")
            quality_score = hyperplane["separation_quality"]["separation_score"]
            # Better separation = more intense glow
            plane_color[4] = 0.3 + 0.4 * quality_score  # Alpha based on quality
        end
        
        mesh = Dict{String, Any}(
            "vertices" => vertices,
            "indices" => indices,
            "color" => plane_color,
            "label" => "Hyperplane_$(hyperplane["id"])",
            "metadata" => Dict{String, Any}(
                "type" => "hyperplane",
                "gesture_id" => hyperplane["id"],
                "normal" => normal,
                "position" => position,
                "thickness" => thickness,
                "separation_quality" => get(hyperplane, "separation_quality", Dict()),
                "cuttable" => true,
                "algorithm_component" => true
            ),
            "type" => "algorithm_visualization"
        )
        
        return mesh
        
    catch e
        log_error("Error generating hyperplane mesh", e)
        return create_error_algorithm_mesh("hyperplane")
    end
end

# =====================================================
# HYPERPLANE MANIPULATION GESTURES
# =====================================================

"""
Process hyperplane movement gesture - translates existing hyperplane
"""
function process_hyperplane_move_gesture!(state::UnifiedMLState, gesture::VRGesture)
    log_debug("Processing hyperplane move gesture", "ALGORITHM")
    
    if isempty(state.hyperplanes)
        log_debug("No hyperplanes available to move", "ALGORITHM")
        return false
    end
    
    try
        # Find closest hyperplane to gesture position
        target_hyperplane_idx = find_closest_hyperplane(state, gesture.position)
        
        if target_hyperplane_idx === nothing
            log_debug("No hyperplane found within range", "ALGORITHM")
            return false
        end
        
        # Get movement vector from gesture metadata || use position directly
        if haskey(gesture.metadata, "movement_vector")
            movement_str = gesture.metadata["movement_vector"]
            # Parse movement vector (format: "x,y,z")
            movement_components = [parse(Float64, x) for x in split(movement_str, ",")]
            movement_vector = movement_components[1:min(3, length(movement_components))]
        else
            # Use gesture position as new hyperplane position
            old_position = state.hyperplanes[target_hyperplane_idx]["position"]
            movement_vector = gesture.position - old_position
        end
        
        # Apply movement with magnitude scaling
        scaled_movement = movement_vector * gesture.magnitude * 0.1
        
        # Update hyperplane position
        old_position = state.hyperplanes[target_hyperplane_idx]["position"]
        new_position = old_position + scaled_movement
        state.hyperplanes[target_hyperplane_idx]["position"] = new_position
        
        # Recalculate plane offset
        normal = state.hyperplanes[target_hyperplane_idx]["normal"]
        state.hyperplanes[target_hyperplane_idx]["offset"] = -dot(normal, new_position)
        
        # Re-analyze separation with new position
        separation_analysis = analyze_hyperplane_separation(state, state.hyperplanes[target_hyperplane_idx])
        state.hyperplanes[target_hyperplane_idx]["separation_quality"] = separation_analysis
        
        # Regenerate visual mesh
        updated_mesh = generate_hyperplane_mesh(state.hyperplanes[target_hyperplane_idx])
        
        # Replace old mesh
        hyperplane_id = state.hyperplanes[target_hyperplane_idx]["id"]
        filter!(mesh -> get(mesh["metadata"], "gesture_id", "") != hyperplane_id, state.algorithm_meshes)
        push!(state.algorithm_meshes, updated_mesh)
        
        # Update decision boundary
        update_decision_boundary_visualization!(state)
        
        log_debug("Moved hyperplane $(hyperplane_id) by $(scaled_movement)", "ALGORITHM")
        log_debug("New separation quality: $(separation_analysis["separation_score"])", "ALGORITHM")
        
        return true
        
    catch e
        log_error("Error processing hyperplane move gesture", e)
        return false
    end
end

"""
Process hyperplane rotation gesture - rotates existing hyperplane
"""
function process_hyperplane_rotate_gesture!(state::UnifiedMLState, gesture::VRGesture)
    log_debug("Processing hyperplane rotate gesture", "ALGORITHM")
    
    if isempty(state.hyperplanes)
        log_debug("No hyperplanes available to rotate", "ALGORITHM")
        return false
    end
    
    try
        # Find closest hyperplane
        target_hyperplane_idx = find_closest_hyperplane(state, gesture.position)
        
        if target_hyperplane_idx === nothing
            return false
        end
        
        # Get rotation from gesture orientation
        quat = SVector{4}(gesture.orientation)
        rotation_matrix = rotation_from_quaternion(quat)
        
        # Apply rotation to hyperplane normal
        old_normal = state.hyperplanes[target_hyperplane_idx]["normal"]
        
        # Create incremental rotation based on gesture magnitude
        rotation_angle = gesture.magnitude * 0.2  # Scale rotation
        
        # Use gesture orientation as rotation axis (|| default to Y-axis)
        if haskey(gesture.metadata, "rotation_axis")
            axis_str = gesture.metadata["rotation_axis"]
            axis_components = [parse(Float64, x) for x in split(axis_str, ",")]
            rotation_axis = normalize(axis_components[1:min(3, length(axis_components))])
        else
            rotation_axis = rotation_matrix.matrix[:, 2]  # Y-axis of gesture
        end
        
        # Apply incremental rotation using Rodrigues' formula
        cos_angle = cos(rotation_angle)
        sin_angle = sin(rotation_angle)
        
        new_normal = old_normal * cos_angle + 
                    cross(rotation_axis, old_normal) * sin_angle + 
                    rotation_axis * dot(rotation_axis, old_normal) * (1 - cos_angle)
        
        new_normal = normalize(new_normal)
        
        # Update hyperplane
        state.hyperplanes[target_hyperplane_idx]["normal"] = new_normal
        position = state.hyperplanes[target_hyperplane_idx]["position"]
        state.hyperplanes[target_hyperplane_idx]["offset"] = -dot(new_normal, position)
        
        # Update rotation matrix
        state.hyperplanes[target_hyperplane_idx]["rotation_matrix"] = rotation_matrix.matrix
        
        # Re-analyze separation
        separation_analysis = analyze_hyperplane_separation(state, state.hyperplanes[target_hyperplane_idx])
        state.hyperplanes[target_hyperplane_idx]["separation_quality"] = separation_analysis
        
        # Regenerate visual mesh
        updated_mesh = generate_hyperplane_mesh(state.hyperplanes[target_hyperplane_idx])
        
        # Replace old mesh
        hyperplane_id = state.hyperplanes[target_hyperplane_idx]["id"]
        filter!(mesh -> get(mesh["metadata"], "gesture_id", "") != hyperplane_id, state.algorithm_meshes)
        push!(state.algorithm_meshes, updated_mesh)
        
        # Update decision boundary
        update_decision_boundary_visualization!(state)
        
        log_debug("Rotated hyperplane $(hyperplane_id) to normal: $(new_normal)", "ALGORITHM")
        log_debug("New separation quality: $(separation_analysis["separation_score"])", "ALGORITHM")
        
        return true
        
    catch e
        log_error("Error processing hyperplane rotate gesture", e)
        return false
    end
end

# =====================================================
# SUPPORT VECTOR SELECTION GESTURES
# =====================================================

"""
Process support vector selection gesture - identifies critical data points for SVM
"""
function process_support_vector_select_gesture!(state::UnifiedMLState, gesture::VRGesture)
    log_debug("Processing support vector selection gesture", "GEOMETRIC")
    
    if isempty(state.curve_points)
        log_debug("No data points available for support vector selection", "GEOMETRIC")
        return false
    end
    
    try
        # Find closest point to gesture (now with generous range)
        closest_idx = find_closest_data_point(state, gesture.position)
        
        if closest_idx === nothing
            log_debug("Still no data point found, using first point as fallback", "GEOMETRIC")
            closest_idx = 1
        end
        
        log_debug("Selected data point $closest_idx as support vector", "GEOMETRIC")
        
        # Add to support vectors if not already present
        if !(closest_idx in state.support_vectors)
            push!(state.support_vectors, closest_idx)
            log_debug("Added point $closest_idx to support vectors", "GEOMETRIC")
        else
            log_debug("Point $closest_idx already in support vectors", "GEOMETRIC")
        end
        
        # Apply emphasis transformation - make it visible
        emphasis_strength = gesture.magnitude * 0.05  # Reduced for stability
        
        selected_point = state.curve_points[closest_idx]
        if length(selected_point.components) >= 4
            # Apply a small, visible transformation to show selection
            new_components = copy(selected_point.components)
            
            # Small emphasis movement - move slightly toward gesture position
            current_pos = [selected_point.components[2], selected_point.components[3], selected_point.components[4]]
            direction = normalize(gesture.position - current_pos)
            emphasis_offset = direction * emphasis_strength
            
            new_components[2] += emphasis_offset[1]
            new_components[3] += emphasis_offset[2] 
            new_components[4] += emphasis_offset[3]
            
            state.curve_points[closest_idx] = Multivector(3, new_components)
            
            log_debug("Applied emphasis transformation to point $closest_idx", "GEOMETRIC")
        end
        
        # Regenerate meshes to show the change
        regenerate_data_meshes!(state)
        
        log_debug("Support vector selection completed: point $closest_idx emphasized", "GEOMETRIC")
        return true
        
    catch e
        log_error("Error in support vector selection", e)
        return false
    end
end

"""
Generate visual mesh for support vector highlighting
"""
function generate_support_vector_mesh(point_position::Vector{Float64}, index::Int)
    try
        vertices = Vector{Vector{Float64}}()
        indices = UInt16[]
        
        # Create enhanced sphere for support vector
        sphere_radius = 0.06  # Larger than normal data points
        resolution = 16  # High resolution for importance
        
        # Generate sphere with pulsing effect
        for i in 0:resolution
            theta = i * π / resolution
            sin_theta = sin(theta)
            cos_theta = cos(theta)
            
            for j in 0:(2*resolution)
                phi = j * 2π / (2*resolution)
                sin_phi = sin(phi)
                cos_phi = cos(phi)
                
                # Add slight pulsing variation
                pulse_factor = 1.0 + 0.1 * sin(time() * 3 + index)  # Time-based pulsing
                actual_radius = sphere_radius * pulse_factor
                
                x = point_position[1] + actual_radius * sin_theta * cos_phi
                y = point_position[2] + actual_radius * sin_theta * sin_phi
                z = point_position[3] + actual_radius * cos_theta
                
                push!(vertices, [x, y, z])
            end
        end
        
        # Generate indices
        for i in 0:(resolution-1)
            for j in 0:(2*resolution-1)
                v1 = i * (2*resolution + 1) + j
                v2 = (i + 1) * (2*resolution + 1) + j
                v3 = i * (2*resolution + 1) + (j + 1) % (2*resolution + 1)
                v4 = (i + 1) * (2*resolution + 1) + (j + 1) % (2*resolution + 1)
                
                # Two triangles per quad
                push!(indices, v1)
                push!(indices, v2)
                push!(indices, v3)
                
                push!(indices, v2)
                push!(indices, v4)
                push!(indices, v3)
            end
        end
        
        # Bright magenta color for high visibility
        support_vector_color = [1.0, 0.2, 1.0, 0.9]  # Bright magenta
        
        mesh = Dict{String, Any}(
            "vertices" => vertices,
            "indices" => indices,
            "color" => support_vector_color,
            "label" => "Support_Vector_$index",
            "metadata" => Dict{String, Any}(
                "type" => "support_vector",
                "point_index" => index,
                "position" => point_position,
                "importance" => "critical",
                "algorithm_component" => true,
                "pulsing" => true
            ),
            "type" => "algorithm_visualization"
        )
        
        return mesh
        
    catch e
        log_error("Error generating support vector mesh", e)
        return create_error_algorithm_mesh("support_vector")
    end
end

# =====================================================
# MARGIN ADJUSTMENT GESTURES
# =====================================================

"""
Process margin adjustment gesture - modifies SVM decision boundary margins
"""
function process_margin_adjust_gesture!(state::UnifiedMLState, gesture::VRGesture)
    log_debug("Processing margin adjustment gesture with visual feedback", "ALGORITHM")
    
    # Check if we have hyperplanes, if not create a default one
    if isempty(state.hyperplanes)
        log_debug("No hyperplanes available, creating default hyperplane for margin adjustment", "ALGORITHM")
        
        # Create a default hyperplane at the gesture position
        default_hyperplane = Dict{String, Any}(
            "id" => "default_margin_plane",
            "normal" => [1.0, 0.0, 0.0],  # YZ plane
            "position" => gesture.position,
            "offset" => -dot([1.0, 0.0, 0.0], gesture.position),
            "geometric_type" => "margin_reference",
            "thickness" => 0.05,
            "margin_scale" => 1.0
        )
        
        push!(state.hyperplanes, default_hyperplane)
        log_debug("Created default hyperplane for margin adjustment", "ALGORITHM")
    end
    
    try
        # Determine margin scale from gesture magnitude
        margin_scale = clamp(gesture.magnitude, 0.1, 5.0)
        
        # Find hyperplane closest to gesture position
        target_hyperplane_idx = find_closest_hyperplane(state, gesture.position)
        
        if target_hyperplane_idx === nothing
            # Use the first hyperplane as fallback
            target_hyperplane_idx = 1
        end
        
        # Update margin scale for the target hyperplane
        state.hyperplanes[target_hyperplane_idx]["margin_scale"] = margin_scale
        
        # Store global margin value
        if isempty(state.margins)
            push!(state.margins, margin_scale)
        else
            state.margins[end] = margin_scale
        end
        
        log_debug("Adjusted margin for hyperplane $(target_hyperplane_idx) to scale: $(margin_scale)", "ALGORITHM")
        
        return true
        
    catch e
        log_error("Error processing margin adjustment", e)
        return false
    end
end



"""
Generate visual representation of SVM margins
"""
function generate_margin_visualization(hyperplane::Dict{String, Any}, margin_scale::Float64)
    meshes = []
    
    try
        normal = normalize(hyperplane["normal"])
        position = hyperplane["position"]
        
        # Create two parallel planes for margin boundaries
        margin_distance = margin_scale * 0.08  # Scale for visualization
        
        # Generate both positive and negative margin planes
        for (side, color_base, label_suffix) in [(1, [1.0, 0.8, 0.2], "positive"), (-1, [1.0, 0.6, 0.1], "negative")]
            margin_position = position + side * margin_distance * normal
            
            # Create margin plane mesh
            margin_mesh_data = Dict{String, Any}(
                "normal" => normal,
                "offset" => -dot(normal, margin_position),
                "position" => margin_position,
                "id" => hyperplane["id"] * "_margin_$(side)",
                "thickness" => 0.02  # Thinner than main hyperplane
            )
            
            margin_mesh = generate_hyperplane_mesh(margin_mesh_data)
            
            # Update color and transparency for margin visualization
            margin_alpha = 0.25  # More transparent than main hyperplane
            margin_color = [color_base[1], color_base[2], color_base[3], margin_alpha]
            margin_mesh["color"] = margin_color
            
            # Update label and metadata
            margin_mesh["label"] = "Margin_$(hyperplane["id"])_$(label_suffix)"
            margin_mesh["metadata"]["type"] = "margin"
            margin_mesh["metadata"]["margin_side"] = side
            margin_mesh["metadata"]["margin_scale"] = margin_scale
            margin_mesh["metadata"]["parent_hyperplane"] = hyperplane["id"]
            margin_mesh["metadata"]["algorithm_component"] = true
            
            push!(meshes, margin_mesh)
        end
        
        return meshes
        
    catch e
        log_error("Error generating margin visualization", e)
        return [create_error_algorithm_mesh("margin")]
    end
end

# =====================================================
# UTILITY FUNCTIONS FOR ALGORITHM CONSTRUCTION
# =====================================================

"""
Find the hyperplane closest to a given position
"""
function find_closest_hyperplane(state::UnifiedMLState, position::Vector{Float64})
    if isempty(state.hyperplanes)
        return nothing
    end
    
    closest_idx = 1
    min_distance = Inf
    
    for (i, hyperplane) in enumerate(state.hyperplanes)
        hyperplane_pos = hyperplane["position"]
        distance = point_distance(hyperplane_pos, position)
        
        if distance < min_distance
            min_distance = distance
            closest_idx = i
        end
    end
    
    # Only return if within reasonable range
    if min_distance <= 1.0  # Reasonable interaction distance
        return closest_idx
    else
        return nothing
    end
end

"""
Find the data point closest to a given position
"""
function find_closest_data_point(state::UnifiedMLState, position::Vector{Float64})
    if isempty(state.curve_points)
        log_debug("No curve points available for selection", "GEOMETRIC")
        return nothing
    end
    
    closest_idx = 1
    min_distance = Inf
    
    log_debug("Looking for closest point to position: $position", "GEOMETRIC")
    
    try
        for (i, point) in enumerate(state.curve_points)
            if length(point.components) >= 4
                # Extract point position (indices 2,3,4 are x,y,z in multivector)
                point_pos = [point.components[2], point.components[3], point.components[4]]
                distance = norm(point_pos - position)
                
                log_debug("Point $i at $point_pos, distance: $distance", "GEOMETRIC")
                
                if distance < min_distance
                    min_distance = distance
                    closest_idx = i
                end
            end
        end
        
        # MUCH more generous selection range for VR gestures
        max_selection_distance = 10.0  # Very generous range
        if min_distance <= max_selection_distance
            log_debug("Found closest point $closest_idx at distance $min_distance", "GEOMETRIC")
            return closest_idx
        else
            log_debug("No point within range $max_selection_distance. Closest was $min_distance away.", "GEOMETRIC")
            # Return the closest point anyway for VR usability
            log_debug("Returning closest point $closest_idx anyway for VR usability", "GEOMETRIC")
            return closest_idx
        end
        
    catch e
        log_error("Error finding closest data point", e)
        return 1  # Fallback to first point
    end
end


"""
Update decision boundary visualization based on current hyperplanes
"""
function update_decision_boundary_visualization!(state::UnifiedMLState)
    log_debug("Updating decision boundary visualization", "ALGORITHM")
    
    try
        # Remove existing decision boundary meshes
        filter!(mesh -> get(mesh["metadata"], "type", "") != "decision_boundary", state.algorithm_meshes)
        
        if isempty(state.hyperplanes)
            return
        end
        
        # For now, use the most recent hyperplane as primary decision boundary
        # In a full implementation, this would compute the intersection/combination
        primary_hyperplane = state.hyperplanes[end]
        
        # Create decision boundary mesh
        decision_boundary_data = Dict{String, Any}(
            "normal" => primary_hyperplane["normal"],
            "position" => primary_hyperplane["position"],
            "offset" => primary_hyperplane["offset"],
            "id" => "decision_boundary",
            "thickness" => 0.03
        )
        
        decision_mesh = generate_hyperplane_mesh(decision_boundary_data)
        
        # Update color for decision boundary (green with transparency)
        decision_mesh["color"] = [0.2, 1.0, 0.2, 0.6]  # Bright green
        decision_mesh["label"] = "Decision_Boundary"
        decision_mesh["metadata"]["type"] = "decision_boundary"
        decision_mesh["metadata"]["algorithm_component"] = true
        
        # Add glow effect based on overall algorithm quality
        if !isempty(state.support_vectors) && !isempty(state.margins)
            decision_mesh["metadata"]["confidence"] = "high"
            decision_mesh["color"][4] = 0.7  # More opaque for high confidence
        end
        
        push!(state.algorithm_meshes, decision_mesh)
        
    catch e
        log_error("Error updating decision boundary visualization", e)
    end
end

"""
Create error mesh for algorithm components
"""
function create_error_algorithm_mesh(component_type::String)
    return Dict{String, Any}(
        "vertices" => [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]],
        "indices" => [0, 1, 2],
        "color" => [1.0, 0.0, 0.0, 1.0],
        "label" => "Error_$(component_type)",
        "metadata" => Dict{String, Any}(
            "type" => "error",
            "component_type" => component_type,
            "algorithm_component" => true
        ),
        "type" => "algorithm_visualization"
    )
end

# =====================================================
# KERNEL SHAPING GESTURES
# =====================================================

"""
Process kernel shaping gesture - adjusts SVM kernel parameters through circular motions
"""
function process_kernel_shape_gesture!(state::UnifiedMLState, gesture::VRGesture)
    log_debug("Processing kernel shaping gesture with visual feedback", "ALGORITHM")
    
    try
        # Extract kernel parameters from gesture
        kernel_type = get(gesture.metadata, "kernel_type", "rbf")
        circular_radius = gesture.magnitude
        gesture_speed = get(gesture.metadata, "speed", "1.0")
        speed_factor = parse(Float64, gesture_speed)
        
        # FIXED: Don't store kernel_type as Float64, use Any dictionary
        if !haskey(state.csv_metadata, "kernel_params_full")
            state.csv_metadata["kernel_params_full"] = Dict{String, Any}()
        end
        
        # Update kernel parameters based on gesture properties
        if kernel_type == "rbf"
            # RBF kernel: gamma parameter inversely related to circular radius
            gamma = 1.0 / max(circular_radius, 0.1)
            state.kernel_params["gamma"] = gamma
            state.csv_metadata["kernel_params_full"]["kernel_type"] = kernel_type
            state.csv_metadata["kernel_params_full"]["gamma"] = gamma
            
            log_debug("Updated RBF kernel gamma: $(gamma)", "ALGORITHM")
            
        elseif kernel_type == "polynomial"
            # Polynomial kernel: degree based on gesture complexity
            degree = max(1, round(Int, circular_radius * 5))
            coef0 = speed_factor
            
            state.kernel_params["degree"] = Float64(degree)
            state.kernel_params["coef0"] = coef0
            state.csv_metadata["kernel_params_full"]["kernel_type"] = kernel_type
            state.csv_metadata["kernel_params_full"]["degree"] = Float64(degree)
            state.csv_metadata["kernel_params_full"]["coef0"] = coef0
            
            log_debug("Updated polynomial kernel: degree=$(degree), coef0=$(coef0)", "ALGORITHM")
            
        elseif kernel_type == "sigmoid"
            # Sigmoid kernel: gamma and coef0 from gesture
            gamma = circular_radius * 2.0
            coef0 = speed_factor - 1.0
            
            state.kernel_params["gamma"] = gamma
            state.kernel_params["coef0"] = coef0
            state.csv_metadata["kernel_params_full"]["kernel_type"] = kernel_type
            state.csv_metadata["kernel_params_full"]["gamma"] = gamma
            state.csv_metadata["kernel_params_full"]["coef0"] = coef0
            
            log_debug("Updated sigmoid kernel: gamma=$(gamma), coef0=$(coef0)", "ALGORITHM")
            
        else
            # Default to RBF
            state.kernel_params["gamma"] = 1.0 / max(circular_radius, 0.1)
            state.csv_metadata["kernel_params_full"]["kernel_type"] = "rbf"
        end
        
        # Update decision boundary visualization with new kernel parameters
        update_decision_boundary_with_kernel!(state)
        
        return true
        
    catch e
        log_error("Error processing kernel shape gesture", e)
        return false
    end
end


"""
Update decision boundary visualization based on kernel parameters
"""
function update_decision_boundary_with_kernel!(state::UnifiedMLState)
    try
        if isempty(state.hyperplanes)
            return
        end
        
        # Update decision boundary transparency based on kernel complexity
        kernel_type = get(state.kernel_params, "kernel_type", "rbf")
        
        # Find decision boundary mesh
        decision_boundary_idx = findfirst(mesh -> get(mesh["metadata"], "type", "") == "decision_boundary", state.algorithm_meshes)
        
        if decision_boundary_idx !== nothing
            decision_mesh = state.algorithm_meshes[decision_boundary_idx]
            
            # Adjust visualization based on kernel type
            if kernel_type == "rbf"
                gamma = get(state.kernel_params, "gamma", 1.0)
                # Higher gamma = sharper boundary = more opaque
                alpha = clamp(0.4 + gamma * 0.1, 0.3, 0.8)
                decision_mesh["color"][4] = alpha
                
            elseif kernel_type == "polynomial"
                degree = get(state.kernel_params, "degree", 2.0)
                # Higher degree = more complex boundary = different color
                decision_mesh["color"] = [0.8, 0.2, 0.8, 0.6]  # Purple for polynomial
                
            elseif kernel_type == "sigmoid"
                # Sigmoid kernel = orange color
                decision_mesh["color"] = [1.0, 0.6, 0.2, 0.5]  # Orange for sigmoid
            end
            
            # Update metadata
            decision_mesh["metadata"]["kernel_type"] = kernel_type
            decision_mesh["metadata"]["kernel_params"] = copy(state.kernel_params)
        end
        
        log_debug("Updated decision boundary for $(kernel_type) kernel", "ALGORITHM")
        
    catch e
        log_error("Error updating decision boundary with kernel", e)
    end
end

# =====================================================
# CLUSTER MERGE GESTURES  
# =====================================================
# TRAINING GESTURE - REAL-TIME GEOMETRIC EVOLUTION
# =====================================================

"""
Process training gesture - starts iterative geometric evolution
"""
function process_training_gesture!(state::UnifiedMLState, gesture::VRGesture)
    return process_training_gesture_real!(state, gesture)
end

"""
Main geometric training loop with real-time data transformation
"""
function geometric_training_loop!(state::UnifiedMLState, config::Dict{String, Any})
    log_debug("Starting geometric training loop", "TRAINING")
    
    epochs = config["epochs"]
    learning_rate = config["learning_rate"]
    evolution_rate = config["geometric_evolution_rate"]
    
    # Store original data for comparison
    original_points = deepcopy(state.curve_points)
    
    # Initialize training metrics
    losses = Float64[]
    geometric_evolution_metrics = Float64[]
    
    try
        for epoch in 1:epochs
            # Check if training was cancelled
            if !get(state.csv_metadata, "training_active", false)
                log_debug("Training cancelled at epoch $epoch", "TRAINING")
                break
            end
            
            start_time = time()
            
            # === GEOMETRIC EVOLUTION STEP ===
            # Apply one step of geometric algorithm evolution
            epoch_loss = apply_geometric_evolution_step!(state, evolution_rate, epoch)
            
            # === ALGORITHM REFINEMENT ===
            # Refine hyperplanes based on current data geometry
            refine_algorithm_components!(state, learning_rate)
            
            # === METRICS COLLECTION ===
            push!(losses, epoch_loss)
            
            # Calculate geometric evolution metric
            evolution_metric = calculate_geometric_evolution_metric(original_points, state.curve_points)
            push!(geometric_evolution_metrics, evolution_metric)
            
            # Update training metrics
            state.training_metrics["current_epoch"] = epoch
            state.training_metrics["current_loss"] = epoch_loss
            state.training_metrics["geometric_evolution"] = evolution_metric
            state.training_metrics["losses"] = losses
            state.training_metrics["evolution_metrics"] = geometric_evolution_metrics
            
            # === REAL-TIME VISUALIZATION UPDATE ===
            if epoch % 5 == 0 || epoch == epochs  # Update every 5 epochs
                # Regenerate meshes to show current geometric state
                regenerate_data_meshes!(state)
                update_algorithm_visualization!(state, epoch)
                
                # Update combined visualization for VR
                update_combined_visualization!(state)
                
                log_debug("Training epoch $epoch: loss=$(round(epoch_loss, digits=4)), evolution=$(round(evolution_metric, digits=4))", "TRAINING")
            end
            
            # === TRAINING RATE CONTROL ===
            # Ensure reasonable update rate for VR (not too fast)
            epoch_time = (time() - start_time) * 1000
            min_epoch_time = 200  # Minimum 200ms per epoch for smooth VR updates
            
            if epoch_time < min_epoch_time
                sleep((min_epoch_time - epoch_time) / 1000)
            end
            
            # === CONVERGENCE CHECK ===
            if epoch > 10 && length(losses) >= 5
                recent_losses = losses[end-4:end]
                if std(recent_losses) < 1e-6  # Converged
                    log_debug("Training converged at epoch $epoch", "TRAINING")
                    break
                end
            end
        end
        
        # === TRAINING COMPLETION ===
        state.is_trained = true
        state.accuracy = calculate_final_accuracy(state)
        state.csv_metadata["training_active"] = false
        
        # Final visualization update
        regenerate_data_meshes!(state)
        update_combined_visualization!(state)
        
        log_debug("Geometric training completed! Final accuracy: $(round(state.accuracy, digits=3))", "TRAINING")
        
    catch e
        log_error("Error in geometric training loop", e)
        state.csv_metadata["training_active"] = false
    end
end

function process_training_gesture_real!(state::UnifiedMLState, gesture::VRGesture)
    log_debug("Processing REAL geometric training using GeometricAI library", "TRAINING")
    
    if isempty(state.curve_points)
        log_debug("Need data points before training", "TRAINING")
        return false
    end
    
    try
        # Extract training parameters
        training_intensity = clamp(gesture.magnitude, 0.1, 2.0)
        training_epochs = get(gesture.metadata, "epochs", "25")
        epochs = parse(Int, training_epochs)
        
        log_debug("Starting REAL GeometricAI training: $(epochs) epochs", "TRAINING")
        
        # Create SIMPLE geometric neural network with CONSISTENT dimensions
        # ALL multivectors must use the SAME dimension (3) throughout
        input_dim = 3   # x, y, z coordinates
        hidden_dim = 3  # MUST be 3 to match Multivector{3}
        output_dim = 1  # binary classification
        
        # Create model with only compatible layers
        model = [
            ManifoldLinearLayer(input_dim, hidden_dim),  # 3->3: produces Multivector{3}
            GeometricReLU(),                             # 3->3: keeps Multivector{3}
            ManifoldLinearLayer(hidden_dim, output_dim)  # 3->1: produces Multivector{1}
        ]
        
        log_debug("Created geometric neural network: $input_dim → $hidden_dim → $output_dim", "TRAINING")
        
        # Create REAL Riemannian optimizer using YOUR GeometricOptimizers
        learning_rate = 0.01 * training_intensity
        optimizer = RiemannianAdamManifold(learning_rate)
        
        # Register network parameters properly using YOUR library functions
        for (i, layer) in enumerate(model)
            if isa(layer, ManifoldLinearLayer)
                # Use the correct registration function from YOUR library
                register_parameters!(optimizer, layer, "layer_$i")
            end
        end
        
        log_debug("Registered parameters with Riemannian optimizer", "TRAINING")
        
        # Prepare training data ensuring ALL inputs are Multivector{3}
        training_data = Vector{Multivector{3}}()
        training_targets = Vector{Multivector{1}}()
        
        for (i, point) in enumerate(state.curve_points)
            # Ensure all inputs are exactly Multivector{3}
            if isa(point, Multivector{3})
                push!(training_data, point)
            else
                # Convert to Multivector{3} using YOUR library constructor
                components_3d = zeros(2^3)  # 8 components for 3D
                for j in 1:min(length(point.components), 8)
                    components_3d[j] = point.components[j]
                end
                converted_point = Multivector(3, components_3d)
                push!(training_data, converted_point)
            end
            
            # Create targets as Multivector{1} for binary classification
            if !isempty(state.hyperplanes)
                # Use REAL hyperplane to determine labels
                hyperplane = state.hyperplanes[1]
                normal = hyperplane["normal"]
                position = hyperplane["position"]
                
                # Extract point position from multivector
                if length(point.components) >= 4
                    point_pos = [point.components[2], point.components[3], point.components[4]]
                    
                    # REAL geometric separation
                    signed_distance = dot(normal, point_pos - position)
                    label_value = signed_distance > 0 ? 1.0 : -1.0
                    
                    # Create target using YOUR library constructor
                    target_components = zeros(2^1)  # 2 components for 1D output
                    target_components[1] = 0.0      # scalar
                    target_components[2] = label_value  # vector component
                    target = Multivector(1, target_components)
                    push!(training_targets, target)
                else
                    # Fallback target
                    target = Multivector(1, [0.0, Float64(i % 2 == 0 ? 1.0 : -1.0)])
                    push!(training_targets, target)
                end
            else
                # No hyperplane - create alternating labels
                target = Multivector(1, [0.0, Float64(i % 2 == 0 ? 1.0 : -1.0)])
                push!(training_targets, target)
            end
        end
        
        log_debug("Prepared training data: $(length(training_data)) samples", "TRAINING")
        
        # Use YOUR library's training function directly
        try
            # Train using YOUR GeometricBackprop module
            losses = train_with_optimizer!(model, optimizer, training_data, training_targets, epochs)
            
            # Calculate final accuracy
            correct_predictions = 0
            total_predictions = 0
            
            for (input, target) in zip(training_data, training_targets)
                try
                    # Forward pass
                    x = input
                    for layer in model
                        x = forward(layer, x)
                    end
                    
                    # Check prediction
                    predicted_value = length(x.components) > 1 ? x.components[2] : 0.0
                    target_value = length(target.components) > 1 ? target.components[2] : 0.0
                    
                    if sign(predicted_value) == sign(target_value)
                        correct_predictions += 1
                    end
                    total_predictions += 1
                catch pred_error
                    log_debug("Prediction failed: $pred_error", "TRAINING")
                    continue
                end
            end
            
            real_accuracy = total_predictions > 0 ? correct_predictions / total_predictions : 0.0
            
            # Store results
            state.is_trained = true
            state.accuracy = real_accuracy
            state.training_metrics["final_accuracy"] = real_accuracy
            state.training_metrics["epochs_completed"] = epochs
            state.training_metrics["losses"] = losses
            state.training_metrics["real_geometric_training"] = true
            
            # Store the trained model in state
            state.csv_metadata["trained_geometric_model"] = model
            state.csv_metadata["geometric_optimizer"] = optimizer
            
            log_debug("REAL geometric training completed! Accuracy: $(round(real_accuracy, digits=3))", "TRAINING")
            return true
            
        catch training_error
            log_error("Error in library training function", training_error)
            
            # Fallback to manual training loop with better error handling
            return manual_training_loop!(state, model, optimizer, training_data, training_targets, epochs)
        end
        
    catch e
        log_error("Error in REAL geometric training", e)
        return false
    end
end

function update_data_from_network!(state::UnifiedMLState, model)
    try
        transformed_points = Multivector{3}[]
        
        for point in state.curve_points
            try
                # Apply first layer only to avoid dimension explosion
                x = point
                
                # Only apply the first layer to get manageable dimensions
                if !isempty(model) && isa(model[1], ManifoldLinearLayer)
                    x = forward(model[1], x)
                    
                    # Convert back to Multivector{3} dimensions
                    # Take only the first 8 components (2^3) for 3D multivector
                    components_3d = zeros(8)
                    for i in 1:min(8, length(x.components))
                        components_3d[i] = x.components[i]
                    end
                    
                    transformed = Multivector(3, components_3d)
                else
                    transformed = point
                end
                
                # Blend transformed with original (small effect)
                blend_factor = 0.05  # Reduced blend factor for stability
                if isa(point, Multivector{3}) && isa(transformed, Multivector{3})
                    blended_components = (1 - blend_factor) * point.components + 
                                       blend_factor * transformed.components
                    
                    # Ensure we maintain exactly 8 components for Multivector{3}
                    final_components = zeros(8)
                    for i in 1:min(8, length(blended_components))
                        final_components[i] = blended_components[i]
                    end
                    
                    push!(transformed_points, Multivector(3, final_components))
                else
                    # Fallback: keep original point
                    push!(transformed_points, point)
                end
                
            catch point_error
                log_debug("Error transforming point: $point_error", "TRAINING")
                # Keep original point on error
                push!(transformed_points, point)
            end
        end
        
        # Update state with geometrically transformed points
        state.curve_points = transformed_points
        
        # Regenerate meshes to show learning effect
        try
            regenerate_data_meshes!(state)
        catch mesh_error
            log_debug("Error regenerating meshes: $mesh_error", "TRAINING")
        end
        
    catch e
        log_debug("Error updating data from network: $e", "TRAINING")
    end
end

"""
Apply one step of geometric evolution to the data manifold
"""
function apply_geometric_evolution_step!(state::UnifiedMLState, evolution_rate::Float64, epoch::Int)
    total_loss = 0.0
    
    try
        # === HYPERPLANE-BASED GEOMETRIC EVOLUTION ===
        for hyperplane in state.hyperplanes
            if haskey(hyperplane, "cutting_bivector")
                cutting_bivector = hyperplane["cutting_bivector"]
                
                # Calculate hyperplane fitness (how well it separates data)
                separation_quality = analyze_current_separation(state, hyperplane)
                
                # Evolve the hyperplane based on performance
                if separation_quality["separation_score"] < 0.7  # Poor separation
                    # Adjust cutting bivector to improve separation
                    improvement_factor = evolution_rate * (0.7 - separation_quality["separation_score"])
                    
                    # Create improvement multivector
                    improvement_mv = scalar(1.0 + improvement_factor, 3)
                    improved_bivector = geometric_product(cutting_bivector, improvement_mv)
                    
                    # Apply refined transformation to data
                    apply_hyperplane_evolution!(state, hyperplane, improved_bivector, evolution_rate)
                    
                    # Update stored bivector
                    hyperplane["cutting_bivector"] = improved_bivector
                end
                
                total_loss += (1.0 - separation_quality["separation_score"])^2
            end
        end
        
        # === SUPPORT VECTOR EVOLUTION ===
        for sv_idx in state.support_vectors
            if sv_idx <= length(state.curve_points)
                # Evolve support vectors to better represent decision boundary
                evolve_support_vector!(state, sv_idx, evolution_rate, epoch)
            end
        end
        
        # === MARGIN EVOLUTION ===
        if !isempty(state.margins)
            # Dynamically adjust margins based on data distribution
            evolve_margins!(state, evolution_rate)
        end
        
        return total_loss
        
    catch e
        log_error("Error in geometric evolution step", e)
        return Inf
    end
end

"""
Apply hyperplane evolution to transform data geometry
"""
function apply_hyperplane_evolution!(state::UnifiedMLState, hyperplane::Dict{String, Any}, 
                                   new_bivector::Multivector{3}, evolution_rate::Float64)
    try
        # Calculate transformation from old to new bivector
        old_bivector = hyperplane["cutting_bivector"]
        
        # Create evolution transformation
        evolution_transform = geometric_product(new_bivector, reverse(old_bivector))
        
        # Apply subtle evolution to all data points
        for (i, point) in enumerate(state.curve_points)
            # Apply evolution transformation with small rate
            evolved = geometric_product(
                geometric_product(evolution_transform, point),
                reverse(evolution_transform)
            )
            
            # Blend with original (small evolution steps)
            blend_factor = evolution_rate * 0.1
            final_components = (1 - blend_factor) * point.components + 
                             blend_factor * evolved.components
            
            state.curve_points[i] = Multivector(3, final_components)
        end
        
    catch e
        log_debug("Hyperplane evolution failed, skipping", "TRAINING")
    end
end

"""
Evolve individual support vectors during training
"""
function evolve_support_vector!(state::UnifiedMLState, sv_idx::Int, evolution_rate::Float64, epoch::Int)
    try
        if sv_idx > length(state.curve_points)
            return
        end
        
        # Get support vector point
        sv_point = state.curve_points[sv_idx]
        
        # Create evolution rotor based on training progress
        evolution_angle = evolution_rate * 0.1 * sin(epoch * 0.1)  # Oscillating evolution
        evolution_axis = normalize([1.0, 0.5, 0.2])  # Fixed evolution direction
        
        # Create rotor for support vector evolution
        ω = LieGroups.so3(evolution_angle * evolution_axis)
        evolution_rotor = LieGroups.to_rotor(LieGroups.exp(ω))
        
        # Apply rotor evolution
        evolved_sv = geometric_product(
            geometric_product(evolution_rotor, sv_point),
            reverse(evolution_rotor)
        )
        
        # Update support vector
        state.curve_points[sv_idx] = evolved_sv
        
        # Evolve nearby points to maintain local geometry
        sv_pos = [evolved_sv.components[2], evolved_sv.components[3], evolved_sv.components[4]]
        influence_radius = 0.15
        
        for (i, point) in enumerate(state.curve_points)
            if i != sv_idx
                point_pos = [point.components[2], point.components[3], point.components[4]]
                distance = norm(point_pos - sv_pos)
                
                if distance < influence_radius
                    influence = max(0.0, 1.0 - distance / influence_radius)
                    local_evolution_rate = evolution_rate * 0.05 * influence
                    
                    local_evolved = geometric_product(
                        geometric_product(evolution_rotor, point),
                        reverse(evolution_rotor)
                    )
                    
                    # Blend evolved and original
                    final_components = (1 - local_evolution_rate) * point.components + 
                                     local_evolution_rate * local_evolved.components
                    
                    state.curve_points[i] = Multivector(3, final_components)
                end
            end
        end
        
    catch e
        log_debug("Support vector evolution failed for SV $sv_idx", "TRAINING")
    end
end

"""
Evolve margins dynamically during training
"""
function evolve_margins!(state::UnifiedMLState, evolution_rate::Float64)
    try
        if isempty(state.margins)
            return
        end
        
        # Calculate current data spread
        positions = []
        for point in state.curve_points
            if length(point.components) >= 4
                push!(positions, [point.components[2], point.components[3], point.components[4]])
            end
        end
        
        if !isempty(positions)
            # Calculate variance of data
            pos_matrix = hcat(positions...)'
            data_variance = mean(var(pos_matrix, dims=1))
            
            # Adapt margins based on data spread
            target_margin = sqrt(data_variance) * 1.5
            current_margin = state.margins[end]
            
            # Gradual margin evolution
            margin_evolution = evolution_rate * 0.1 * (target_margin - current_margin)
            new_margin = current_margin + margin_evolution
            
            # Apply margin evolution as geometric scaling
            if abs(margin_evolution) > 1e-6
                margin_scale = new_margin / current_margin
                margin_scalar = scalar(margin_scale, 3)
                
                # Apply scaling to all points
                for (i, point) in enumerate(state.curve_points)
                    scaled_point = geometric_product(margin_scalar, point)
                    state.curve_points[i] = scaled_point
                end
                
                # Update margin value
                state.margins[end] = new_margin
            end
        end
        
    catch e
        log_debug("Margin evolution failed", "TRAINING")
    end
end

"""
Calculate how much the geometry has evolved from original
"""
function calculate_geometric_evolution_metric(original_points::Vector{Multivector{3}}, 
                                            current_points::Vector{Multivector{3}})
    if length(original_points) != length(current_points)
        return 0.0
    end
    
    total_evolution = 0.0
    
    for (i, (orig, curr)) in enumerate(zip(original_points, current_points))
        # Calculate geometric distance between original and current
        diff = curr.components - orig.components
        evolution = sqrt(sum(diff.^2))
        total_evolution += evolution
    end
    
    return total_evolution / length(original_points)
end

"""
Update algorithm visualization during training
"""
function update_algorithm_visualization!(state::UnifiedMLState, epoch::Int)
    try
        # Update hyperplane visualizations with training progress
        for (i, hyperplane) in enumerate(state.hyperplanes)
            if haskey(hyperplane, "cutting_bivector")
                # Update hyperplane color based on training progress
                progress = min(1.0, epoch / 50.0)  # Normalize to 50 epochs
                
                # Color evolves from blue (untrained) to green (trained)
                r = 0.2 + 0.6 * progress
                g = 0.4 + 0.6 * progress
                b = 1.0 - 0.8 * progress
                
                hyperplane["training_color"] = [r, g, b, 0.6]
                hyperplane["training_progress"] = progress
            end
        end
        
        # Update support vector visualizations
        for (i, sv_idx) in enumerate(state.support_vectors)
            if sv_idx <= length(state.curve_points)
                # Support vectors pulse faster as training progresses
                pulse_rate = 1.0 + epoch * 0.1
                # Store pulse rate for visualization
                state.csv_metadata["sv_$(sv_idx)_pulse"] = pulse_rate
            end
        end
        
    catch e
        log_debug("Algorithm visualization update failed", "TRAINING")
    end
end

"""
Calculate final training accuracy
"""
function calculate_final_accuracy(state::UnifiedMLState)
    try
        if isempty(state.hyperplanes) || isempty(state.curve_points)
            return 0.0
        end
        
        # Use the primary hyperplane for classification
        primary_hyperplane = state.hyperplanes[1]
        
        if haskey(primary_hyperplane, "cutting_bivector")
            separation_analysis = analyze_current_separation(state, primary_hyperplane)
            return separation_analysis["separation_score"]
        end
        
        return 0.5  # Default accuracy
        
    catch e
        log_debug("Accuracy calculation failed", "TRAINING")
        return 0.0
    end
end

"""
Stop training gesture - cancels ongoing training
"""
function process_stop_training_gesture!(state::UnifiedMLState, gesture::VRGesture)
    log_debug("Processing stop training gesture", "TRAINING")
    
    try
        # Cancel training
        state.csv_metadata["training_active"] = false
        
        # Wait for training task to complete
        if haskey(state.csv_metadata, "training_task")
            training_task = state.csv_metadata["training_task"]
            # Note: In practice, you might want to use a more sophisticated cancellation
        end
        
        log_debug("Training stopped by user gesture", "TRAINING")
        return true
        
    catch e
        log_error("Error stopping training", e)
        return false
    end
end

"""
Analyze current separation quality of a hyperplane
"""
function analyze_current_separation(state::UnifiedMLState, hyperplane::Dict{String, Any})
    try
        if !haskey(hyperplane, "cutting_bivector")
            return Dict("separation_score" => 0.0)
        end
        
        cutting_bivector = hyperplane["cutting_bivector"]
        
        # CORRECT: Safe access to plane normal with proper fallback
        plane_normal = if haskey(hyperplane, "normal")
            hyperplane["normal"]
        else
            # Extract plane normal from bivector components if available
            if length(cutting_bivector.components) >= 8
                # For 3D multivector: e23, e31, e12 are at indices 6, 7, 8
                raw_normal = [cutting_bivector.components[6], 
                             cutting_bivector.components[7], 
                             cutting_bivector.components[8]]
                norm_val = norm(raw_normal)
                if norm_val > 1e-10
                    normalize(raw_normal)
                else
                    [0.0, 0.0, 1.0]  # Default normal
                end
            else
                [0.0, 0.0, 1.0]  # Default normal
            end
        end
        
        # CORRECT: Safe access to plane position
        plane_position = if haskey(hyperplane, "position")
            hyperplane["position"]
        else
            # Calculate data center as fallback
            if !isempty(state.curve_points)
                data_center = [0.0, 0.0, 0.0]
                valid_points = 0
                for point in state.curve_points
                    if length(point.components) >= 4
                        # Vector components are at indices 2, 3, 4
                        data_center[1] += point.components[2]
                        data_center[2] += point.components[3] 
                        data_center[3] += point.components[4]
                        valid_points += 1
                    end
                end
                if valid_points > 0
                    data_center = data_center / valid_points
                end
                data_center
            else
                [0.0, 0.0, 0.0]
            end
        end
        
        # Classify points relative to hyperplane
        positive_side = 0
        negative_side = 0
        
        for point in state.curve_points
            if length(point.components) >= 4
                # Extract vector components (indices 2, 3, 4 for 3D)
                point_pos = [point.components[2], point.components[3], point.components[4]]
                signed_distance = dot(plane_normal, point_pos - plane_position)
                
                if signed_distance > 0
                    positive_side += 1
                else
                    negative_side += 1
                end
            end
        end
        
        # Calculate separation quality
        total_points = positive_side + negative_side
        if total_points == 0
            return Dict("separation_score" => 0.0)
        end
        
        balance = min(positive_side, negative_side) / max(positive_side, negative_side, 1)
        separation_score = balance * 0.8 + 0.2
        
        return Dict(
            "separation_score" => separation_score,
            "positive_count" => positive_side,
            "negative_count" => negative_side
        )
        
    catch e
        log_debug("Separation analysis failed: $e", "TRAINING")
        return Dict("separation_score" => 0.0)
    end
end

function generate_evaluation_code(state::UnifiedMLState)
    code_lines = String[]
    
    push!(code_lines, "# =" * "="^50)
    push!(code_lines, "# VR GESTURE-BUILT EVALUATION CODE")
    push!(code_lines, "# =" * "="^50)
    push!(code_lines, "")
    
    push!(code_lines, "using GeometricAI")
    push!(code_lines, "using GeometricAI.GeometricNeuralNetwork")
    push!(code_lines, "using Statistics")
    push!(code_lines, "")
    
    push!(code_lines, "function evaluate_gesture_svm(model, test_data, test_targets)")
    push!(code_lines, "    predictions = []")
    push!(code_lines, "    ")
    push!(code_lines, "    for input in test_data")
    push!(code_lines, "        # Forward pass through geometric layers")
    push!(code_lines, "        x = input")
    push!(code_lines, "        for layer in model")
    push!(code_lines, "            x = forward(layer, x)")
    push!(code_lines, "        end")
    push!(code_lines, "        push!(predictions, x)")
    push!(code_lines, "    end")
    push!(code_lines, "    ")
    
    # Add hyperplane-specific evaluation if available
    if !isempty(state.hyperplanes)
        push!(code_lines, "    # Hyperplane separation analysis")
        push!(code_lines, "    separation_quality = $(length(state.hyperplanes)) hyperplanes built in VR")
    end
    
    # Add support vector analysis if available  
    if !isempty(state.support_vectors)
        push!(code_lines, "    # Support vector analysis")
        push!(code_lines, "    num_support_vectors = $(length(state.support_vectors))")
    end
    
    push!(code_lines, "    ")
    push!(code_lines, "    # Calculate accuracy using geometric distance")
    push!(code_lines, "    total_error = 0.0")
    push!(code_lines, "    for (pred, target) in zip(predictions, test_targets)")
    push!(code_lines, "        # Use multivector distance")
    push!(code_lines, "        diff = pred.components - target.components")
    push!(code_lines, "        total_error += sqrt(sum(diff.^2))")
    push!(code_lines, "    end")
    push!(code_lines, "    ")
    push!(code_lines, "    accuracy = 1.0 / (1.0 + total_error / length(test_targets))")
    push!(code_lines, "    return accuracy")
    push!(code_lines, "end")
    
    return join(code_lines, "\n")
end

# FIX 6: Create proper identity multivector helper
function create_identity_multivector(dim::Int = 3)
    components = zeros(2^dim)
    components[1] = 1.0  # Scalar part
    return Multivector(dim, components)
end

function create_hyperplane_from_gesture(gesture::VRGesture, cutting_bivector::Multivector{3})
    # Extract normal from cutting bivector
    bivector_components = [cutting_bivector.components[6],   # e23
                          cutting_bivector.components[7],   # e31  
                          cutting_bivector.components[8]]   # e12
    
    normal_magnitude = norm(bivector_components)
    if normal_magnitude > 1e-10
        normal = normalize(bivector_components)
    else
        normal = [0.0, 0.0, 1.0]  # Default Z-axis normal
    end
    
    position = gesture.position
    offset = -dot(normal, position)
    
    return Dict{String, Any}(
        "id" => gesture.id,
        "cutting_bivector" => cutting_bivector,
        "normal" => normal,           # Always include normal
        "position" => position,       # Always include position  
        "offset" => offset,
        "geometric_type" => "reflection",
        "transformation_applied" => true,
        "thickness" => 0.05
    )
end


# =====================================================

"""
Process cluster merge gesture - combines nearby data clusters for advanced ML operations
"""
function process_cluster_merge_gesture!(state::UnifiedMLState, gesture::VRGesture)
    log_debug("Processing cluster merge gesture", "ALGORITHM")
    
    if isempty(state.curve_points)
        return false
    end
    
    try
        merge_radius = gesture.magnitude * 0.3
        merge_mode = get(gesture.metadata, "merge_mode", "spatial")
        
        if merge_mode == "spatial"
            # Find all points within merge radius
            affected_points = Int[]
            for (i, point) in enumerate(state.curve_points)
                if length(point.components) >= 4
                    point_pos = [point.components[2], point.components[3], point.components[4]]
                    distance = point_distance(point_pos, gesture.position)
                    
                    if distance <= merge_radius
                        push!(affected_points, i)
                    end
                end
            end
            
            if length(affected_points) < 2
                log_debug("Insufficient points for cluster merge", "ALGORITHM")
                return false
            end
            
            # Calculate cluster centroid
            centroid = [0.0, 0.0, 0.0]
            for idx in affected_points
                if idx <= length(state.curve_points)
                    point = state.curve_points[idx]
                    if length(point.components) >= 4
                        centroid += [point.components[2], point.components[3], point.components[4]]
                    end
                end
            end
            centroid = centroid / length(affected_points)
            
            # Assign same cluster label to all affected points
            new_cluster_id = maximum([p.components[1] for p in state.curve_points if length(p.components) > 0], init=0.0) + 1.0
            
            for idx in affected_points
                if idx <= length(state.curve_points)
                    point = state.curve_points[idx]
                    if length(point.components) >= 4
                        # Update cluster ID in scalar component
                        state.curve_points[idx] = safe_vector([new_cluster_id, point.components[2], point.components[3], point.components[4]])
                    end
                end
            end
            
            # Create visual indication of merged cluster
            create_cluster_merge_visualization!(state, affected_points, centroid, new_cluster_id)
            
            log_debug("Merged $(length(affected_points)) points into cluster $(new_cluster_id)", "ALGORITHM")
            
        elseif merge_mode == "label_based"
            # Merge based on existing labels/classes
            if !isempty(state.labels)
                # Find points within radius and their labels
                nearby_labels = Set{Int}()
                affected_points = Int[]
                
                for (i, point) in enumerate(state.curve_points)
                    if i <= length(state.labels) && length(point.components) >= 4
                        point_pos = [point.components[2], point.components[3], point.components[4]]
                        distance = point_distance(point_pos, gesture.position)
                        
                        if distance <= merge_radius
                            push!(affected_points, i)
                            push!(nearby_labels, state.labels[i])
                        end
                    end
                end
                
                if length(nearby_labels) > 1
                    # Merge all nearby labels to the most common one
                    label_counts = Dict{Int, Int}()
                    for idx in affected_points
                        if idx <= length(state.labels)
                            label = state.labels[idx]
                            label_counts[label] = get(label_counts, label, 0) + 1
                        end
                    end
                    
                    # Find most common label
                    target_label = argmax(label_counts)
                    
                    # Update all points to use target label
                    for idx in affected_points
                        if idx <= length(state.labels)
                            state.labels[idx] = target_label
                        end
                    end
                    
                    log_debug("Merged labels $(collect(nearby_labels)) to label $(target_label)", "ALGORITHM")
                end
            end
            
        else
            log_debug("Unknown merge mode: $(merge_mode)", "ALGORITHM")
            return false
        end
        
        # Regenerate data meshes to reflect clustering changes
        regenerate_data_meshes!(state)
        
        return true
        
    catch e
        log_error("Error processing cluster merge gesture", e)
        return false
    end
end

"""
Create visualization for merged clusters
"""
function create_cluster_merge_visualization!(state::UnifiedMLState, affected_points::Vector{Int}, centroid::Vector{Float64}, cluster_id::Float64)
    try
        # Create a connecting mesh between merged points
        if length(affected_points) >= 3
            # Create convex hull || simple mesh connecting the points
            merge_vertices = []
            
            # Add centroid
            push!(merge_vertices, centroid)
            
            # Add affected points
            for idx in affected_points
                if idx <= length(state.curve_points)
                    point = state.curve_points[idx]
                    if length(point.components) >= 4
                        push!(merge_vertices, [point.components[2], point.components[3], point.components[4]])
                    end
                end
            end
            
            # Create simple triangulation from centroid to each edge
            merge_indices = UInt16[]
            for i in 1:(length(merge_vertices)-2)
                push!(merge_indices, 0)  # Centroid
                push!(merge_indices, i)
                push!(merge_indices, i + 1)
            end
            
            # Close the shape
            if length(merge_vertices) > 2
                push!(merge_indices, 0)
                push!(merge_indices, length(merge_vertices) - 1)
                push!(merge_indices, 1)
            end
            
            # Create cluster merge mesh
            merge_mesh = Dict{String, Any}(
                "vertices" => merge_vertices,
                "indices" => merge_indices,
                "color" => [0.9, 0.9, 0.2, 0.3],  # Semi-transparent yellow
                "label" => "Cluster_Merge_$(cluster_id)",
                "metadata" => Dict{String, Any}(
                    "type" => "cluster_merge",
                    "cluster_id" => cluster_id,
                    "merged_points" => affected_points,
                    "centroid" => centroid,
                    "algorithm_component" => true
                ),
                "type" => "algorithm_visualization"
            )
            
            # Remove old cluster merge meshes
            filter!(mesh -> get(mesh["metadata"], "type", "") != "cluster_merge", state.algorithm_meshes)
            
            # Add new merge mesh
            push!(state.algorithm_meshes, merge_mesh)
        end
        
    catch e
        log_error("Error creating cluster merge visualization", e)
    end
end

println("✓ Algorithm Construction Gestures Module Loaded")
println("  - Hyperplane cutting with separation analysis")
println("  - Hyperplane movement and rotation")
println("  - Support vector selection with multiple modes")
println("  - Margin adjustment with visual feedback")
println("  - Kernel parameter shaping (RBF, polynomial, sigmoid)")
println("  - Cluster merging with spatial and label-based modes")
println("  - Decision boundary visualization with kernel-aware rendering")
println("Ready for Message 6: Code Generation & Binary Export...")

# =====================================================
# UNIFIED VR-ML BACKEND - Code Generation & Binary Export
# Message 6: Advanced code generation and optimized binary mesh export
# =====================================================

# =====================================================
# ALGORITHM CODE GENERATION
# =====================================================

"""
Regenerate algorithm code based on current gesture-built state
"""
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

"""
Generate advanced SVM algorithm code with gesture-driven parameters
"""
function generate_advanced_svm_algorithm_code(state::UnifiedMLState)
    code_lines = String[]
    
    # Header with comprehensive metadata
    push!(code_lines, "# =" * "="^50)
    push!(code_lines, "# GESTURE-BUILT GEOMETRIC SVM ALGORITHM")
    push!(code_lines, "# Generated from VR spatial programming")
    push!(code_lines, "# Creation time: $(Dates.format(now(), "yyyy-mm-dd HH:MM:SS"))")
    push!(code_lines, "# Data points: $(length(state.curve_points))")
    push!(code_lines, "# Hyperplanes: $(length(state.hyperplanes))")
    push!(code_lines, "# Support vectors: $(length(state.support_vectors))")
    push!(code_lines, "# Gestures used: $(length(state.gesture_history))")
    push!(code_lines, "# =" * "="^50)
    push!(code_lines, "")
    
    # Required imports
    push!(code_lines, "using GeometricAI")
    push!(code_lines, "using GeometricAI.GeometricManifolds")
    push!(code_lines, "using GeometricAI.GeometricNeuralNetwork") 
    push!(code_lines, "using GeometricAI.LieGroups")
    push!(code_lines, "using LinearAlgebra")
    push!(code_lines, "using Statistics")
    push!(code_lines, "")
    
    # Data preprocessing section
    push!(code_lines, "# === DATA PREPROCESSING ===")
    push!(code_lines, "# Based on detected geometric patterns")
    
    if haskey(state.geometric_patterns, "selected_geometric_form")
        geometric_form = state.geometric_patterns["selected_geometric_form"]
        push!(code_lines, "# Detected data structure: $(geometric_form)")
        
        if haskey(state.geometric_patterns, "pca_explained_var")
            explained_var = state.geometric_patterns["pca_explained_var"]
            push!(code_lines, "# PCA variance explained: $(round.(explained_var[1:min(3, length(explained_var))], digits=3))")
        end
    end
    
    push!(code_lines, "function preprocess_data(X, y)")
    push!(code_lines, "    # Normalize features to [-1, 1] range")
    push!(code_lines, "    X_min = minimum(X, dims=1)")
    push!(code_lines, "    X_max = maximum(X, dims=1)")
    push!(code_lines, "    X_range = X_max - X_min")
    push!(code_lines, "    X_normalized = 2.0 * (X .- X_min) ./ max.(X_range, 1e-10) .- 1.0")
    push!(code_lines, "    return X_normalized, y")
    push!(code_lines, "end")
    push!(code_lines, "")
    
    # SVM algorithm initialization
    push!(code_lines, "# === GESTURE-CONFIGURED SVM ALGORITHM ===")
    
    # Determine kernel type and parameters
    kernel_type = get(state.kernel_params, "kernel_type", "rbf")
    push!(code_lines, "# Kernel type determined by VR circular gestures: $(kernel_type)")
    
    push!(code_lines, "function create_gesture_svm()")
    push!(code_lines, "    svm = GeometricCurveSVM(")
    
    # Kernel configuration based on gestures
    if kernel_type == "rbf"
        gamma = get(state.kernel_params, "gamma", 1.0)
        push!(code_lines, "        kernel=:rbf,")
        push!(code_lines, "        gamma=$(gamma),  # From VR circular gesture radius")
    elseif kernel_type == "polynomial"
        degree = get(state.kernel_params, "degree", 2.0)
        coef0 = get(state.kernel_params, "coef0", 0.0)
        push!(code_lines, "        kernel=:polynomial,")
        push!(code_lines, "        degree=$(Int(degree)),  # From gesture complexity")
        push!(code_lines, "        coef0=$(coef0),  # From gesture speed")
    elseif kernel_type == "sigmoid"
        gamma = get(state.kernel_params, "gamma", 1.0)
        coef0 = get(state.kernel_params, "coef0", 0.0)
        push!(code_lines, "        kernel=:sigmoid,")
        push!(code_lines, "        gamma=$(gamma),  # From gesture radius")
        push!(code_lines, "        coef0=$(coef0),  # From gesture speed")
    else
        push!(code_lines, "        kernel=:rbf,")
        push!(code_lines, "        gamma=1.0,  # Default")
    end
    
    # Margin configuration from margin adjustment gestures
    if !isempty(state.margins)
        margin_scale = state.margins[end]
        push!(code_lines, "        C=$(1.0/margin_scale),  # From VR margin adjustment gesture")
    else
        push!(code_lines, "        C=1.0,  # Default regularization")
    end
    
    push!(code_lines, "    )")
    push!(code_lines, "end")
    
    return join(code_lines, "\n")
end

"""
Analyze generated code complexity and quality
"""
function analyze_generated_code(algorithm_code::String, training_code::String)
    stats = Dict{String, Any}()
    
    try
        # Basic metrics
        stats["algorithm_lines"] = length(split(algorithm_code, '\n'))
        stats["training_lines"] = length(split(training_code, '\n'))
        stats["total_characters"] = length(algorithm_code) + length(training_code)
        
        # Complexity indicators
        algorithm_functions = length(collect(eachmatch(r"function\s+\w+", algorithm_code)))
        training_functions = length(collect(eachmatch(r"function\s+\w+", training_code)))
        stats["total_functions"] = algorithm_functions + training_functions
        
        # Feature complexity
        hyperplane_refs = length(collect(eachmatch(r"hyperplane_\d+", algorithm_code)))
        support_vector_refs = length(collect(eachmatch(r"support_vector", algorithm_code)))
        kernel_refs = length(collect(eachmatch(r"kernel", algorithm_code)))
        
        stats["hyperplane_complexity"] = hyperplane_refs
        stats["support_vector_complexity"] = support_vector_refs
        stats["kernel_complexity"] = kernel_refs
        
        # Overall complexity score
        complexity_score = (
            stats["total_functions"] * 2 +
            stats["hyperplane_complexity"] * 3 +
            stats["support_vector_complexity"] * 2 +
            stats["kernel_complexity"] * 1
        ) / 10.0
        
        stats["complexity_score"] = min(complexity_score, 10.0)
        
        # Quality assessment
        if stats["complexity_score"] < 2.0
            stats["complexity_level"] = "simple"
        elseif stats["complexity_score"] < 5.0
            stats["complexity_level"] = "moderate"
        elseif stats["complexity_score"] < 8.0
            stats["complexity_level"] = "complex"
        else
            stats["complexity_level"] = "advanced"
        end
        
        return stats
        
    catch e
        log_error("Error analyzing generated code", e)
        return Dict("complexity_score" => 0.0, "complexity_level" => "unknown")
    end
end

# =====================================================
# BINARY MESH EXPORT SYSTEM
# =====================================================

"""
Export unified visualization meshes in optimized binary format for VR
"""
function export_unified_meshes_binary(state::UnifiedMLState)
    # Use the enhanced version that provides old visual style + new algorithm capabilities
    return export_enhanced_meshes_binary(state)
end

"""
Determine which meshes to export based on current visualization mode
"""
function get_meshes_for_export(state::UnifiedMLState)
    meshes = Vector{Dict{String, Any}}()
    
    try
        if state.visualization_mode == "data_only"
            # Export only data visualization meshes
            append!(meshes, state.data_meshes)
            
        elseif state.visualization_mode == "algorithm_only"
            # Export only algorithm component meshes
            append!(meshes, state.algorithm_meshes)
            
        elseif state.visualization_mode == "combined"
            # Export both data and algorithm meshes
            append!(meshes, state.data_meshes)
            append!(meshes, state.algorithm_meshes)
            
        else
            # Default to combined
            append!(meshes, state.data_meshes)
            append!(meshes, state.algorithm_meshes)
        end
        
        # Also include any combined meshes
        append!(meshes, state.combined_meshes)
        
        # Remove duplicates based on label
        unique_meshes = Vector{Dict{String, Any}}()
        seen_labels = Set{String}()
        
        for mesh in meshes
            label = get(mesh, "label", "unlabeled_$(length(unique_meshes))")
            if !(label in seen_labels)
                push!(unique_meshes, mesh)
                push!(seen_labels, label)
            end
        end
        
        return unique_meshes
        
    catch e
        log_error("Error determining meshes for export", e)
        return Vector{Dict{String, Any}}()
    end
end

"""
Validate meshes before binary export
"""
function validate_meshes_for_export(meshes::Vector{Dict{String, Any}})
    validated_meshes = Vector{Dict{String, Any}}()
    
    for (i, mesh) in enumerate(meshes)
        try
            # Extract mesh components
            vertices = get(mesh, "vertices", Vector{Vector{Float64}}())
            indices = get(mesh, "indices", Vector{UInt16}())
            colors = get(mesh, "colors", Vector{NTuple{4, Float32}}())
            label = get(mesh, "label", "Mesh_$i")
            
            # Validate vertices
            if isempty(vertices)
                log_debug("Skipping mesh with no vertices: $label", "EXPORT")
                continue
            end
            
            if length(vertices) > MAX_VERTICES_PER_MESH
                log_debug("Truncating mesh vertices: $label ($(length(vertices)) -> $(MAX_VERTICES_PER_MESH))", "EXPORT")
                vertices = vertices[1:MAX_VERTICES_PER_MESH]
            end
            
            # === FIX: Handle both tuple and flat index formats ===
            flat_indices = Vector{UInt16}()
            
            if !isempty(indices)
                # Check if indices are tuples (triangle format) or flat integers
                if typeof(indices[1]) <: Tuple
                    # Convert tuples to flat indices
                    log_debug("Converting tuple indices to flat format", "EXPORT")
                    for triangle in indices
                        if length(triangle) >= 3
                            push!(flat_indices, UInt16(triangle[1]))
                            push!(flat_indices, UInt16(triangle[2]))
                            push!(flat_indices, UInt16(triangle[3]))
                        end
                    end
                else
                    # Already flat format
                    flat_indices = Vector{UInt16}(indices)
                end
            end
            
            # Validate index count
            if length(flat_indices) > MAX_INDICES_PER_MESH
                log_debug("Truncating mesh indices: $label", "EXPORT")
                max_indices = (MAX_INDICES_PER_MESH ÷ 3) * 3  # Ensure multiple of 3
                flat_indices = flat_indices[1:max_indices]
            end
            
            # Validate index bounds (now with flat indices)
            max_vertex_idx = length(vertices) - 1  # 0-based indexing
            valid_indices = Vector{UInt16}()
            
            for j in 1:3:length(flat_indices)
                if j + 2 <= length(flat_indices)
                    idx1, idx2, idx3 = flat_indices[j], flat_indices[j+1], flat_indices[j+2]
                    
                    # Now comparing integers with integers
                    if idx1 <= max_vertex_idx && idx2 <= max_vertex_idx && idx3 <= max_vertex_idx
                        push!(valid_indices, idx1, idx2, idx3)
                    end
                end
            end
            
            # Ensure each vertex has exactly 3 coordinates
            validated_vertices = Vector{Vector{Float64}}()
            for vertex in vertices
                if length(vertex) >= 3
                    # Validate coordinates
                    x = safe_clamp(vertex[1])
                    y = safe_clamp(vertex[2])
                    z = safe_clamp(vertex[3])
                    push!(validated_vertices, [x, y, z])
                else
                    # Pad insufficient vertices
                    padded_vertex = [0.0, 0.0, 0.0]
                    for k in 1:min(length(vertex), 3)
                        padded_vertex[k] = safe_clamp(vertex[k])
                    end
                    push!(validated_vertices, padded_vertex)
                end
            end
            
            # Validate colors
            if isempty(colors)
                # Generate default colors
                colors = [(0.7f0, 0.7f0, 0.7f0, 1.0f0) for _ in validated_vertices]
            elseif length(colors) < length(validated_vertices)
                # Extend colors to match vertices
                default_color = isempty(colors) ? (0.7f0, 0.7f0, 0.7f0, 1.0f0) : colors[1]
                while length(colors) < length(validated_vertices)
                    push!(colors, default_color)
                end
            end
            
            # Validate color values
            validated_colors = Vector{NTuple{4, Float32}}()
            for color in colors
                if length(color) >= 4
                    r = clamp(Float32(color[1]), 0.0f0, 1.0f0)
                    g = clamp(Float32(color[2]), 0.0f0, 1.0f0)
                    b = clamp(Float32(color[3]), 0.0f0, 1.0f0)
                    a = clamp(Float32(color[4]), 0.0f0, 1.0f0)
                    push!(validated_colors, (r, g, b, a))
                else
                    push!(validated_colors, (0.7f0, 0.7f0, 0.7f0, 1.0f0))
                end
            end
            
            # Create validated mesh with flat indices
            validated_mesh = Dict{String, Any}(
                "vertices" => validated_vertices,
                "indices" => valid_indices,  # Now flat indices
                "colors" => validated_colors,
                "label" => label,
                "metadata" => get(mesh, "metadata", Dict{String, Any}()),
                "type" => get(mesh, "type", "unknown")
            )
            
            push!(validated_meshes, validated_mesh)
            log_debug("Successfully validated mesh: $label ($(length(validated_vertices)) vertices, $(length(valid_indices)) indices)", "EXPORT")
            
        catch e
            log_error("Error validating mesh $i", e)
            continue
        end
    end
    
    # Ensure we don't exceed mesh limits
    if length(validated_meshes) > MAX_MESHES
        log_debug("Limiting meshes from $(length(validated_meshes)) to $(MAX_MESHES)", "EXPORT")
        validated_meshes = validated_meshes[1:MAX_MESHES]
    end
    
    return validated_meshes
end

"""
Convert meshes to optimized binary format with compression
"""
function meshes_to_optimized_binary(meshes::Vector{Dict{String, Any}})
    log_debug("Converting $(length(meshes)) meshes to EXACT WORKING binary format", "EXPORT")
    
    buffer = IOBuffer()
    
    try
        # === EXACT WORKING FORMAT HEADER ===
        # NO VERSION NUMBER - Android parser doesn't expect it!
        
        # Write mesh count directly (this is what Android reads first)
        write(buffer, UInt32(length(meshes)))  
        
        log_debug("Working binary header: mesh_count=$(length(meshes)) (NO version)", "EXPORT")
        
        for (i, mesh) in enumerate(meshes)
            # Extract mesh data
            vertices = mesh["vertices"]
            indices = mesh["indices"]  # Should already be flat from validation
            colors = mesh["colors"]
            label = mesh["label"]
            
            log_debug("Processing mesh $i: $(length(vertices)) vertices, $(length(indices)) indices", "EXPORT")
            
            # === EXACT WORKING MESH HEADER FORMAT ===
            # Android parser expects this EXACT sequence from your working version:
            
            # 1. Vertex count (UInt32)
            write(buffer, UInt32(length(vertices)))
            log_debug("  Wrote vertex count: $(length(vertices))", "EXPORT")
            
            # 2. Index count (UInt32) 
            write(buffer, UInt32(length(indices)))
            log_debug("  Wrote index count: $(length(indices))", "EXPORT")
            
            # 3. Color directly (NO mesh type field!) - 4 × Float32: R, G, B, A
            primary_color = isempty(colors) ? (0.7f0, 0.7f0, 0.7f0, 1.0f0) : colors[1]
            
            # Ensure valid color values (Android crashes on NaN/Inf)
            r = isfinite(Float32(primary_color[1])) ? clamp(Float32(primary_color[1]), 0.0f0, 1.0f0) : 0.7f0
            g = isfinite(Float32(primary_color[2])) ? clamp(Float32(primary_color[2]), 0.0f0, 1.0f0) : 0.7f0  
            b = isfinite(Float32(primary_color[3])) ? clamp(Float32(primary_color[3]), 0.0f0, 1.0f0) : 0.7f0
            a = isfinite(Float32(primary_color[4])) ? clamp(Float32(primary_color[4]), 0.0f0, 1.0f0) : 1.0f0
            
            write(buffer, r)  # R
            write(buffer, g)  # G  
            write(buffer, b)  # B
            write(buffer, a)  # A
            log_debug("  Wrote color: RGBA($(r), $(g), $(b), $(a))", "EXPORT")
            
            # 4. Label string (UInt32 length + data) - Same as working version
            label_bytes = Vector{UInt8}(label)
            if length(label_bytes) > 255
                label_bytes = label_bytes[1:255]  # Truncate long labels
                label = String(label_bytes)
            end
            
            write(buffer, UInt32(length(label_bytes)))  # UInt32 length
            write(buffer, label_bytes)
            log_debug("  Wrote label: '$(label)' ($(length(label_bytes)) bytes)", "EXPORT")
            
            # === EXACT WORKING VERTEX DATA FORMAT ===
            # Android expects vertices as: Float32, Float32, Float32 (x, y, z) per vertex
            log_debug("  Writing $(length(vertices)) vertices...", "EXPORT")
            for (v_idx, vertex) in enumerate(vertices)
                if length(vertex) >= 3
                    # Validate coordinates (Android crashes on NaN/Inf)
                    x = isfinite(Float64(vertex[1])) ? Float32(vertex[1]) : 0.0f0
                    y = isfinite(Float64(vertex[2])) ? Float32(vertex[2]) : 0.0f0  
                    z = isfinite(Float64(vertex[3])) ? Float32(vertex[3]) : 0.0f0
                    
                    write(buffer, x)  # X coordinate
                    write(buffer, y)  # Y coordinate  
                    write(buffer, z)  # Z coordinate
                    
                    # Debug first few vertices
                    if v_idx <= 3
                        log_debug("    Vertex $(v_idx): ($(x), $(y), $(z))", "EXPORT")
                    end
                else
                    log_debug("    WARNING: Vertex $(v_idx) has insufficient coordinates, padding with zeros", "EXPORT")
                    write(buffer, Float32(0.0))  # X
                    write(buffer, Float32(0.0))  # Y
                    write(buffer, Float32(0.0))  # Z
                end
            end
            
            # === EXACT WORKING INDEX DATA FORMAT ===
            # Android expects indices as: UInt16, UInt16, UInt16, ... (flat array)
            log_debug("  Writing $(length(indices)) indices...", "EXPORT")
            for (i_idx, index) in enumerate(indices)
                # Validate index bounds
                validated_index = clamp(UInt16(index), UInt16(0), UInt16(length(vertices) - 1))
                write(buffer, validated_index)
                
                # Debug first few indices
                if i_idx <= 6
                    log_debug("    Index $(i_idx): $(validated_index)", "EXPORT")
                end
            end
            
            # === NO PER-VERTEX COLOR FLAG ===
            # Your working version doesn't have this!
            # Don't write: write(buffer, UInt8(has_vertex_colors ? 1 : 0))
            
            log_debug("✓ Successfully wrote EXACT WORKING mesh $(i)", "EXPORT")
            
            # Check size limits
            if position(buffer) > MAX_BINARY_SIZE
                log_debug("Binary size limit exceeded, truncating at mesh $i", "EXPORT")
                break
            end
        end
        
        result = take!(buffer)
        log_debug("Generated EXACT WORKING binary: $(length(result)) bytes", "EXPORT")
        
        # === WORKING FORMAT VALIDATION ===
        # Verify the format matches your working version exactly
        if length(result) >= 4
            mesh_count = reinterpret(UInt32, result[1:4])[1]
            log_debug("Working format validation: mesh_count=$(mesh_count)", "EXPORT")
            
            if mesh_count != length(meshes)
                log_debug("WARNING: Working format validation failed!", "EXPORT")
            else
                log_debug("✓ Working format validation passed", "EXPORT")
            end
        end
        
        return result
        
    catch e
        log_error("Error in EXACT WORKING binary conversion", e)
        return create_error_mesh_binary()
    end
end

"""
Verify binary data integrity
"""
function verify_binary_data_integrity(data::Vector{UInt8})
    try
        if length(data) < 8  # Minimum header size
            return false
        end
        
        pos = 1
        
        # Read header
        version = reinterpret(UInt32, data[pos:pos+3])[1]
        pos += 4
        
        if version != 1
            log_debug("Unsupported binary format version: $version", "EXPORT")
            return false
        end
        
        mesh_count = reinterpret(UInt32, data[pos:pos+3])[1]
        pos += 4
        
        if mesh_count == 0 || mesh_count > MAX_MESHES
            log_debug("Invalid mesh count: $mesh_count", "EXPORT")
            return false
        end
        
        # Verify each mesh
        for i in 1:mesh_count
            if pos + 8 > length(data)
                log_debug("Insufficient data for mesh $i header", "EXPORT")
                return false
            end
            
            vertex_count = reinterpret(UInt32, data[pos:pos+3])[1]
            pos += 4
            index_count = reinterpret(UInt32, data[pos:pos+3])[1]
            pos += 4
            
            if vertex_count > MAX_VERTICES_PER_MESH || index_count > MAX_INDICES_PER_MESH
                log_debug("Mesh $i exceeds limits: vertices=$vertex_count, indices=$index_count", "EXPORT")
                return false
            end
            
            # Skip mesh type
            if pos + 2 > length(data)
                return false
            end
            type_length = reinterpret(UInt16, data[pos:pos+1])[1]
            pos += 2 + type_length
            
            # Skip primary color (16 bytes)
            pos += 16
            
            # Skip label
            if pos + 1 > length(data)
                return false
            end
            label_length = data[pos]
            pos += 1 + label_length
            
            # Calculate required data size
            vertex_data_size = vertex_count * 12  # 3 floats × 4 bytes
            index_data_size = index_count * 2     # UInt16 × 2 bytes
            
            # Skip vertex and index data
            pos += vertex_data_size + index_data_size
            
            # Check vertex colors flag
            if pos + 1 > length(data)
                return false
            end
            has_vertex_colors = data[pos] != 0
            pos += 1
            
            if has_vertex_colors
                pos += vertex_count * 16  # 4 floats × 4 bytes per vertex
            end
            
            if pos > length(data)
                log_debug("Mesh $i data exceeds buffer size", "EXPORT")
                return false
            end
        end
        
        log_debug("Binary data verification passed: $(mesh_count) meshes", "EXPORT")
        return true
        
    catch e
        log_error("Binary data verification failed", e)
        return false
    end
end

"""
Create empty binary mesh for edge cases
"""
function create_empty_binary_mesh()
    buffer = IOBuffer()
    write(buffer, UInt32(1))  # Version
    write(buffer, UInt32(0))  # Zero meshes
    return take!(buffer)
end

"""
Create error mesh in binary format
"""
function create_error_mesh_binary()
    buffer = IOBuffer()
    
    # Working format header - NO VERSION NUMBER
    write(buffer, UInt32(1))  # One mesh
    
    # Working format error triangle mesh
    write(buffer, UInt32(3))  # 3 vertices
    write(buffer, UInt32(3))  # 3 indices
    
    # Color directly (NO mesh type!) - Working format
    write(buffer, Float32(1.0))  # R
    write(buffer, Float32(0.0))  # G
    write(buffer, Float32(0.0))  # B
    write(buffer, Float32(1.0))  # A
    
    # Label - Working format (UInt32 length)
    label = "Error"
    write(buffer, UInt32(length(label)))
    write(buffer, Vector{UInt8}(label))
    
    # Vertices (small triangle) - Working format
    write(buffer, Float32(0.0))   # V1: X, Y, Z
    write(buffer, Float32(0.0))
    write(buffer, Float32(0.0))
    
    write(buffer, Float32(0.1))   # V2: X, Y, Z
    write(buffer, Float32(0.0))
    write(buffer, Float32(0.0))
    
    write(buffer, Float32(0.0))   # V3: X, Y, Z
    write(buffer, Float32(0.1))
    write(buffer, Float32(0.0))
    
    # Indices - Working format
    write(buffer, UInt16(0))
    write(buffer, UInt16(1))
    write(buffer, UInt16(2))
    
    # NO per-vertex color flag in working format!
    
    return take!(buffer)
end

println("✓ Code Generation & Binary Export Module Loaded")
println("  - Advanced algorithm code generation with gesture metadata")
println("  - Training code with geometric optimization")
println("  - Evaluation code with hyperplane validation")
println("  - Optimized binary mesh export with compression")
println("  - Comprehensive validation and integrity checking")
println("Ready for Message 7: HTTP Handlers & Complete Integration...")

# Server configuration
const SERVER_PORT = 8000
const SERVER_HOST = "192.168.0.195"

"""
Start the VR-ML backend HTTP server
"""
function start_vr_ml_server()
    println("🚀 Starting VR-ML Backend Server...")
    println("📡 Host: $SERVER_HOST")
    println("🔌 Port: $SERVER_PORT")
    println("🌐 URL: http://$SERVER_HOST:$SERVER_PORT")
    
    # Define HTTP routes
    router = HTTP.Router()
    
    # Health check endpoint
    HTTP.register!(router, "GET", "/health", handle_health_check)
    
    # CSV upload and processing
    HTTP.register!(router, "POST", "/upload-csv", handle_csv_upload)
    # Proper visualization data endpoint (returns binary)
    HTTP.register!(router, "POST", "/visualize_data", handle_visualize_data)
    # Legacy endpoint for compatibility
    
    # VR gesture processing
    HTTP.register!(router, "POST", "/process-gesture", handle_gesture_processing)
    
    # Get current algorithm state
    HTTP.register!(router, "GET", "/algorithm-state", handle_get_algorithm_state)
    
    # Export meshes for VR
    HTTP.register!(router, "GET", "/export-meshes", handle_export_meshes)
    
    # Generate algorithm code
    HTTP.register!(router, "GET", "/generate-code", handle_generate_code)
    
    # Reset system state
    HTTP.register!(router, "POST", "/reset", handle_reset_state)
    
    # Start server
    try
        HTTP.serve(cors_handler(router), SERVER_HOST, SERVER_PORT; verbose=false)
    catch e
        log_error("Failed to start HTTP server", e)
        return false
    end
end

# =====================================================
# HTTP ENDPOINT HANDLERS
# =====================================================
function cors_handler(handler)
    return function(req::HTTP.Request)
        # Set CORS headers
        headers = [
            "Access-Control-Allow-Origin" => "*",
            "Access-Control-Allow-Methods" => "GET, POST, PUT, DELETE, OPTIONS",
            "Access-Control-Allow-Headers" => "Content-Type, Authorization",
            "Access-Control-Max-Age" => "86400"
        ]
        
        # Handle preflight OPTIONS requests
        if req.method == "OPTIONS"
            return HTTP.Response(200, headers, "")
        end
        
        # Process the actual request
        try
            response = handler(req)
            # Add CORS headers to the response
            for (key, value) in headers
                HTTP.setheader(response, key => value)
            end
            return response
        catch e
            # Handle errors and still add CORS headers
            error_response = HTTP.Response(500, headers, "Internal Server Error")
            return error_response
        end
    end
end

"""
Health check endpoint
"""
function handle_health_check(request::HTTP.Request)
    response_data = Dict(
        "status" => "healthy",
        "timestamp" => time(),
        "version" => "1.0.0",
        "data_points" => length(ML_STATE.curve_points),
        "hyperplanes" => length(ML_STATE.hyperplanes),
        "support_vectors" => length(ML_STATE.support_vectors),
        "gestures_processed" => length(ML_STATE.gesture_history)
    )
    
    return HTTP.Response(200, JSON3.write(response_data))
end

"""
Handle CSV file upload and processing
"""
function handle_csv_upload(request::HTTP.Request)
    try
        log_debug("Received CSV upload request", "UPLOAD")
        
        # Get content type to check if it's multipart
        content_type = HTTP.header(request, "Content-Type", "")
        log_debug("Content-Type: $content_type", "UPLOAD")
        
        csv_content = ""
        
        if contains(content_type, "multipart/form-data")
            # Parse multipart form data using the proper method from old code
            log_debug("Parsing multipart form data", "UPLOAD")
            
            # Extract boundary from content type
            boundary_match = match(r"boundary=([^;,\s]+)", content_type)
            if boundary_match === nothing
                log_debug("No boundary found in multipart data", "UPLOAD")
                return HTTP.Response(400, JSON3.write(Dict(
                    "success" => false,
                    "message" => "Invalid multipart form data - no boundary"
                )))
            end
            
            boundary = "--" * boundary_match.captures[1]
            log_debug("Using boundary: $boundary", "UPLOAD")
            
            # Parse the multipart body
            body_string = String(request.body)
            parts = split(body_string, boundary)
            
            # Process each part (skip first and last which are empty/boundary markers)
            for (i, part) in enumerate(parts)
                if i == 1 || i == length(parts)
                    continue  # Skip boundary markers
                end
                
                if isempty(strip(part))
                    continue
                end
                
                log_debug("Processing part $i", "UPLOAD")
                
                # Find the double newline that separates headers from content
                header_end = findfirst("\r\n\r\n", part)
                if header_end === nothing
                    header_end = findfirst("\n\n", part)
                end
                if header_end === nothing
                    log_debug("No header separator found in part $i", "UPLOAD")
                    continue
                end
                
                headers_text = part[1:header_end[1]-1]
                content = part[header_end[end]+1:end]
                
                # Remove any trailing carriage returns/newlines and boundary markers
                content = rstrip(content, ['\r', '\n', '-'])
                
                log_debug("Part $i headers: $headers_text", "UPLOAD")
                log_debug("Part $i content length: $(length(content))", "UPLOAD")
                
                # Check if this part contains a file (has filename in Content-Disposition)
                if contains(headers_text, "Content-Disposition") && contains(headers_text, "filename")
                    log_debug("Found file part", "UPLOAD")
                    csv_content = content
                    break
                end
            end
            
            if isempty(csv_content)
                log_debug("No CSV content found in multipart data", "UPLOAD")
                return HTTP.Response(400, JSON3.write(Dict(
                    "success" => false,
                    "message" => "No CSV file found in multipart data"
                )))
            end
            
        else
            # Assume raw CSV data
            log_debug("Treating as raw CSV data", "UPLOAD")
            csv_content = String(request.body)
        end
        
        # Write CSV content to temporary file
        temp_file = "temp_upload.csv"
        write(temp_file, csv_content)
        
        # Show first few lines of CSV for debugging
        csv_lines = split(csv_content, '\n')
        log_debug("CSV preview (first 3 lines):", "UPLOAD")
        for i in 1:min(3, length(csv_lines))
            if !isempty(strip(csv_lines[i]))
                log_debug("  Line $i: $(csv_lines[i])", "UPLOAD")
            end
        end
        
        # Process the CSV
        success = process_csv_file!(ML_STATE, temp_file)
        
        if success
            # Analyze patterns
            analyze_success = analyze_geometric_patterns!(ML_STATE)
            
            # Generate points
            points_success = generate_points_from_csv!(ML_STATE)
            
            # Generate data meshes from the points
            if points_success && !isempty(ML_STATE.curve_points)
                log_debug("Generating data meshes for visualization", "MESH")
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
                    log_debug("Created data mesh with $(length(mesh_data.vertices)) vertices", "MESH")
                catch e
                    log_error("Error creating data meshes", e)
                end
            end
            debug_binary_data = debug_binary_export(ML_STATE)
            
            response_data = Dict(
                "success" => true,
                "message" => "CSV processed successfully",
                "data_points" => length(ML_STATE.curve_points),
                "geometric_form" => ML_STATE.geometric_form,
                "patterns" => Dict(
                    "dimensions" => get(ML_STATE.geometric_patterns, "dimensions", 0),
                    "structure" => get(ML_STATE.geometric_patterns, "primary_structure", "unknown"),
                    "complexity" => get(ML_STATE.geometric_patterns, "complexity_hint", "unknown")
                )
            )
        else
            response_data = Dict(
                "success" => false,
                "message" => "Failed to process CSV file"
            )
        end
        
        # Clean up temp file
        try
            rm(temp_file)
        catch
        end
        
        return HTTP.Response(200, JSON3.write(response_data))
        
    catch e
        log_error("Error in CSV upload handler", e)
        error_response = Dict(
            "success" => false,
            "message" => "Internal server error: $(string(e))"
        )
        return HTTP.Response(500, JSON3.write(error_response))
    end
end

"""
Handle VR gesture processing
"""
function handle_gesture_processing(request::HTTP.Request)
    try
        # Parse JSON request body
        gesture_data = JSON3.read(String(request.body))
        
        # Parse VR gesture
        gesture = parse_vr_gesture(gesture_data)
        
        if gesture === nothing
            error_response = Dict(
                "success" => false,
                "message" => "Invalid gesture data"
            )
            return HTTP.Response(400, JSON3.write(error_response))
        end
        
        # Process the gesture
        success = process_gesture!(ML_STATE, gesture)
        
        response_data = Dict(
            "success" => success,
            "gesture_id" => gesture.id,
            "gesture_type" => string(gesture.type),
            "algorithm_state" => Dict(
                "hyperplanes" => length(ML_STATE.hyperplanes),
                "support_vectors" => length(ML_STATE.support_vectors),
                "margins" => length(ML_STATE.margins),
                "algorithm_meshes" => length(ML_STATE.algorithm_meshes)
            )
        )
        
        if success
            response_data["message"] = "Gesture processed successfully"
        else
            response_data["message"] = "Gesture processing failed"
        end
        
        return HTTP.Response(200, JSON3.write(response_data))
        
    catch e
        log_error("Error in gesture processing handler", e)
        error_response = Dict(
            "success" => false,
            "message" => "Internal server error: $(string(e))"
        )
        return HTTP.Response(500, JSON3.write(error_response))
    end
end

"""
Get current algorithm state
"""
function handle_get_algorithm_state(request::HTTP.Request)
    try
        hyperplanes_info = []
        for (i, hp) in enumerate(ML_STATE.hyperplanes)
            push!(hyperplanes_info, Dict(
                "id" => hp["id"],
                "normal" => hp["normal"],
                "position" => hp["position"],
                "separation_quality" => get(hp, "separation_quality", Dict())
            ))
        end
        
        response_data = Dict(
            "data_points" => length(ML_STATE.curve_points),
            "geometric_form" => ML_STATE.geometric_form,
            "hyperplanes" => hyperplanes_info,
            "support_vectors" => ML_STATE.support_vectors,
            "margins" => ML_STATE.margins,
            "algorithm_meshes" => length(ML_STATE.algorithm_meshes),
            "gestures_processed" => length(ML_STATE.gesture_history),
            "algorithm_type" => string(ML_STATE.algorithm_type),
            "is_trained" => ML_STATE.is_trained,
            "accuracy" => ML_STATE.accuracy
        )
        
        return HTTP.Response(200, JSON3.write(response_data))
        
    catch e
        log_error("Error in get algorithm state handler", e)
        error_response = Dict(
            "success" => false,
            "message" => "Internal server error: $(string(e))"
        )
        return HTTP.Response(500, JSON3.write(error_response))
    end
end

function generate_advanced_training_code(state::UnifiedMLState)
    code_lines = String[]
    
    # Header
    push!(code_lines, "# =" * "="^50)
    push!(code_lines, "# GESTURE-BUILT TRAINING CODE")
    push!(code_lines, "# Generated from VR spatial programming")
    push!(code_lines, "# Creation time: $(Dates.format(now(), "yyyy-mm-dd HH:MM:SS"))")
    push!(code_lines, "# =" * "="^50)
    push!(code_lines, "")
    
    # Required imports
    push!(code_lines, "using GeometricAI")
    push!(code_lines, "using GeometricAI.GeometricNeuralNetwork")
    push!(code_lines, "using GeometricAI.GeometricBackprop")
    push!(code_lines, "using GeometricAI.GeometricOptimizers")
    push!(code_lines, "")
    
    # Training function
    push!(code_lines, "function train_gesture_svm(data, targets; epochs=100)")
    push!(code_lines, "    # Create geometric neural network layers")
    push!(code_lines, "    layers = [")
    
    # Add gesture-specific layers based on state
    if !isempty(state.hyperplanes)
        push!(code_lines, "        # Hyperplane layers from VR gestures")
        push!(code_lines, "        ManifoldLinearLayer($(length(state.curve_points) > 0 ? 3 : 2), 10),")
        push!(code_lines, "        GeometricReLU(),")
    end
    
    if !isempty(state.support_vectors)
        push!(code_lines, "        # Support vector emphasis layer")
        push!(code_lines, "        ManifoldLinearLayer(10, 5),")
        push!(code_lines, "        GeometricReLU(),")
    end
    
    push!(code_lines, "        # Output layer")
    push!(code_lines, "        ManifoldLinearLayer($(!isempty(state.support_vectors) ? 5 : 10), 1)")
    push!(code_lines, "    ]")
    push!(code_lines, "")
    
    # Optimizer configuration based on gestures
    kernel_type = get(state.kernel_params, "kernel_type", "rbf")
    push!(code_lines, "    # Optimizer configured by VR gestures")
    push!(code_lines, "    optimizer = RiemannianAdamManifold(0.01)")
    push!(code_lines, "")
    
    # Register parameters
    push!(code_lines, "    # Register layer parameters")
    push!(code_lines, "    for (i, layer) in enumerate(layers)")
    push!(code_lines, "        if isa(layer, ManifoldLinearLayer)")
    push!(code_lines, "            register_parameters!(optimizer, layer, \"layer_\$i\")")
    push!(code_lines, "        end")
    push!(code_lines, "    end")
    push!(code_lines, "")
    
    # Training loop
    push!(code_lines, "    # Training with geometric backpropagation")
    push!(code_lines, "    losses = train_with_optimizer!(layers, optimizer, data, targets, epochs)")
    push!(code_lines, "    ")
    push!(code_lines, "    return layers, losses")
    push!(code_lines, "end")
    
    return join(code_lines, "\n")
end

"""
Export meshes in binary format for VR
"""
function handle_export_meshes(request::HTTP.Request)
    try
        # Export unified meshes
        binary_data = export_unified_meshes_binary(ML_STATE)
        
        # Return binary data with appropriate headers
        headers = [
            "Content-Type" => "application/octet-stream",
            "Content-Length" => string(length(binary_data)),
            "Content-Disposition" => "attachment; filename=vr_meshes.bin"
        ]
        
        return HTTP.Response(200, headers, binary_data)
        
    catch e
        log_error("Error in export meshes handler", e)
        error_response = Dict(
            "success" => false,
            "message" => "Internal server error: $(string(e))"
        )
        return HTTP.Response(500, JSON3.write(error_response))
    end
end

"""
Generate algorithm code
"""
function handle_generate_code(request::HTTP.Request)
    try
        # Generate algorithm code
        algorithm_code = generate_advanced_svm_algorithm_code(ML_STATE)
        
        response_data = Dict(
            "success" => true,
            "algorithm_code" => algorithm_code,
            "code_stats" => get(ML_STATE.csv_metadata, "code_statistics", Dict()),
            "hyperplanes" => length(ML_STATE.hyperplanes),
            "support_vectors" => length(ML_STATE.support_vectors),
            "gestures_used" => length(ML_STATE.gesture_history)
        )
        
        return HTTP.Response(200, JSON3.write(response_data))
        
    catch e
        log_error("Error in generate code handler", e)
        error_response = Dict(
            "success" => false,
            "message" => "Internal server error: $(string(e))"
        )
        return HTTP.Response(500, JSON3.write(error_response))
    end
end

"""
Reset system state
"""
function handle_reset_state(request::HTTP.Request)
    try
        # Reset ML_STATE to initial values
        global ML_STATE
        ML_STATE.raw_csv_data = DataFrame()
        ML_STATE.csv_metadata = Dict{String, Any}()
        ML_STATE.curve_points = Multivector{3}[]
        ML_STATE.labels = Int[]
        ML_STATE.class_names = String[]
        ML_STATE.geometric_form = "point_cloud"
        ML_STATE.geometric_patterns = Dict{String, Any}()
        ML_STATE.data_meshes = Dict{String, Any}[]
        ML_STATE.hyperplanes = Dict{String, Any}[]
        ML_STATE.support_vectors = Int[]
        ML_STATE.margins = Float64[]
        ML_STATE.kernel_params = Dict{String, Float64}()
        ML_STATE.algorithm_meshes = Dict{String, Any}[]
        ML_STATE.algorithm_code = ""
        ML_STATE.training_code = ""
        ML_STATE.is_trained = false
        ML_STATE.accuracy = 0.0
        ML_STATE.training_metrics = Dict{String, Any}()
        ML_STATE.gesture_history = VRGesture[]
        ML_STATE.last_updated = time()
        ML_STATE.combined_meshes = Dict{String, Any}[]
        ML_STATE.visualization_mode = "data_only"
        
        response_data = Dict(
            "success" => true,
            "message" => "System state reset successfully"
        )
        
        return HTTP.Response(200, JSON3.write(response_data))
        
    catch e
        log_error("Error in reset state handler", e)
        error_response = Dict(
            "success" => false,
            "message" => "Internal server error: $(string(e))"
        )
        return HTTP.Response(500, JSON3.write(error_response))
    end
end

# =====================================================
# SERVER STARTUP
# =====================================================

println("✓ HTTP Server Module Loaded")
println("  - REST API endpoints configured")
println("  - CORS middleware enabled")
println("  - Binary mesh export ready")
println("  - VR gesture processing API ready")
println("")
println("🎯 To start the server, run:")
println("   julia> start_vr_ml_server()")
println("")
println("📡 Available endpoints:")
println("   GET  /health              - Server health check")
println("   POST /upload-csv          - Upload and process CSV data")
println("   POST /process-gesture     - Process VR gesture")
println("   GET  /algorithm-state     - Get current algorithm state")
println("   GET  /export-meshes       - Export VR meshes (binary)")
println("   GET  /generate-code       - Generate algorithm code")
println("   POST /reset               - Reset system state")

# Add this debugging function to your backend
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

include("debug_function.jl")
include("proper_visualize_data.jl")
