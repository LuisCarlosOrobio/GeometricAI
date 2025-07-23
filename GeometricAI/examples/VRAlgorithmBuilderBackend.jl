# VRAlgorithmBuilderBackend.jl - Enhanced with visual mesh generation
# Runs on port 8001, communicates with VR frontend for gesture-based algorithm building
# Now generates visual meshes for hyperplanes, margins, and support vectors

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

# Import from GeometricAI library (assuming same structure as visualization backend)
using GeometricAI
using GeometricAI.GeometricManifolds
using GeometricAI.GeometricNeuralNetwork
using GeometricAI.GeometricVisualization
using GeometricAI.LieGroups
using GeometricAI.GeometricOptimizers

# =====================================================
# VR Gesture Data Structures (MOVED UP)
# =====================================================

struct VRGesture
    id::String
    type::Symbol  # :hyperplane_cut, :margin_adjust, :support_vector_select, :kernel_shape
    position::Vector{Float64}  # 3D position in VR space
    orientation::Vector{Float64}  # Quaternion [x,y,z,w]
    magnitude::Float64  # Gesture intensity/size
    duration::Float64  # How long the gesture lasted
    timestamp::Float64  # When it occurred
    metadata::Dict{String, Any}  # Additional gesture-specific data
end

mutable struct VRAlgorithmState
    algorithm_type::Symbol
    curve_points::Vector{Multivector{3}}
    labels::Vector{Int}
    class_names::Vector{String}
    
    # Algorithm components built by gestures
    hyperplanes::Vector{Dict{String, Any}}
    support_vectors::Vector{Int}
    margins::Vector{Float64}
    kernel_params::Dict{String, Float64}
    
    # Visual mesh data for VR rendering
    algorithm_meshes::Vector{Dict{String, Any}}
    
    # Generated code
    algorithm_code::String
    training_code::String
    
    # Training state
    is_trained::Bool
    accuracy::Float64
    training_metrics::Dict{String, Any}
    
    # Gesture history
    gesture_history::Vector{VRGesture}
    last_updated::Float64
end

# Initialize empty algorithm state
function VRAlgorithmState()
    VRAlgorithmState(
        :geometric_curve_svm,
        Multivector{3}[],
        Int[],
        String[],
        Dict{String, Any}[],
        Int[],
        Float64[],
        Dict{String, Float64}(),
        Dict{String, Any}[],  # algorithm_meshes
        "",
        "",
        false,
        0.0,
        Dict{String, Any}(),
        VRGesture[],
        time()
    )
end

# Global algorithm state
const ALGORITHM_STATE = VRAlgorithmState()

# =====================================================
# Helper Functions for Geometric Operations
# =====================================================

function rotation_from_quaternion(q::SVector{4})
    """Convert quaternion [x,y,z,w] to rotation matrix"""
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

# =====================================================
# Visual Mesh Generation Functions
# =====================================================

function generate_hyperplane_mesh(hyperplane::Dict{String, Any}, bounds::Vector{Float64} = [-2.0, 2.0, -2.0, 2.0])
    """Generate a visual mesh for a hyperplane within given bounds"""
    normal = hyperplane["normal"]
    offset = hyperplane["offset"]
    position = hyperplane["position"]
    
    # Create a plane mesh perpendicular to the normal
    # Use the normal to create a coordinate system
    n = normalize(normal)
    
    # Find two orthogonal vectors to the normal
    if abs(n[1]) < 0.9
        u = normalize(cross(n, [1.0, 0.0, 0.0]))
    else
        u = normalize(cross(n, [0.0, 1.0, 0.0]))
    end
    v = normalize(cross(n, u))
    
    # Create plane vertices around the position
    plane_size = 1.5  # Size of the visual plane
    vertices = Vector{Float64}[]
    
    # Generate a grid of vertices for the plane
    grid_size = 10
    for i in -grid_size:grid_size
        for j in -grid_size:grid_size
            local_u = (i / grid_size) * plane_size
            local_v = (j / grid_size) * plane_size
            
            # Calculate world position
            world_pos = position + local_u * u + local_v * v
            push!(vertices, [world_pos[1], world_pos[2], world_pos[3]])
        end
    end
    
    # Generate indices for triangulation
    indices = UInt16[]
    for i in 0:(2*grid_size-1)
        for j in 0:(2*grid_size-1)
            # Create two triangles for each quad
            base_idx = i * (2*grid_size + 1) + j
            
            # First triangle
            push!(indices, base_idx)
            push!(indices, base_idx + 1)
            push!(indices, base_idx + (2*grid_size + 1))
            
            # Second triangle
            push!(indices, base_idx + 1)
            push!(indices, base_idx + (2*grid_size + 1) + 1)
            push!(indices, base_idx + (2*grid_size + 1))
        end
    end
    
    # Create mesh with semi-transparent blue color for hyperplane
    mesh = Dict{String, Any}(
        "vertices" => vertices,
        "indices" => indices,
        "color" => [0.2, 0.6, 1.0, 0.3],  # Semi-transparent blue
        "label" => "Hyperplane_$(hyperplane["gesture_id"])",
        "metadata" => Dict{String, Any}(
            "type" => "hyperplane",
            "gesture_id" => hyperplane["gesture_id"],
            "normal" => normal,
            "offset" => offset
        )
    )
    
    return mesh
end

function generate_margin_visualization(hyperplane::Dict{String, Any}, margin_scale::Float64)
    """Generate visual representation of SVM margins"""
    meshes = []
    
    normal = normalize(hyperplane["normal"])
    position = hyperplane["position"]
    
    # Create two parallel planes for the margin boundaries
    margin_distance = margin_scale * 0.1  # Scale margin for visualization
    
    for (side, color, alpha) in [(1, [1.0, 0.8, 0.2], 0.2), (-1, [1.0, 0.8, 0.2], 0.2)]
        margin_position = position + side * margin_distance * normal
        
        # Create margin plane mesh (similar to hyperplane but smaller and different color)
        margin_mesh = generate_hyperplane_mesh(
            Dict{String, Any}(
                "normal" => normal,
                "offset" => -dot(normal, margin_position),
                "position" => margin_position,
                "gesture_id" => hyperplane["gesture_id"] * "_margin_$side"
            )
        )
        
        # Update color and metadata
        margin_mesh["color"] = [color[1], color[2], color[3], alpha]
        margin_mesh["label"] = "Margin_$(hyperplane["gesture_id"])_$side"
        margin_mesh["metadata"]["type"] = "margin"
        margin_mesh["metadata"]["margin_side"] = side
        margin_mesh["metadata"]["margin_scale"] = margin_scale
        
        push!(meshes, margin_mesh)
    end
    
    return meshes
end

function generate_support_vector_mesh(point::Vector{Float64}, index::Int)
    """Generate a highlighted mesh for support vectors"""
    # Create a sphere around the support vector point
    vertices = Vector{Float64}[]
    indices = UInt16[]
    
    sphere_radius = 0.05  # Larger than normal points
    sphere_resolution = 12
    
    # Generate sphere vertices using spherical coordinates
    for i in 0:sphere_resolution
        theta = (i / sphere_resolution) * π
        for j in 0:(2*sphere_resolution)
            phi = (j / (2*sphere_resolution)) * 2π
            
            x = point[1] + sphere_radius * sin(theta) * cos(phi)
            y = point[2] + sphere_radius * sin(theta) * sin(phi)
            z = point[3] + sphere_radius * cos(theta)
            
            push!(vertices, [x, y, z])
        end
    end
    
    # Generate sphere indices
    for i in 0:(sphere_resolution-1)
        for j in 0:(2*sphere_resolution-1)
            base = i * (2*sphere_resolution + 1) + j
            next_row = (i + 1) * (2*sphere_resolution + 1) + j
            
            # First triangle
            push!(indices, base)
            push!(indices, next_row)
            push!(indices, base + 1)
            
            # Second triangle
            push!(indices, base + 1)
            push!(indices, next_row)
            push!(indices, next_row + 1)
        end
    end
    
    mesh = Dict{String, Any}(
        "vertices" => vertices,
        "indices" => indices,
        "color" => [1.0, 0.0, 1.0, 0.8],  # Bright magenta
        "label" => "Support_Vector_$index",
        "metadata" => Dict{String, Any}(
            "type" => "support_vector",
            "point_index" => index,
            "position" => point
        )
    )
    
    return mesh
end

function generate_decision_boundary_mesh(state::VRAlgorithmState)
    """Generate the current decision boundary based on all hyperplanes"""
    if isempty(state.hyperplanes)
        return nothing
    end
    
    # For now, create a mesh that shows the intersection of all hyperplanes
    # This is a simplified version - in practice, this would involve more complex geometry
    
    # Use the first hyperplane as the primary decision boundary
    primary_hyperplane = state.hyperplanes[1]
    
    decision_mesh = generate_hyperplane_mesh(primary_hyperplane)
    decision_mesh["color"] = [0.0, 1.0, 0.0, 0.5]  # Semi-transparent green
    decision_mesh["label"] = "Decision_Boundary"
    decision_mesh["metadata"]["type"] = "decision_boundary"
    
    return decision_mesh
end

# =====================================================
# Code Generation Functions (MOVED UP - needed before gesture processing)
# =====================================================

function regenerate_algorithm_code!(state::VRAlgorithmState)
    println("[CODEGEN] Regenerating algorithm code")
    
    # Generate algorithm structure code
    algorithm_code = generate_svm_algorithm_code(state)
    
    # Generate training code
    training_code = generate_training_code(state)
    
    # Update state
    state.algorithm_code = algorithm_code
    state.training_code = training_code
    
    println("  - Generated $(length(algorithm_code)) characters of algorithm code")
    println("  - Generated $(length(training_code)) characters of training code")
end

function generate_svm_algorithm_code(state::VRAlgorithmState)
    code_lines = String[]
    
    # Header
    push!(code_lines, "# Generated Geometric Curve SVM Algorithm")
    push!(code_lines, "# Created by VR gesture-based programming")
    push!(code_lines, "# Generated at: $(Dates.now())")
    push!(code_lines, "")
    
    # Algorithm initialization
    push!(code_lines, "# Initialize Geometric Curve SVM")
    push!(code_lines, "svm = GeometricCurveSVM(kernel_type=:geometric_rbf)")
    push!(code_lines, "")
    
    # Hyperplane definitions
    if !isempty(state.hyperplanes)
        push!(code_lines, "# Hyperplanes defined by VR cutting gestures")
        for (i, hyperplane) in enumerate(state.hyperplanes)
            normal = hyperplane["normal"]
            offset = hyperplane["offset"]
            
            push!(code_lines, "# Hyperplane $i")
            push!(code_lines, "normal_$i = [$(normal[1]), $(normal[2]), $(normal[3])]")
            push!(code_lines, "offset_$i = $offset")
            
            if haskey(hyperplane, "margin_scale")
                push!(code_lines, "margin_scale_$i = $(hyperplane["margin_scale"])")
            end
            
            push!(code_lines, "")
        end
    end
    
    # Support vector definitions
    if !isempty(state.support_vectors)
        push!(code_lines, "# Support vectors selected by VR pointing gestures")
        push!(code_lines, "support_vector_indices = [$(join(state.support_vectors, ", "))]")
        push!(code_lines, "")
    end
    
    # Kernel parameters
    if !isempty(state.kernel_params)
        push!(code_lines, "# Kernel parameters shaped by VR circular gestures")
        for (param, value) in state.kernel_params
            push!(code_lines, "svm.kernel_params[\"$param\"] = $value")
        end
        push!(code_lines, "")
    end
    
    # Algorithm assembly
    push!(code_lines, "# Assemble algorithm components")
    push!(code_lines, "initialize_svm!(svm, curve_points, labels)")
    
    return join(code_lines, "\n")
end

function generate_training_code(state::VRAlgorithmState)
    code_lines = String[]
    
    push!(code_lines, "# Training code for gesture-built SVM")
    push!(code_lines, "")
    
    # Training configuration
    push!(code_lines, "# Training configuration")
    push!(code_lines, "epochs = 100")
    push!(code_lines, "learning_rate = 0.01")
    push!(code_lines, "")
    
    # Optimizer setup
    push!(code_lines, "# Setup Riemannian optimizer")
    push!(code_lines, "optimizer = RiemannianAdamManifold(learning_rate)")
    push!(code_lines, "")
    
    # Training loop
    push!(code_lines, "# Training loop")
    push!(code_lines, "for epoch in 1:epochs")
    push!(code_lines, "    # Compute gradients based on VR-defined hyperplanes")
    push!(code_lines, "    # Update parameters using geometric optimization")
    push!(code_lines, "    # Evaluate performance")
    push!(code_lines, "end")
    
    return join(code_lines, "\n")
end

# =====================================================
# Main Gesture Dispatcher (MOVED UP)
# =====================================================

function process_gesture!(state::VRAlgorithmState, gesture::VRGesture)
    println("[GESTURE] Processing gesture type: $(gesture.type)")
    
    # Add to gesture history
    push!(state.gesture_history, gesture)
    state.last_updated = time()
    
    # Process based on gesture type
    if gesture.type == :hyperplane_cut
        process_hyperplane_cut_gesture!(state, gesture)
    elseif gesture.type == :hyperplane_move
        process_hyperplane_move_gesture!(state, gesture)
    elseif gesture.type == :hyperplane_rotate
        process_hyperplane_rotate_gesture!(state, gesture)
    elseif gesture.type == :margin_adjust
        process_margin_adjust_gesture!(state, gesture)
    elseif gesture.type == :support_vector_select
        process_support_vector_select_gesture!(state, gesture)
    elseif gesture.type == :kernel_shape
        process_kernel_shape_gesture!(state, gesture)
    else
        println("  - Unknown gesture type: $(gesture.type)")
    end
end

# Placeholder functions for missing gesture types
function process_hyperplane_move_gesture!(state::VRAlgorithmState, gesture::VRGesture)
    println("[GESTURE] Processing hyperplane move gesture")
    # Implementation would move existing hyperplane
end

function process_hyperplane_rotate_gesture!(state::VRAlgorithmState, gesture::VRGesture)
    println("[GESTURE] Processing hyperplane rotate gesture")
    # Implementation would rotate existing hyperplane
end

# =====================================================
# Data Loading Functions
# =====================================================

function load_curve_data_from_visualization_backend(mesh_data::Dict{String, Any})
    println("[DATA] Loading curve data from visualization backend")
    
    # Extract curve points from mesh data
    curve_points = Multivector{3}[]
    labels = Int[]
    
    # Parse mesh data structure
    if haskey(mesh_data, "points")
        points_data = mesh_data["points"]
        
        # Handle nested structure: points -> vertices -> position
        for mesh_entry in points_data
            if haskey(mesh_entry, "vertices")
                vertices = mesh_entry["vertices"]
                for vertex_data in vertices
                    if haskey(vertex_data, "position")
                        pos = vertex_data["position"]
                        if length(pos) >= 3
                            x, y, z = pos[1], pos[2], pos[3]
                            mv = safe_vector(Float64[x, y, z])
                            push!(curve_points, mv)
                            
                            # Extract label if available
                            label = get(vertex_data, "label", 1)
                            push!(labels, label)
                        end
                    end
                end
            else
                # Fallback: direct point structure
                if haskey(mesh_entry, "position")
                    pos = mesh_entry["position"]
                    if length(pos) >= 3
                        x, y, z = pos[1], pos[2], pos[3]
                        mv = safe_vector(Float64[x, y, z])
                        push!(curve_points, mv)
                        
                        label = get(mesh_entry, "label", 1)
                        push!(labels, label)
                    end
                end
            end
        end
    end
    
    # Update algorithm state
    ALGORITHM_STATE.curve_points = curve_points
    ALGORITHM_STATE.labels = labels
    
    # Extract class names if available
    if haskey(mesh_data, "class_names")
        ALGORITHM_STATE.class_names = mesh_data["class_names"]
    else
        # Generate default names
        unique_labels = unique(labels)
        ALGORITHM_STATE.class_names = ["Class_$i" for i in unique_labels]
    end
    
    println("  - Loaded $(length(curve_points)) curve points")
    println("  - Found $(length(unique(labels))) classes")
    
    return curve_points, labels
end

function safe_vector(components::Vector{Float64})
    # Validate and clamp components (same as in visualization backend)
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
        return mv
    catch e
        println("Error creating multivector: $(e)")
        return vector(Float64[0.0, 0.0, 0.0])
    end
end

function process_hyperplane_cut_gesture!(state::VRAlgorithmState, gesture::VRGesture)
    println("[GESTURE] Processing hyperplane cut gesture with visual feedback")
    
    # Convert gesture position and orientation to hyperplane
    cut_position = gesture.position
    cut_orientation = gesture.orientation  # [x,y,z,w] quaternion
    
    # Convert quaternion to rotation matrix
    quat = SVector{4}(cut_orientation)
    rotation_matrix = rotation_from_quaternion(quat)
    
    # Create hyperplane from cutting gesture
    hyperplane = Dict{String, Any}(
        "rotation" => rotation_matrix,
        "position" => cut_position,
        "normal" => rotation_matrix.matrix[:, 3],  # z-axis as normal
        "offset" => -dot(rotation_matrix.matrix[:, 3], cut_position),
        "gesture_id" => gesture.id,
        "timestamp" => gesture.timestamp
    )
    
    push!(state.hyperplanes, hyperplane)
    
    # NEW: Generate visual mesh for the hyperplane
    hyperplane_mesh = generate_hyperplane_mesh(hyperplane)
    push!(state.algorithm_meshes, hyperplane_mesh)
    
    println("  - Added hyperplane with normal: $(hyperplane["normal"])")
    println("  - Generated visual mesh with $(length(hyperplane_mesh["vertices"])) vertices")
    println("  - Total hyperplanes: $(length(state.hyperplanes))")
    
    # Update decision boundary visualization
    decision_mesh = generate_decision_boundary_mesh(state)
    if decision_mesh !== nothing
        # Remove old decision boundary and add new one
        filter!(mesh -> mesh["metadata"]["type"] != "decision_boundary", state.algorithm_meshes)
        push!(state.algorithm_meshes, decision_mesh)
    end
    
    # Trigger code regeneration
    regenerate_algorithm_code!(state)
end

function process_margin_adjust_gesture!(state::VRAlgorithmState, gesture::VRGesture)
    println("[GESTURE] Processing margin adjustment gesture with visual feedback")
    
    # Gesture magnitude controls margin width
    margin_scale = clamp(gesture.magnitude, 0.1, 5.0)
    
    # Apply to most recent hyperplane or all if no recent one
    if !isempty(state.hyperplanes)
        # Find hyperplane closest to gesture position
        closest_idx = 1
        min_distance = Inf
        
        for (i, hyperplane) in enumerate(state.hyperplanes)
            distance = norm(hyperplane["position"] - gesture.position)
            if distance < min_distance
                min_distance = distance
                closest_idx = i
            end
        end
        
        # Update margin for closest hyperplane
        state.hyperplanes[closest_idx]["margin_scale"] = margin_scale
        
        # NEW: Generate margin visualization
        margin_meshes = generate_margin_visualization(state.hyperplanes[closest_idx], margin_scale)
        
        # Remove old margin meshes for this hyperplane
        gesture_id = state.hyperplanes[closest_idx]["gesture_id"]
        filter!(mesh -> !(get(mesh["metadata"], "type", "") == "margin" && 
                         contains(get(mesh["label"], ""), gesture_id)), state.algorithm_meshes)
        
        # Add new margin meshes
        for margin_mesh in margin_meshes
            push!(state.algorithm_meshes, margin_mesh)
        end
        
        println("  - Adjusted margin for hyperplane $closest_idx to scale: $margin_scale")
        println("  - Generated $(length(margin_meshes)) margin visualization meshes")
    end
    
    # Store global margin if no specific hyperplane
    if isempty(state.margins)
        push!(state.margins, margin_scale)
    else
        state.margins[end] = margin_scale
    end
    
    regenerate_algorithm_code!(state)
end

function process_support_vector_select_gesture!(state::VRAlgorithmState, gesture::VRGesture)
    println("[GESTURE] Processing support vector selection with visual feedback")
    
    if isempty(state.curve_points)
        println("  - No curve points available for support vector selection")
        return
    end
    
    # Find closest curve point to gesture position
    gesture_pos = gesture.position
    closest_idx = 1
    min_distance = Inf
    
    for (i, curve_point) in enumerate(state.curve_points)
        point_3d = curve_point.components[2:4]
        distance = norm(point_3d - gesture_pos)
        
        if distance < min_distance
            min_distance = distance
            closest_idx = i
        end
    end
    
    # Add to support vectors if not already selected
    if !(closest_idx in state.support_vectors)
        push!(state.support_vectors, closest_idx)
        
        # NEW: Generate visual mesh for support vector
        point_3d = state.curve_points[closest_idx].components[2:4]
        support_vector_mesh = generate_support_vector_mesh(point_3d, closest_idx)
        push!(state.algorithm_meshes, support_vector_mesh)
        
        println("  - Added support vector at index: $closest_idx")
        println("  - Generated support vector visualization mesh")
        println("  - Total support vectors: $(length(state.support_vectors))")
    else
        println("  - Point $closest_idx already selected as support vector")
    end
    
    regenerate_algorithm_code!(state)
end

function process_kernel_shape_gesture!(state::VRAlgorithmState, gesture::VRGesture)
    println("[GESTURE] Processing kernel shaping gesture with visual feedback")
    
    # Circular gesture magnitude affects kernel parameters
    if gesture.type == :kernel_shape
        # Radius of circular gesture affects gamma/sigma
        radius = gesture.magnitude
        
        # Update kernel parameters based on gesture
        if get(gesture.metadata, "kernel_type", "rbf") == "rbf"
            state.kernel_params["gamma"] = 1.0 / max(radius, 0.1)
        else
            state.kernel_params["sigma"] = radius
        end
        
        # NEW: Update decision boundary based on new kernel parameters
        decision_mesh = generate_decision_boundary_mesh(state)
        if decision_mesh !== nothing
            # Modify decision boundary color/transparency based on kernel parameters
            gamma = get(state.kernel_params, "gamma", 1.0)
            # More gamma = sharper boundary = more opaque
            alpha = clamp(gamma / 10.0, 0.2, 0.8)
            decision_mesh["color"][4] = alpha
            
            # Remove old decision boundary and add updated one
            filter!(mesh -> mesh["metadata"]["type"] != "decision_boundary", state.algorithm_meshes)
            push!(state.algorithm_meshes, decision_mesh)
        end
        
        println("  - Updated kernel parameters: $(state.kernel_params)")
        println("  - Updated decision boundary visualization")
    end
    
    regenerate_algorithm_code!(state)
end

# =====================================================
# NEW: Visual Mesh Export Functions
# =====================================================
function export_algorithm_meshes_binary(state::VRAlgorithmState)
    """Export algorithm visualization meshes in the same binary format as the main visualization backend"""
    
    if isempty(state.algorithm_meshes)
        println("  - No algorithm meshes to export")
        data = IOBuffer()
        write(data, UInt32(0))  # Write 0 mesh count
        return take!(data)
    end
    
    data = IOBuffer()
    
    # Write mesh count
    mesh_count = length(state.algorithm_meshes)
    write(data, UInt32(mesh_count))
    println("  - Writing $(mesh_count) meshes to binary format")
    
    for (i, mesh) in enumerate(state.algorithm_meshes)
        println("  - Processing mesh $i: $(get(mesh, "label", "unlabeled"))")
        
        # Extract mesh data safely
        vertices = get(mesh, "vertices", Vector{Vector{Float64}}())
        indices = get(mesh, "indices", UInt16[])
        color = get(mesh, "color", [1.0, 1.0, 1.0, 1.0])
        label = get(mesh, "label", "Algorithm_Mesh_$i")
        
        # Validate and convert vertices
        vertex_count = length(vertices)
        index_count = length(indices)
        
        println("    - Vertices: $vertex_count, Indices: $index_count")
        
        # Write vertex and index counts
        write(data, UInt32(vertex_count))
        write(data, UInt32(index_count))
        
        # Write color (RGBA) - ensure we have 4 components
        color_rgba = length(color) >= 4 ? color[1:4] : [color..., ones(4-length(color))...]
        for component in color_rgba
            write(data, Float32(component))
        end
        
        # Write label
        label_bytes = Vector{UInt8}(label)
        write(data, UInt32(length(label_bytes)))
        write(data, label_bytes)
        
        # Write vertex data (3 floats per vertex)
        for vertex in vertices
            # Ensure each vertex has 3 components
            if length(vertex) >= 3
                write(data, Float32(vertex[1]))  # x
                write(data, Float32(vertex[2]))  # y
                write(data, Float32(vertex[3]))  # z
            else
                # Pad with zeros if insufficient components
                for j in 1:3
                    coord = j <= length(vertex) ? vertex[j] : 0.0
                    write(data, Float32(coord))
                end
            end
        end
        
        # Write index data
        for index in indices
            write(data, UInt16(index))
        end
        
        println("    - Mesh $i written successfully")
    end
    
    result = take!(data)
    println("  - Total binary size: $(length(result)) bytes")
    
    return result
end

# =====================================================
# Enhanced HTTP Request Handlers
# =====================================================

function handle_algorithm_state_request()
    println("[HTTP] Handling algorithm state request")
    
    response_data = Dict(
        "algorithm_type" => string(ALGORITHM_STATE.algorithm_type),
        "curve_points_count" => length(ALGORITHM_STATE.curve_points),
        "classes_count" => length(unique(ALGORITHM_STATE.labels)),
        "class_names" => ALGORITHM_STATE.class_names,
        "hyperplanes_count" => length(ALGORITHM_STATE.hyperplanes),
        "support_vectors_count" => length(ALGORITHM_STATE.support_vectors),
        "kernel_params" => ALGORITHM_STATE.kernel_params,
        "algorithm_code" => ALGORITHM_STATE.algorithm_code,
        "training_code" => ALGORITHM_STATE.training_code,
        "is_trained" => ALGORITHM_STATE.is_trained,
        "accuracy" => ALGORITHM_STATE.accuracy,
        "last_updated" => ALGORITHM_STATE.last_updated,
        "gesture_history_count" => length(ALGORITHM_STATE.gesture_history),
        "visual_meshes_count" => length(ALGORITHM_STATE.algorithm_meshes)
    )
    
    return JSON3.write(response_data)
end

function handle_load_data_request(request_body::String)
    println("[HTTP] Handling load data request")
    
    try
        # Parse JSON string to Dict first
        mesh_data = JSON3.read(request_body, Dict{String, Any})
        println("Successfully parsed JSON data")
        
        # Load into algorithm state
        curve_points, labels = load_curve_data_from_visualization_backend(mesh_data)
        
        response_data = Dict(
            "status" => "success",
            "points_loaded" => length(curve_points),
            "classes_found" => length(unique(labels)),
            "class_names" => ALGORITHM_STATE.class_names
        )
        
        return JSON3.write(response_data)
        
    catch e
        println("Error loading data: $(e)")
        error_response = Dict(
            "status" => "error",
            "message" => string(e)
        )
        return JSON3.write(error_response)
    end
end

function handle_reset_request()
    println("[HTTP] Handling reset request")
    
    # Reset algorithm state
    global ALGORITHM_STATE
    ALGORITHM_STATE.hyperplanes = Dict{String, Any}[]
    ALGORITHM_STATE.support_vectors = Int[]
    ALGORITHM_STATE.margins = Float64[]
    ALGORITHM_STATE.kernel_params = Dict{String, Float64}()
    ALGORITHM_STATE.algorithm_meshes = Dict{String, Any}[]  # Clear visual meshes too
    ALGORITHM_STATE.algorithm_code = ""
    ALGORITHM_STATE.training_code = ""
    ALGORITHM_STATE.is_trained = false
    ALGORITHM_STATE.accuracy = 0.0
    ALGORITHM_STATE.training_metrics = Dict{String, Any}()
    ALGORITHM_STATE.gesture_history = VRGesture[]
    ALGORITHM_STATE.last_updated = time()
    
    response_data = Dict(
        "status" => "success",
        "message" => "Algorithm state reset"
    )
    
    return JSON3.write(response_data)
end

function handle_get_algorithm_visualization()
    """Return visual meshes for algorithm components in proper binary format"""
    println("[HTTP] Handling algorithm visualization request")
    println("DEBUG: Function handle_get_algorithm_visualization() called")
    
    try
        # Check if we have any algorithm meshes to export
        println("DEBUG: Checking algorithm meshes count: $(length(ALGORITHM_STATE.algorithm_meshes))")
        
        if isempty(ALGORITHM_STATE.algorithm_meshes)
            println("  - No algorithm meshes available, returning empty visualization")
            # Return empty but valid binary data (just mesh count = 0)
            empty_data = IOBuffer()
            write(empty_data, UInt32(0))  # 0 meshes
            result = take!(empty_data)
            println("DEBUG: Returning empty data, size: $(length(result)) bytes, type: $(typeof(result))")
            return result
        end
        
        # Export algorithm meshes in binary format
        println("DEBUG: About to call export_algorithm_meshes_binary")
        mesh_data = export_algorithm_meshes_binary(ALGORITHM_STATE)
        
        println("  - Exported $(length(ALGORITHM_STATE.algorithm_meshes)) algorithm meshes")
        println("  - Binary data size: $(length(mesh_data)) bytes")
        println("DEBUG: Generated binary data type: $(typeof(mesh_data))")
        
        return mesh_data
        
    catch e
        println("  - Error generating algorithm visualization: $(e)")
        println("  - Stack trace:")
        for (exc, bt) in Base.catch_stack()
            showerror(stdout, exc, bt)
            println()
        end
        
        # Return empty but valid binary data on error
        empty_data = IOBuffer()
        write(empty_data, UInt32(0))  # 0 meshes
        result = take!(empty_data)
        println("DEBUG: Returning error fallback data, size: $(length(result)) bytes")
        return result
    end
end

function handle_gesture_request(request_body::String)
    println("[HTTP] Handling gesture request with visual feedback")
    
    try
        # Parse JSON gesture data
        gesture_data = JSON3.read(request_body)
        
        # Create VR gesture object with proper type conversion
        gesture = VRGesture(
            get(gesture_data, "id", string(uuid4())),
            Symbol(get(gesture_data, "type", "unknown")),  # Convert to Symbol
            Vector{Float64}(get(gesture_data, "position", [0.0, 0.0, 0.0])),
            Vector{Float64}(get(gesture_data, "orientation", [0.0, 0.0, 0.0, 1.0])),
            Float64(get(gesture_data, "magnitude", 1.0)),
            Float64(get(gesture_data, "duration", 0.0)),
            time(),
            # FIXED: Ensure all metadata keys and values are Strings
            Dict{String, Any}()  # Start with empty dict and populate safely
        )
        
        # Safely populate metadata - convert all keys and values to String
        if haskey(gesture_data, "metadata")
            raw_metadata = gesture_data["metadata"]
            for (key, value) in raw_metadata
                # Ensure both key and value are strings
                string_key = string(key)
                string_value = string(value)
                gesture.metadata[string_key] = string_value
            end
        end
        
        # Process gesture
        process_gesture!(ALGORITHM_STATE, gesture)
        
        # Return response with visual mesh count
        response_data = Dict(
            "status" => "success",
            "gesture_id" => gesture.id,
            "algorithm_updated" => true,
            "hyperplanes_count" => length(ALGORITHM_STATE.hyperplanes),
            "support_vectors_count" => length(ALGORITHM_STATE.support_vectors),
            "generated_code_length" => length(ALGORITHM_STATE.algorithm_code),
            "visual_meshes_count" => length(ALGORITHM_STATE.algorithm_meshes)
        )
        
        return JSON3.write(response_data)
        
    catch e
        println("Error processing gesture: $(e)")
        println("Error type: $(typeof(e))")
        println("Stack trace:")
        for (exc, bt) in Base.catch_stack()
            showerror(stdout, exc, bt)
            println()
        end
        
        error_response = Dict(
            "status" => "error",
            "message" => string(e)
        )
        return JSON3.write(error_response)
    end
end

# =====================================================
# Enhanced Main HTTP Server
# =====================================================
# CRITICAL FIX: Update the response handling in BOTH backends
# This goes in both VRAlgorithmBuilderBackend.jl AND DataVisualizationServiceBackend.jl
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
        println("DEBUG: About to route request - method='$method', path='$path'")
        
        # Route requests
        response_body = nothing  # Use nothing to distinguish binary vs text
        content_type = "application/json"
        is_binary = false  # Track if response is binary
        
        if path == "/gesture" && method == "POST"
            println("DEBUG: Routing to gesture handler")
            response_body = handle_gesture_request(body)
        elseif path == "/algorithm_state" && method == "GET"
            println("DEBUG: Routing to algorithm state handler")
            response_body = handle_algorithm_state_request()
        elseif path == "/algorithm_visualization" && method == "POST"
            println("DEBUG: Routing to algorithm visualization handler")
            response_body = handle_get_algorithm_visualization()
            content_type = "application/octet-stream"
            is_binary = true
            println("DEBUG: Set binary response for algorithm visualization")
        elseif path == "/load_data" && method == "POST"
            println("DEBUG: Routing to load data handler")
            response_body = handle_load_data_request(body)
        elseif path == "/reset" && method == "POST"
            println("DEBUG: Routing to reset handler")
            response_body = handle_reset_request()
        elseif path == "/" && method == "GET"
            println("DEBUG: Routing to root handler")
            response_body = """
            {
                "service": "VR Algorithm Builder Backend",
                "version": "2.0.0",
                "status": "running",
                "port": 8001,
                "features": ["gesture_processing", "visual_feedback", "code_generation"],
                "endpoints": [
                    "POST /gesture - Process VR gestures with visual feedback",
                    "GET /algorithm_state - Get current algorithm state",
                    "GET /algorithm_visualization - Get visual meshes for algorithm components",
                    "POST /load_data - Load curve data from visualization backend",
                    "POST /reset - Reset algorithm state"
                ]
            }
            """
        else
            println("DEBUG: No route matched - using error response")
            response_body = JSON3.write(Dict("error" => "Not found"))
        end
        
        # Debug output after routing
        println("DEBUG: After routing - response_body type: $(typeof(response_body)), is_binary: $is_binary")
        if response_body isa Vector{UInt8}
            println("DEBUG: Binary response size: $(length(response_body)) bytes")
        elseif response_body isa String
            println("DEBUG: String response size: $(length(response_body)) characters")
        end
        
        # Handle binary vs text responses differently
        try
            write(client, "HTTP/1.1 200 OK\r\n")
            write(client, "Content-Type: $(content_type)\r\n")
            write(client, "Access-Control-Allow-Origin: *\r\n")
            write(client, "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n")
            write(client, "Access-Control-Allow-Headers: Content-Type\r\n")
            
            if is_binary && response_body isa Vector{UInt8}
                # Handle binary data properly
                println("DEBUG: Sending binary response: $(length(response_body)) bytes")
                write(client, "Content-Length: $(length(response_body))\r\n")
                write(client, "\r\n")
                # Write binary data as-is, don't convert to string
                write(client, response_body)
                println("DEBUG: Binary data sent successfully")
            else
                # Handle text responses
                response_str = string(response_body)
                println("DEBUG: Sending text response: $(length(response_str)) characters")
                write(client, "Content-Length: $(length(response_str))\r\n")
                write(client, "\r\n")
                write(client, response_str)
                println("DEBUG: Text data sent successfully")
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
            write(client, JSON3.write(Dict("error" => "Internal server error")))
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

# =====================================================
# Enhanced Server Startup
# =====================================================

function run_vr_algorithm_builder_server(port=8001)
    try
        server = Sockets.listen(Sockets.IPv4(0, 0, 0, 0), port)
        println("=== VR Algorithm Builder Backend v2.0 ===")
        println("Starting server on port $(port)...")
        println("NEW FEATURES:")
        println("  • Visual hyperplane generation")
        println("  • Margin boundary visualization") 
        println("  • Support vector highlighting")
        println("  • Real-time decision boundary updates")
        println()
        println("Endpoints:")
        println("  POST /gesture - Process VR gestures with visual feedback")
        println("  GET /algorithm_state - Get current algorithm state")
        println("  GET /algorithm_visualization - Get visual meshes for algorithm components")
        println("  POST /load_data - Load curve data from visualization backend")
        println("  POST /reset - Reset algorithm state")
        println("Available at: http://localhost:$(port)/")
        println("Server ready and waiting for VR connections...")
        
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
                sleep(0.1)
            end
        end
    catch e
        println("Fatal server error: ", e)
        println("Server shutting down...")
    end
end
