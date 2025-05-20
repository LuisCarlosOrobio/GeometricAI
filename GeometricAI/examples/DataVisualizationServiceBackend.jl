using Sockets
using GeometryBasics
using Colors
using LinearAlgebra
using StaticArrays
using Random

# Import from GeometricAI library
using GeometricAI
using GeometricAI.GeometricManifolds
using GeometricAI.LieGroups
using GeometricAI.GeometricNeuralNetwork
using GeometricAI.GeometricBackprop
using GeometricAI.GeometricOptimizers
using GeometricAI.GeometricVisualization

# Add debug logging function
function log_debug(message)
    println("[DEBUG] ", message)
end

# Function to convert multivector to 3D point
function multivector_to_point(mv::Multivector{N}) where N
    # Extract vector components (using first 3 dimensions)
    x = mv.components[2]  # First vector component
    y = N > 1 ? mv.components[3] : 0.0  # Second vector component if available
    z = N > 2 ? mv.components[4] : 0.0  # Third vector component if available

    return Point3f(x, y, z)
end

# Function to generate sample datasets
function generate_dataset(dataset_name::String, num_points::Int=500)
    log_debug("Generating dataset: $(dataset_name) with $(num_points) points")
    
    if dataset_name == "sphere"
        # Create points on a sphere
        points = Vector{Multivector{3}}()
        for _ in 1:num_points
            # Generate random point on unit sphere
            v = randn(3)
            v = v / norm(v)

            # Convert to multivector
            mv = vector(Float64[v[1], v[2], v[3]])
            push!(points, mv)
        end
        return points

    elseif dataset_name == "torus"
        # Create points on a torus
        points = Vector{Multivector{3}}()
        R = 0.7  # Major radius
        r = 0.3  # Minor radius

        for _ in 1:num_points
            u = 2π * rand()
            v = 2π * rand()

            x = (R + r * cos(v)) * cos(u)
            y = (R + r * cos(v)) * sin(u)
            z = r * sin(v)

            mv = vector(Float64[x, y, z])
            push!(points, mv)
        end
        return points

    elseif dataset_name == "swiss_roll"
        # Create points on a swiss roll manifold
        points = Vector{Multivector{3}}()

        for _ in 1:num_points
            t = 1.5π * (1 + 2 * rand())
            height = 10 * rand()

            x = t * cos(t)
            y = height
            z = t * sin(t)

            # Scale down to reasonable size
            x, y, z = 0.02 .* (x, y, z)

            mv = vector(Float64[x, y, z])
            push!(points, mv)
        end
        return points

    elseif dataset_name == "klein_bottle"
        # Create points on a Klein bottle embedding in 3D
        points = Vector{Multivector{3}}()

        for _ in 1:num_points
            u = 2π * rand()
            v = 2π * rand()

            # Klein bottle parametric equation (3D embedding)
            if u < π
                x = -2/15 * cos(u) * (3 * cos(v) - 30 * sin(u) + 90 * cos(u)^4 * sin(u) - 60 * cos(u)^6 * sin(u) + 5 * cos(u) * cos(v) * sin(u))
                y = -1/15 * sin(u) * (3 * cos(v) - 3 * cos(u)^2 * cos(v) - 48 * cos(u)^4 * cos(v) + 48 * cos(u)^6 * cos(v) - 60 * sin(u) + 5 * cos(u) * cos(v) * sin(u) - 5 * cos(u)^3 * cos(v) * sin(u) - 80 * cos(u)^5 * cos(v) * sin(u) + 80 * cos(u)^7 * cos(v) * sin(u))
                z = 2/15 * (3 + 5 * cos(u) * sin(u)) * sin(v)
            else
                x = 2/15 * cos(u) * (3 * cos(v) - 30 * sin(u) - 90 * cos(u)^4 * sin(u) + 60 * cos(u)^6 * sin(u) - 5 * cos(u) * cos(v) * sin(u))
                y = -1/15 * sin(u) * (3 * cos(v) - 3 * cos(u)^2 * cos(v) + 48 * cos(u)^4 * cos(v) - 48 * cos(u)^6 * cos(v) - 60 * sin(u) - 5 * cos(u) * cos(v) * sin(u) + 5 * cos(u)^3 * cos(v) * sin(u) + 80 * cos(u)^5 * cos(v) * sin(u) - 80 * cos(u)^7 * cos(v) * sin(u))
                z = -2/15 * (3 + 5 * cos(u) * sin(u)) * sin(v)
            end

            # Scale for better visualization
            x, y, z = 0.25 .* (x, y, z)

            mv = vector(Float64[x, y, z])
            push!(points, mv)
        end
        return points

    elseif dataset_name == "mnist" || dataset_name == "custom_upload"
        # For MNIST, generate a placeholder manifold of digits
        # In a real implementation, this would load actual MNIST data
        points = Vector{Multivector{3}}()

        # Create 10 clusters for digits 0-9
        for digit in 0:9
            center_x = 0.8 * cos(digit * 2π / 10)
            center_y = 0.8 * sin(digit * 2π / 10)

            # Add points around this center
            for _ in 1:div(num_points, 10)
                # Add some noise
                x = center_x + 0.1 * randn()
                y = center_y + 0.1 * randn()
                z = digit / 10  # Use z for the actual digit value

                mv = vector(Float64[x, y, z])
                push!(points, mv)
            end
        end
        return points
    else
        # Default to random 3D points
        println("Unknown dataset '$(dataset_name)'. Generating random points.")
        points = Vector{Multivector{3}}()
        for _ in 1:num_points
            x = 2 * rand() - 1
            y = 2 * rand() - 1
            z = 2 * rand() - 1

            mv = vector(Float64[x, y, z])
            push!(points, mv)
        end
        return points
    end
end

# Simple linear interpolation function for geodesic approximation
function linear_interpolate(a::Multivector{N}, b::Multivector{N}, t::Float64) where N
    components = (1-t) * a.components + t * b.components
    return Multivector(N, components)
end

# Apply various GeometricAI transformations based on visualization type
function apply_visualization(points, vis_type::String, vis_mode::String, params::Dict{String, String})
    log_debug("Applying visualization type: $(vis_type)")
    
    if vis_type == "embedding"
        # Just use the points directly
        return points

    elseif vis_type == "manifold_properties"
        # Create a statistical manifold and visualize some property
        if length(points) > 0
            # Convert points to matrix for manifold creation
            dim = length(points[1].components) - 1
            data_matrix = zeros(length(points), dim)

            for (i, point) in enumerate(points)
                for j in 1:dim
                    data_matrix[i, j] = point.components[j+1]
                end
            end

            try
                # Create a statistical manifold
                manifold = data_to_manifold(data_matrix)

                # Compute some property (e.g., local curvature estimation)
                result_points = Vector{Multivector{3}}()

                for (i, point) in enumerate(points)
                    # Get local neighbors
                    indices, _ = manifold_knn(manifold, point, min(10, length(points)))

                    # Compute local property (simple density estimation)
                    density = 1.0 / sum(manifold_distance(manifold, point, points[idx]) for idx in indices)

                    # Modify color or size based on property
                    new_point = deepcopy(point)
                    # Store property in scalar component
                    new_point.components[1] = density
                    push!(result_points, new_point)
                end

                return result_points
            catch e
                println("Error in manifold_properties visualization: ", e)
                # Fallback to simple colorization based on z-coordinate
                result_points = Vector{Multivector{3}}()
                
                for point in points
                    new_point = deepcopy(point)
                    # Use z-coordinate as property
                    new_point.components[1] = point.components[4]
                    push!(result_points, new_point)
                end
                
                return result_points
            end
        else
            return points
        end

    elseif vis_type == "neural_network"
        # Apply a simple geometric neural network transformation
        # This is a placeholder - real implementation would train and apply a GeometricNN
        try
            # Create a simple manifold-aware network
            input_dim = length(points) > 0 ? length(points[1].components) - 1 : 3
            hidden_dim = input_dim * 2
            output_dim = 3

            layer1 = ManifoldLinearLayer(input_dim, hidden_dim)
            activation = GeometricReLU()
            layer2 = ManifoldLinearLayer(hidden_dim, output_dim)

            # Apply the network to each point
            result_points = Vector{Multivector{3}}()

            for point in points
                # Forward pass
                h1 = forward(layer1, point)
                h1_act = forward(activation, h1)
                output = forward(layer2, h1_act)

                push!(result_points, output)
            end

            return result_points
        catch e
            println("Error in neural_network visualization: ", e)
            # Fallback to original points with color coding
            result_points = Vector{Multivector{3}}()
            
            for (i, point) in enumerate(points)
                new_point = deepcopy(point)
                # Use index as scalar value for coloring
                new_point.components[1] = i / length(points)
                push!(result_points, new_point)
            end
            
            return result_points
        end

    elseif vis_type == "clustering"
        # Apply clustering on the manifold
        if length(points) > 0
            # Determine number of clusters
            n_clusters = get(params, "n_clusters", "5")
            n_clusters = parse(Int, n_clusters)
            log_debug("Clustering with $(n_clusters) clusters")
            
            # Implement a simple k-means clustering since we might not have
            # proper access to the GeometricManifolds.manifold_clustering function
            
            # Extract point coordinates
            point_coords = Vector{Vector{Float64}}()
            for point in points
                coords = [point.components[i] for i in 2:min(4, length(point.components))]
                push!(point_coords, coords)
            end
            
            try
                # Initialize cluster centers randomly
                cluster_indices = rand(1:n_clusters, length(points))
                cluster_centers = Vector{Vector{Float64}}(undef, n_clusters)
                
                # Simple k-means implementation
                for iteration in 1:10
                    # Compute cluster centers
                    for c in 1:n_clusters
                        indices = findall(x -> x == c, cluster_indices)
                        if isempty(indices)
                            cluster_centers[c] = rand(3) * 2 .- 1  # Random center if empty
                        else
                            # Average of points in cluster
                            center = zeros(3)
                            for idx in indices
                                coords = point_coords[idx]
                                center[1:length(coords)] .+= coords
                            end
                            center ./= length(indices)
                            cluster_centers[c] = center
                        end
                    end
                    
                    # Assign points to nearest cluster
                    for (i, coords) in enumerate(point_coords)
                        # Find closest center
                        min_dist = Inf
                        best_cluster = 1
                        
                        for c in 1:n_clusters
                            center = cluster_centers[c]
                            dist = sum((coords .- center[1:length(coords)]).^2)
                            if dist < min_dist
                                min_dist = dist
                                best_cluster = c
                            end
                        end
                        
                        cluster_indices[i] = best_cluster
                    end
                end
                
                log_debug("Finished clustering, $(length(unique(cluster_indices))) unique clusters")
                
                # Create result points with cluster assignments stored in scalar component
                result_points = Vector{Multivector{3}}()
                
                for (i, point) in enumerate(points)
                    cluster = cluster_indices[i]
                    
                    # Store cluster in scalar component
                    new_point = deepcopy(point)
                    new_point.components[1] = Float64(cluster)
                    push!(result_points, new_point)
                end
                
                return result_points
            catch e
                println("Error in clustering visualization: ", e)
                # Fallback: just return original points
                return points
            end
        else
            return points
        end

    elseif vis_type == "geodesic"
        # Visualize geodesic paths using simpler approach
        log_debug("Creating geodesic visualization")
        
        # Select two random points
        if length(points) >= 2
            idx1 = rand(1:length(points))
            idx2 = rand(1:length(points))
            while idx2 == idx1
                idx2 = rand(1:length(points))
            end
            
            start_point = points[idx1]
            end_point = points[idx2]
            
            log_debug("Selected points $(idx1) and $(idx2) for geodesic")
            
            # Generate points along the geodesic
            n_steps = 20
            geodesic_points = Vector{Multivector{3}}()
            
            # Keep original points
            for point in points
                # Mark normal points with 0
                new_point = deepcopy(point)
                new_point.components[1] = 0.0
                push!(geodesic_points, new_point)
            end
            
            # Add geodesic points (linear interpolation for simplicity)
            for i in 0:n_steps
                t = i / n_steps
                
                # Simple linear interpolation instead of true geodesic
                geodesic_point = linear_interpolate(start_point, end_point, t)
                
                # Mark geodesic points with 1
                geodesic_point.components[1] = 1.0
                push!(geodesic_points, geodesic_point)
            end
            
            log_debug("Created geodesic with $(n_steps+1) points")
            return geodesic_points
        else
            return points
        end

    elseif vis_type == "parallel_transport"
        # Visualize parallel transport on the manifold
        if length(points) >= 2
            try
                idx1 = rand(1:length(points))
                idx2 = rand(1:length(points))
                while idx2 == idx1
                    idx2 = rand(1:length(points))
                end
                
                start_point = points[idx1]
                end_point = points[idx2]
                
                # Create a simplified tangent vector
                dim = length(start_point.components) - 1
                tangent_vector_components = zeros(length(start_point.components))
                tangent_vector_components[2:4] = [0.1, 0.0, 0.0]  # Simple x-direction
                tangent_vector = Multivector(dim, tangent_vector_components)
                
                # Generate points along the geodesic with transported vector
                n_steps = 20
                transport_points = Vector{Multivector{3}}()
                
                # Keep original points
                for point in points
                    # Mark normal points with 0
                    new_point = deepcopy(point)
                    new_point.components[1] = 0.0
                    push!(transport_points, new_point)
                end
                
                # Add geodesic with transported vector
                for i in 0:n_steps
                    t = i / n_steps
                    
                    # Simple linear interpolation for geodesic
                    geodesic_point = linear_interpolate(start_point, end_point, t)
                    
                    # Simplified parallel transport (just rotating the vector)
                    transported_vector = deepcopy(tangent_vector)
                    # Apply a simple rotation based on position along geodesic
                    angle = t * π/4
                    transported_vector.components[2] = 0.1 * cos(angle)
                    transported_vector.components[3] = 0.1 * sin(angle)
                    
                    # Mark geodesic points with 1
                    geodesic_point.components[1] = 1.0
                    push!(transport_points, geodesic_point)
                    
                    # Add transported vector endpoint
                    vector_end = deepcopy(geodesic_point)
                    vector_end.components[2:4] += transported_vector.components[2:4]
                    vector_end.components[1] = 2.0  # Mark as vector endpoint
                    push!(transport_points, vector_end)
                end
                
                return transport_points
            catch e
                println("Error in parallel_transport visualization: ", e)
                # Fallback to original points
                return points
            end
        else
            return points
        end

    elseif vis_type == "time_series"
        # Visualize time series data on manifold
        # This is a placeholder - real implementation would use time-varying data
        result_points = Vector{Multivector{3}}()

        # Create a simple time-varying pattern
        n_frames = 20
        for i in 1:n_frames
            t = i / n_frames

            # Create frame points
            for point in points
                new_point = deepcopy(point)

                # Apply time-varying transformation
                # In this example, we're creating a spiral effect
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

                push!(result_points, new_point)
            end
        end

        return result_points
    else
        # Default to original points
        return points
    end
end

# Function to create mesh based on points and visualization mode
function create_mesh_from_points(points, vis_mode::String, params::Dict{String, String})
    if vis_mode == "points"
        # Just return the points without creating a mesh
        vertices = Point3f[]

        for point in points
            push!(vertices, multivector_to_point(point))
        end

        # For point mode, we don't have real triangles, just return empty indices
        indices = NTuple{3, Int}[]

        return vertices, indices, points

    elseif vis_mode == "surface" || vis_mode == "wireframe"
        # Create a surface mesh from the points using triangulation
        # This is a simplified implementation - real version would use proper triangulation

        # First convert points to vertices
        vertices = Point3f[]
        for point in points
            push!(vertices, multivector_to_point(point))
        end

        # For a basic implementation, we'll use a simplified triangulation
        # based on nearest neighbors (not a proper Delaunay triangulation)
        indices = NTuple{3, Int}[]

        # Only attempt triangulation if we have enough points
        if length(vertices) > 10
            # Simple triangulation based on proximity
            # This is a naive approach - a real implementation would use a proper triangulation library

            # Build a k-d tree or similar spatial data structure for nearest neighbor search
            # Since we don't have that here, we'll use a very simple approach for demonstration

            # For each point, find nearest neighbors and create triangles
            num_neighbors = min(6, length(vertices) - 1)

            for i in 1:length(vertices)
                # Find nearest neighbors
                distances = [(j, norm(vertices[i] - vertices[j])) for j in 1:length(vertices) if j != i]
                sort!(distances, by=x->x[2])

                # Create triangles with neighbors
                for k in 1:min(num_neighbors-1, length(distances)-1)
                    j1 = distances[k][1]
                    j2 = distances[k+1][1]

                    # Avoid duplicate triangles
                    if j1 < j2 && j1 < i && j2 < i
                        push!(indices, (i, j1, j2))
                    end
                end
            end
        end

        return vertices, indices, points

    elseif vis_mode == "heatmap"
        # Create a heatmap visualization
        # The scalar component (index 1) of each multivector should contain the value

        vertices = Point3f[]
        values = Float64[]

        for point in points
            push!(vertices, multivector_to_point(point))
            push!(values, point.components[1])
        end

        # Normalize values to [0,1]
        if !isempty(values)
            min_val, max_val = extrema(values)
            if min_val != max_val
                values = (values .- min_val) ./ (max_val - min_val)
            else
                values = zeros(length(values))
            end
        end

        # For heatmap mode, we don't create mesh triangles
        indices = NTuple{3, Int}[]

        # Create modified points with value data
        result_points = Vector{Multivector{3}}()
        for (i, point) in enumerate(points)
            new_point = deepcopy(point)
            new_point.components[1] = values[i]
            push!(result_points, new_point)
        end

        return vertices, indices, result_points

    elseif vis_mode == "vector_field"
        # Create a vector field visualization
        # This would require pairs of points (start and end of each vector)

        # For this example, we'll assume even indices are vector starts and odd indices are ends
        if length(points) >= 2 && points[1].components[1] != points[2].components[1]
            # Seems like we have start/end pairs with different scalar components

            vertices = Point3f[]
            for point in points
                push!(vertices, multivector_to_point(point))
            end

            # Create line segments
            indices = NTuple{3, Int}[]

            return vertices, indices, points
        else
            # Generate vector field from points
            vertices = Point3f[]

            # First add all original points
            for point in points
                push!(vertices, multivector_to_point(point))
            end

            # Create a simple vector field (e.g., based on position)
            vector_ends = Point3f[]
            for i in 1:length(vertices)
                v = vertices[i]

                # Simple vector field formula (e.g., circular)
                vx = -0.1 * v[2]
                vy = 0.1 * v[1]
                vz = 0.0

                # Add vector end point
                vector_end = Point3f(v[1] + vx, v[2] + vy, v[3] + vz)
                push!(vector_ends, vector_end)
            end

            # Combine all vertices
            all_vertices = vcat(vertices, vector_ends)

            # Create "triangles" that represent line segments
            # In reality, these will be rendered differently by the client
            indices = NTuple{3, Int}[]

            # Create modified points with vector data
            result_points = Vector{Multivector{3}}()

            # Add original points marked with scalar component 0
            for point in points
                new_point = deepcopy(point)
                new_point.components[1] = 0.0
                push!(result_points, new_point)
            end

            # Add vector end points marked with scalar component 1
            for i in 1:length(points)
                v = vertices[i]
                ve = vector_ends[i]

                # Create vector end point
                new_point = deepcopy(points[i])
                new_point.components[2] = ve[1]
                new_point.components[3] = ve[2]
                new_point.components[4] = ve[3]
                new_point.components[1] = 1.0  # Mark as vector end

                push!(result_points, new_point)
            end

            return vertices, indices, result_points
        end
    else
        # Default to points
        vertices = Point3f[]

        for point in points
            push!(vertices, multivector_to_point(point))
        end

        indices = NTuple{3, Int}[]

        return vertices, indices, points
    end
end

# Create color based on point properties
function assign_color(point::Multivector{N}, colormap::String) where N
    # Use scalar component as value for color mapping
    value = point.components[1]

    # Default color
    r, g, b, a = 1.0, 1.0, 1.0, 1.0

    if colormap == "viridis"
        # Simple approximation of viridis colormap
        if value <= 0.0
            r, g, b = 0.267, 0.005, 0.329  # Dark purple
        elseif value <= 0.25
            r, g, b = 0.253, 0.265, 0.529  # Purple
        elseif value <= 0.5
            r, g, b = 0.163, 0.471, 0.558  # Blue
        elseif value <= 0.75
            r, g, b = 0.134, 0.658, 0.517  # Green
        else
            r, g, b = 0.993, 0.906, 0.144  # Yellow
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

    return (r, g, b, a)
end

# Function to prepare multiple meshes for visualization
function prepare_visualizations(points, vis_mode, params)
    log_debug("Preparing visualizations for mode: $(vis_mode)")
    
    if vis_mode == "points" || vis_mode == "heatmap"
        # For point visualization, we might need to split by category
        vertices, indices, colored_points = create_mesh_from_points(points, vis_mode, params)
        
        # Get colormap
        colormap = get(params, "color_map", "viridis")
        
        # Check if points have scalar values that represent categories (like cluster IDs)
        if !isempty(colored_points) && length(unique([p.components[1] for p in colored_points])) > 1
            # This might be cluster data - create separate meshes by category
            scalar_values = [p.components[1] for p in colored_points]
            categories = unique(scalar_values)
            
            log_debug("Found $(length(categories)) categories in the data")
            
            if length(categories) <= 10  # Only split if reasonable number of categories
                meshes = []
                
                for category in categories
                    # Get points in this category
                    category_indices = findall(x -> isapprox(x, category), scalar_values)
                    
                    if isempty(category_indices)
                        continue
                    end
                    
                    # Extract vertices for this category
                    category_vertices = vertices[category_indices]
                    
                    # Generate a consistent color for this category
                    # Use a hash function to generate a stable color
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
                    color = (r, g, b, 1.0)
                    
                    # Create colors for all vertices in this category
                    category_colors = [color for _ in category_vertices]
                    
                    # Add this mesh to the result
                    category_label = "Category $(category)"
                    push!(meshes, (category_vertices, NTuple{3, Int}[], category_colors, category_label))
                    
                    log_debug("Added mesh for category $(category) with $(length(category_vertices)) vertices")
                end
                
                return meshes
            end
        end
        
        # If not splitting by category, return single mesh
        colors = [assign_color(point, colormap) for point in colored_points]
        
        return [(vertices, indices, colors, "")]
        
    
    elseif vis_mode == "vector_field"
    # For vector fields, create paired visualization
    vertices, indices, colored_points = create_mesh_from_points(points, vis_mode, params)
    
    # Check if we have vector field data
    if length(colored_points) >= 2
        try  # Add a try-catch block here
            # Check if points are marked with different scalar values (0 and 1)
            scalar_values = [p.components[1] for p in colored_points]
            if length(unique(scalar_values)) >= 2
                # Separate start and end points based on scalar value
                start_indices = findall(x -> isapprox(x, 0.0), scalar_values)
                end_indices = findall(x -> isapprox(x, 1.0), scalar_values)
                
                if !isempty(start_indices) && !isempty(end_indices) && 
                   all(1 .<= start_indices .<= length(vertices)) && 
                   all(1 .<= end_indices .<= length(vertices))  # Add bounds check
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
            println("Error in vector field visualization: ", e)
            # Fall through to default return
        end
    end
    
    # Not enough points for vector field or no clear structure
    return [(vertices, indices, [(0.7, 0.7, 0.7, 1.0) for _ in vertices], "")]

    elseif vis_mode == "geodesic"
        # Special handling for geodesic visualization - create two meshes
        vertices, indices, colored_points = create_mesh_from_points(points, "points", params)
        
        # Check for geodesic points (marked with scalar component 1.0)
        if !isempty(colored_points)
            scalar_values = [p.components[1] for p in colored_points]
            if length(unique(scalar_values)) >= 2
                # Separate base points and geodesic points by scalar value
                base_indices = findall(x -> isapprox(x, 0.0), scalar_values)
                geo_indices = findall(x -> isapprox(x, 1.0), scalar_values)
                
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
        end
        
        # Fallback
        colors = [(0.7, 0.7, 0.7, 1.0) for _ in vertices]
        return [(vertices, indices, colors, "")]
        
    elseif vis_mode == "surface" || vis_mode == "wireframe"
        # Process surface mesh
        vertices, indices, colored_points = create_mesh_from_points(points, vis_mode, params)
        
        # Get colormap
        colormap = get(params, "color_map", "viridis")
        
        # Create color for each vertex
        colors = [assign_color(point, colormap) for point in colored_points]
        
        return [(vertices, indices, colors, "")]
        
    else
        # Default visualization (points)
        vertices, indices, colored_points = create_mesh_from_points(points, "points", params)
        
        # Get colormap
        colormap = get(params, "color_map", "viridis")
        
        # Create color for each point
        colors = [assign_color(point, colormap) for point in colored_points]
        
        return [(vertices, indices, colors, "")]
    end
end

# Function to convert mesh to binary format expected by the VR client
function meshes_to_binary(meshes)
    # The format needs to match what's expected by the C++ DataVisualizationService
    # [mesh_count (4 bytes)]
    # For each mesh:
    #   [vertex_count (4 bytes)][index_count (4 bytes)]
    #   [color (4x4 bytes)][label_length (4 bytes)][label (variable)]
    #   [vertex_data][index_data]
    
    buffer = IOBuffer()
    
    # Write number of meshes
    write(buffer, UInt32(length(meshes)))
    
    for (vertices, indices, colors, label) in meshes
        # Write counts
        write(buffer, UInt32(length(vertices)))
        
        # For indices, calculate the actual index count
        index_count = length(indices) * 3  # Each triangle has 3 indices
        write(buffer, UInt32(index_count))
        
        # Write color (use first color or default)
        color = isempty(colors) ? (1.0, 1.0, 1.0, 1.0) : colors[1]
        write(buffer, Float32(color[1]))  # R
        write(buffer, Float32(color[2]))  # G
        write(buffer, Float32(color[3]))  # B
        write(buffer, Float32(color[4]))  # A
        
        # Write label
        label_bytes = Vector{UInt8}(label)
        write(buffer, UInt32(length(label_bytes)))
        if !isempty(label_bytes)
            write(buffer, label_bytes)
        end
        
        # Write vertex data (x,y,z)
        for vertex in vertices
            write(buffer, Float32(vertex[1]))
            write(buffer, Float32(vertex[2]))
            write(buffer, Float32(vertex[3]))
        end
        
        # Write index data
        if !isempty(indices)
            for face in indices
                # Convert to 0-based indexing (C++ typically uses 0-based indices)
                write(buffer, UInt16(face[1] - 1))
                write(buffer, UInt16(face[2] - 1))
                write(buffer, UInt16(face[3] - 1))
            end
        end
    end
    
    return take!(buffer)
end

# Function to parse query parameters from POST data
function parse_params(data::String)
    params = Dict{String, String}()
    pairs = split(data, '&')
    for pair in pairs
        if occursin('=', pair)
            key, value = split(pair, '=', limit=2)
            params[key] = value
        end
    end
    return params
end

# Function to handle visualization requests with better error handling
function handle_visualization(params::Dict{String, String})
    try
        # Extract parameters
        data_source = get(params, "data_source", "sphere")
        vis_type = get(params, "visualization_type", "embedding")
        vis_mode = get(params, "visualization_mode", "points")
        
        log_debug("Processing visualization: $(data_source), $(vis_type), $(vis_mode)")
        
        # Generate dataset
        points = generate_dataset(data_source)
        log_debug("Generated dataset with $(length(points)) points")
        
        # Apply visualization type
        transformed_points = apply_visualization(points, vis_type, vis_mode, params)
        log_debug("Applied visualization, resulting in $(length(transformed_points)) points")
        
        # Create visualization meshes
        meshes = prepare_visualizations(transformed_points, vis_mode, params)
        log_debug("Created $(length(meshes)) visualization meshes")
        
        # Convert to binary format
        binary_data = meshes_to_binary(meshes)
        log_debug("Generated binary data: $(length(binary_data)) bytes")
        
        return binary_data
    catch e
        println("Error in handle_visualization: ", e)
        println(stacktrace(catch_backtrace()))
        
        # Return a minimal valid binary format as fallback
        # One mesh with a single point
        buffer = IOBuffer()
        write(buffer, UInt32(1))  # One mesh
        write(buffer, UInt32(1))  # One vertex
        write(buffer, UInt32(0))  # No indices
        write(buffer, Float32(1.0))  # Red
        write(buffer, Float32(0.0))  # Green
        write(buffer, Float32(0.0))  # Blue
        write(buffer, Float32(1.0))  # Alpha
        write(buffer, UInt32(5))  # Label length
        write(buffer, "Error")    # Label
        write(buffer, Float32(0.0))  # X
        write(buffer, Float32(0.0))  # Y
        write(buffer, Float32(0.0))  # Z
        
        return take!(buffer)
    end
end

# Function to handle an HTTP request
function handle_request(client)
    try
        request = readline(client)
        
        # Parse request line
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
        
        # Read body if it's a POST request
        body = ""
        if method == "POST" && haskey(headers, "Content-Length")
            content_length = parse(Int, headers["Content-Length"])
            body = String(read(client, content_length))
        end
        
        println("Received $(method) request for $(path)")
        
        if path == "/visualize_data" && method == "POST"
            params = parse_params(body)
            println("Visualization request parameters: $(params)")
            
            # Process visualization request
            binary_data = handle_visualization(params)
            
            # Send response
            write(client, "HTTP/1.1 200 OK\r\n")
            write(client, "Content-Type: application/octet-stream\r\n")
            write(client, "Content-Length: $(length(binary_data))\r\n")
            write(client, "\r\n")
            write(client, binary_data)
        elseif path == "/"
            # Serve a simple HTML status page
            html = """
            <!DOCTYPE html>
            <html>
            <head>
                <title>GeometricAI Visualization Server</title>
                <style>
                    body { font-family: Arial, sans-serif; margin: 40px; }
                    h1 { color: #333; }
                    .status { color: green; font-weight: bold; }
                    .info { margin-top: 20px; }
                </style>
            </head>
            <body>
                <h1>GeometricAI Visualization Server</h1>
                <div class="status">Status: Running</div>
                <div class="info">
                    <p>This server generates geometric visualizations for VR using the GeometricAI library.</p>
                    <p>Available datasets:</p>
                    <ul>
                        <li>sphere</li>
                        <li>torus</li>
                        <li>swiss_roll</li>
                        <li>klein_bottle</li>
                        <li>mnist</li>
                        <li>custom_upload</li>
                    </ul>
                    <p>Available visualization types:</p>
                    <ul>
                        <li>embedding</li>
                        <li>manifold_properties</li>
                        <li>neural_network</li>
                        <li>clustering</li>
                        <li>geodesic</li>
                        <li>parallel_transport</li>
                        <li>time_series</li>
                    </ul>
                    <p>Available visualization modes:</p>
                    <ul>
                        <li>points</li>
                        <li>surface</li>
                        <li>wireframe</li>
                        <li>heatmap</li>
                        <li>vector_field</li>
                    </ul>
                    <p>Use POST to /visualize_data with the parameters:</p>
                    <ul>
                        <li>data_source: Dataset name</li>
                        <li>visualization_type: Type of visualization</li>
                        <li>visualization_mode: Rendering mode</li>
                        <li>color_map: (optional) Color map name (viridis, plasma, jet, rainbow)</li>
                        <li>point_size: (optional) Size of points</li>
                        <li>n_clusters: (optional) Number of clusters for clustering visualization</li>
                    </ul>
                </div>
            </body>
            </html>
            """
            
            write(client, "HTTP/1.1 200 OK\r\n")
            write(client, "Content-Type: text/html\r\n")
            write(client, "Content-Length: $(length(html))\r\n")
            write(client, "\r\n")
            write(client, html)
        else
            # Return 404 for any other path
            not_found = "404 Not Found"
            write(client, "HTTP/1.1 404 Not Found\r\n")
            write(client, "Content-Type: text/plain\r\n")
            write(client, "Content-Length: $(length(not_found))\r\n")
            write(client, "\r\n")
            write(client, not_found)
        end
    catch e
        println("Error handling request: ", e)
        # Try to send error response if headers haven't been sent yet
        try
            write(client, "HTTP/1.1 500 Internal Server Error\r\n")
            write(client, "Content-Type: text/plain\r\n")
            write(client, "Content-Length: 21\r\n")
            write(client, "\r\n")
            write(client, "Internal Server Error")
        catch
            # If we can't send the error response, just log it
            println("Unable to send error response")
        end
    finally
        close(client)
    end
end

# Start the server
function run_server(port=8000)
    server = Sockets.listen(Sockets.IPv4(0, 0, 0, 0), port)
    println("Starting GeometricAI Visualization Server on port $(port)...")
    println("Available at: http://localhost:$(port)/")
    
    while true
        try
            client = Sockets.accept(server)
            @async try
                handle_request(client)
            catch e
                println("Error handling request: ", e)
                close(client)
            end
        catch e
            println("Error accepting connection: ", e)
        end
    end
end

# Run the server
run_server()
