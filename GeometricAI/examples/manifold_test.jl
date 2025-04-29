using GeometricAI
using .GeometricAI.GeometricManifolds
using .GeometricAI.GeometricVisualization
using Plots
using LinearAlgebra

# Let's create some interesting 3D data with structure
function generate_structured_data()
    # Create a spiral in 3D
    n_points = 100
    t = range(0, 4π, length=n_points)
    x = cos.(t) .* (1 .+ 0.1 .* t)
    y = sin.(t) .* (1 .+ 0.1 .* t)
    z = t ./ 4
    
    # Add some noise
    noise = 0.1
    x += randn(n_points) * noise
    y += randn(n_points) * noise
    z += randn(n_points) * noise
    
    return hcat(x, y, z)
end
# Generate structured data
data = generate_structured_data()

# Convert to manifold
manifold = data_to_manifold(data)
println("Created manifold with $(manifold.dimension) dimensions")
println("Number of points: ", length(manifold.points))

# Perform clustering on the manifold
n_clusters = 5
assignments, centroids = manifold_clustering(manifold, n_clusters)

# Visualize the original data with cluster assignments
colors = [:red, :blue, :green, :orange, :purple]
plt_data = scatter(data[:, 1], data[:, 2], data[:, 3], 
                   color=[colors[assignments[i]] for i in 1:length(assignments)],
                   marker=:circle, 
                   xlabel="X", ylabel="Y", zlabel="Z",
                   title="Spiral Data with Geometric Clustering",
                   legend=false,
                   camera=(45, 30))
display(plt_data)

# Plot the centroids
centroid_coords = [c.components[2:4] for c in centroids]
scatter!(plt_data, 
         [c[1] for c in centroid_coords],
         [c[2] for c in centroid_coords],
         [c[3] for c in centroid_coords],
         color=:black, marker=:star, markersize=10,
         label="Centroids")
display(plt_data)

# Let's visualize geodesics between points
p1_idx = 1
p2_idx = div(length(manifold.points), 2)
p1 = manifold.points[p1_idx]
p2 = manifold.points[p2_idx]

# Generate points along the geodesic
geodesic_points = [geodesic(manifold, p1, p2, t) for t in 0:0.1:1]
geo_coords = [p.components[2:4] for p in geodesic_points]

# Create a new plot for geodesic visualization
plt_geo = scatter(data[:, 1], data[:, 2], data[:, 3], 
                  color=:lightgray, alpha=0.5, marker=:circle,
                  xlabel="X", ylabel="Y", zlabel="Z",
                  title="Geodesic Path on Manifold",
                  legend=:topright,
                  camera=(45, 30))

# Plot the geodesic path
plot!(plt_geo,
      [c[1] for c in geo_coords],
      [c[2] for c in geo_coords],
      [c[3] for c in geo_coords],
      color=:red, linewidth=3, label="Geodesic")

# Highlight start and end points
scatter!(plt_geo, [data[p1_idx, 1]], [data[p1_idx, 2]], [data[p1_idx, 3]],
         color=:green, marker=:star, markersize=10, label="Start")
scatter!(plt_geo, [data[p2_idx, 1]], [data[p2_idx, 2]], [data[p2_idx, 3]],
         color=:blue, marker=:star, markersize=10, label="End")
display(plt_geo)

# Test distance computations on the manifold
println("\nTesting manifold distance vs Euclidean distance:")
for i in 1:5
    p_a = manifold.points[i]
    p_b = manifold.points[i+5]
    
    # Compute manifold distance
    manifold_dist = manifold_distance(manifold, p_a, p_b)
    
    # Compute Euclidean distance
    coords_a = p_a.components[2:4]
    coords_b = p_b.components[2:4]
    euclidean_dist = norm(coords_a - coords_b)
    
    println("Point $i to $(i+5): Manifold dist = $manifold_dist, Euclidean dist = $euclidean_dist")
end

# Test k-nearest neighbors on the manifold
query_idx = 10
query_point = manifold.points[query_idx]
neighbors, distances = manifold_knn(manifold, query_point, 5)

plt_knn = scatter(data[:, 1], data[:, 2], data[:, 3], 
                  color=:lightgray, alpha=0.5, marker=:circle,
                  xlabel="X", ylabel="Y", zlabel="Z",
                  title="k-Nearest Neighbors on Manifold",
                  legend=:topright,
                  camera=(45, 30))

# Highlight query point
scatter!(plt_knn, [data[query_idx, 1]], [data[query_idx, 2]], [data[query_idx, 3]],
         color=:red, marker=:star, markersize=10, label="Query Point")

# Highlight neighbors
for (i, neighbor_idx) in enumerate(neighbors)
    scatter!(plt_knn, 
             [data[neighbor_idx, 1]], [data[neighbor_idx, 2]], [data[neighbor_idx, 3]],
             color=:blue, marker=:circle, markersize=8,
             label=(i == 1 ? "Neighbors" : ""))
    
    # Draw lines from query to neighbors
    plot!(plt_knn,
          [data[query_idx, 1], data[neighbor_idx, 1]],
          [data[query_idx, 2], data[neighbor_idx, 2]],
          [data[query_idx, 3], data[neighbor_idx, 3]],
          color=:green, alpha=0.5, linestyle=:dash, label="")
end
display(plt_knn)
