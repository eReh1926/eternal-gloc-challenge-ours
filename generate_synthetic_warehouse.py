import numpy as np
import open3d as o3d
import argparse

def generate_plane(x_range, y_range, z_val, density=0.1):
    x = np.arange(x_range[0], x_range[1], density)
    y = np.arange(y_range[0], y_range[1], density)
    if len(x) == 0 or len(y) == 0:
        return np.empty((0, 3))
    xx, yy = np.meshgrid(x, y)
    zz = np.full_like(xx, z_val)
    return np.column_stack((xx.flatten(), yy.flatten(), zz.flatten()))

def generate_box(x_range, y_range, z_range, density=0.1):
    # Generates a hollow box (just the surfaces)
    points = []
    
    # Top and Bottom
    points.append(generate_plane(x_range, y_range, z_range[0], density))
    points.append(generate_plane(x_range, y_range, z_range[1], density))
    
    # Front and Back (XZ planes)
    x = np.arange(x_range[0], x_range[1], density)
    z = np.arange(z_range[0], z_range[1], density)
    if len(x) > 0 and len(z) > 0:
        xx, zz = np.meshgrid(x, z)
        yy_front = np.full_like(xx, y_range[0])
        yy_back = np.full_like(xx, y_range[1])
        points.append(np.column_stack((xx.flatten(), yy_front.flatten(), zz.flatten())))
        points.append(np.column_stack((xx.flatten(), yy_back.flatten(), zz.flatten())))
    
    # Left and Right (YZ planes)
    y = np.arange(y_range[0], y_range[1], density)
    z = np.arange(z_range[0], z_range[1], density)
    if len(y) > 0 and len(z) > 0:
        yy, zz = np.meshgrid(y, z)
        xx_left = np.full_like(yy, x_range[0])
        xx_right = np.full_like(yy, x_range[1])
        points.append(np.column_stack((xx_left.flatten(), yy.flatten(), zz.flatten())))
        points.append(np.column_stack((xx_right.flatten(), yy.flatten(), zz.flatten())))
    
    if points:
        return np.vstack(points)
    return np.empty((0, 3))

def generate_rack_unit(x_range, y_range, height, density=0.1):
    points = []
    
    # Racks have multiple levels (e.g., every 3 meters)
    levels = np.arange(0, height + 0.1, 3.0)
    
    # 1. Horizontal Shelves
    for z in levels:
        points.append(generate_plane(x_range, y_range, z, density))
        
    # 2. Vertical Posts
    # Place posts every 2.5m along the X axis
    x_posts = np.arange(x_range[0], x_range[1] + 0.1, 2.5)
    for xp in x_posts:
        if xp > x_range[1]: break
        # A post is a vertical line from 0 to height
        z_post = np.arange(0, height, density)
        xp_arr = np.full_like(z_post, xp)
        y_front = np.full_like(z_post, y_range[0])
        y_back = np.full_like(z_post, y_range[1])
        points.append(np.column_stack((xp_arr, y_front, z_post)))
        points.append(np.column_stack((xp_arr, y_back, z_post)))
        
    # 3. Boxes on the shelves
    # To maintain repetition, place identical boxes uniformly on every shelf
    box_length = 2.0
    box_width = (y_range[1] - y_range[0]) - 0.4 # Slightly narrower than the rack
    box_height = 2.0
    box_gap = 0.5
    
    for z in levels[:-1]: # Don't place boxes on the very top shelf
        for bx in np.arange(x_range[0] + box_gap, x_range[1] - box_length, box_length + box_gap):
            by = y_range[0] + 0.2
            bz = z
            points.append(generate_box((bx, bx + box_length), 
                                       (by, by + box_width), 
                                       (bz, bz + box_height), 
                                       density))
            
    if points:
        return np.vstack(points)
    return np.empty((0, 3))

def build_warehouse(length=350, width=275, height=40, density=0.1):
    print(f"Building warehouse point cloud ({length}x{width}x{height}m)...")
    all_points = []
    
    # 1. Floor and Ceiling
    print(" -> Generating Floor and Ceiling")
    all_points.append(generate_plane((0, length), (0, width), 0, density))
    all_points.append(generate_plane((0, length), (0, width), height, density))
    
    # 2. Outer Walls
    print(" -> Generating Walls")
    # Front & Back
    x = np.arange(0, length, density)
    z = np.arange(0, height, density)
    xx, zz = np.meshgrid(x, z)
    all_points.append(np.column_stack((xx.flatten(), np.zeros_like(xx).flatten(), zz.flatten())))
    all_points.append(np.column_stack((xx.flatten(), np.full_like(xx, width).flatten(), zz.flatten())))
    # Left & Right
    y = np.arange(0, width, density)
    yy, zz = np.meshgrid(y, z)
    all_points.append(np.column_stack((np.zeros_like(yy).flatten(), yy.flatten(), zz.flatten())))
    all_points.append(np.column_stack((np.full_like(yy, length).flatten(), yy.flatten(), zz.flatten())))
    
    # 3. Structural Columns (every 20m)
    print(" -> Generating Structural Columns")
    col_size = 0.5
    for cx in np.arange(20, length, 20):
        for cy in np.arange(20, width, 20):
            # Represent columns as vertical lines or small boxes to save memory
            z_col = np.arange(0, height, density)
            x_col = np.full_like(z_col, cx)
            y_col = np.full_like(z_col, cy)
            all_points.append(np.column_stack((x_col, y_col, z_col)))
            # Thicken a bit
            all_points.append(np.column_stack((x_col+col_size, y_col, z_col)))
            all_points.append(np.column_stack((x_col, y_col+col_size, z_col)))

    # 4. Racks (Repetitive blocks)
    # 5m row pitch, 52m block length
    print(" -> Generating Multi-level Racks with Boxes")
    rack_height = 15
    rack_width = 2
    rack_length = 50
    rack_gap = 2
    
    for rx in np.arange(10, length - 10, rack_length + rack_gap):
        # 5m pitch, starting from y=10 to y=width-10
        for ry in np.arange(10, width - 10, 5):
            r_points = generate_rack_unit((rx, min(rx + rack_length, length - 10)), 
                                          (ry, ry + rack_width), 
                                          rack_height, 
                                          density)
            all_points.append(r_points)
            
    # 5. Ceiling Details (HVAC/Trusses) - Important for disambiguation
    print(" -> Generating Disambiguating Ceiling Details")
    # Randomly scatter some large boxes near the ceiling
    np.random.seed(42) # Deterministic
    num_hvac = 100
    for _ in range(num_hvac):
        hx = np.random.uniform(10, length - 10)
        hy = np.random.uniform(10, width - 10)
        hz = np.random.uniform(25, 38)
        
        h_size_x = np.random.uniform(2, 8)
        h_size_y = np.random.uniform(2, 8)
        h_size_z = np.random.uniform(1, 4)
        
        all_points.append(generate_box((hx, hx + h_size_x), 
                                       (hy, hy + h_size_y), 
                                       (hz, hz + h_size_z), 
                                       density))

    points_array = np.vstack(all_points)
    print(f"Generated {len(points_array)} raw points.")
    return points_array

def main():
    parser = argparse.ArgumentParser(description="Generate synthetic warehouse PCD")
    parser.add_argument("--length", type=float, default=350, help="Warehouse length in X")
    parser.add_argument("--width", type=float, default=275, help="Warehouse width in Y")
    parser.add_argument("--height", type=float, default=40, help="Warehouse height in Z")
    parser.add_argument("--density", type=float, default=0.1, help="Point density (m between points)")
    parser.add_argument("--voxel_size", type=float, default=0.1, help="Final voxel downsample size")
    parser.add_argument("--out", type=str, default="350_275_highres.pcd", help="Output PCD file")
    
    args = parser.parse_args()
    
    raw_points = build_warehouse(args.length, args.width, args.height, args.density)
    
    print("Converting to Open3D PointCloud...")
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(raw_points)
    
    print(f"Voxel downsampling (size={args.voxel_size})...")
    pcd_down = pcd.voxel_down_sample(voxel_size=args.voxel_size)
    print(f"Final point count: {len(pcd_down.points)}")
    
    print(f"Saving to {args.out}...")
    o3d.io.write_point_cloud(args.out, pcd_down)
    print("Done!")

if __name__ == "__main__":
    main()
