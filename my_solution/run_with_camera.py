import os
import json
import numpy as np
import open3d as o3d
from baselines.bl_bbs.run import (
    RESOLUTION_M,
    YAW_STEP_DEG,
    FINE_YAW_STEP_DEG,
    FINE_YAW_WIN_DEG,
    ICP_CROP_RADIUS_M,
    SENSOR_HEIGHT_M,
    build_slice_bands,
    match_scan_to_map,
    refine_pose,
    pose_matrix_from_xy_yaw,
)
from baselines.common.submission_writer import SubmissionWriter

# Import our wrappers
from my_solution.deeplsd import DeepLSD

# Paths
WORKSPACE = os.path.abspath(os.path.dirname(__file__))
MODEL_DEEPLSD = os.path.join(WORKSPACE, "models", "deeplsd.onnx")

# Initialize model (singleton)
_deeplsd = DeepLSD(MODEL_DEEPLSD)

def process_scenario(scenario_dir, map_points_shifted, length, width, slice_bands, slice_weights, query_half_extent_m, x_min, y_min):
    # Load LiDAR scan
    lidar_path = os.path.join(scenario_dir, "lidar.pcd")
    scan = np.asarray(o3d.io.read_point_cloud(lidar_path).points)

    # Camera heading via DeepLSD
    cam_path = os.path.join(scenario_dir, "camera.png")
    yaw_cam = _deeplsd.dominant_yaw(cam_path)

    # Run original scan-to-map matching (full yaw grid)
    x, y, yaw_bbs, score, per_slice = match_scan_to_map(
        scan,
        map_points_shifted,
        length,
        width,
        slice_bands,
        slice_weights,
        resolution=RESOLUTION_M,
        yaw_step_deg=YAW_STEP_DEG,
        query_half_extent_m=query_half_extent_m,
        fine_yaw_step_deg=FINE_YAW_STEP_DEG,
        fine_yaw_win_deg=FINE_YAW_WIN_DEG,
    )

    # Replace yaw with camera estimate (keep translation from BBS)
    yaw = yaw_cam

    # ICP refinement around the translated pose
    local_map = o3d.geometry.PointCloud()
    local_map.points = o3d.utility.Vector3dVector(
        map_points_shifted - np.array([x_min, y_min, 0.0])
    )
    # Crop map for ICP
    # Here we reuse the original ICP crop logic
    from baselines.common.icp import crop_map_near
    local_map_np = crop_map_near(map_points_shifted, x, y, ICP_CROP_RADIUS_M)
    if local_map_np.shape[0] > 100:
        x, y, yaw, fitness = refine_pose(scan, local_map_np, x, y, yaw, init_z=SENSOR_HEIGHT_M)
    else:
        fitness = 0.0

    return x, y, yaw, score, fitness, per_slice

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", required=True)
    parser.add_argument("--map", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    # Load map once
    map_pcd = o3d.io.read_point_cloud(args.map)
    map_pts = np.asarray(map_pcd.points)
    x_min, x_max = map_pts[:, 0].min(), map_pts[:, 0].max()
    y_min, y_max = map_pts[:, 1].min(), map_pts[:, 1].max()
    z_min, z_max = map_pts[:, 2].min(), map_pts[:, 2].max()
    length, width = x_max - x_min, y_max - y_min
    # Shift map to origin
    map_shifted = map_pts - np.array([x_min, y_min, 0.0])

    slice_bands, slice_weights = build_slice_bands(z_min, z_max)
    query_half_extent_m = min(75.0, min(length, width) / 2.5)

    writer = SubmissionWriter(args.out)
    scenario_ids = sorted(
        d for d in os.listdir(args.scenarios) if os.path.isdir(os.path.join(args.scenarios, d))
    )

    # We enforce a single worker as requested
    for sid in scenario_ids:
        scenario_path = os.path.join(args.scenarios, sid)
        x, y, yaw, score, fitness, per_slice = process_scenario(
            scenario_path,
            map_shifted,
            length,
            width,
            slice_bands,
            slice_weights,
            query_half_extent_m,
            x_min,
            y_min,
        )
        # Convert back to original map frame
        T = pose_matrix_from_xy_yaw(x + x_min, y + y_min, yaw, z=SENSOR_HEIGHT_M)
        writer.add(sid, T, weight=1.0, k=0)
        print(
            f"{sid}: BBS yaw={np.degrees(yaw):.1f} deg, Cam yaw={np.degrees(yaw_cam):.1f} deg, score={score:.1f}, icp_fitness={fitness:.2f}"
        )
    writer.write()

if __name__ == "__main__":
    main()
