import open3d as o3d
import numpy as np
import json
import os
import time

def write_scenario_metadata(scenario_dir: str, scenario_id: str):
    """Writes the required metadata and calibration JSON files to the scenario folder."""
    
    # 1. meta.json
    meta_data = {
      "scenario_id": scenario_id,
      "track": "A",
      "world_id": "dev"
    }
    with open(os.path.join(scenario_dir, "meta.json"), "w") as f:
        json.dump(meta_data, f, indent=2)

    # 2. calib.json
    calib_data = {
      "T_base_lidar": [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0]
      ],
      "T_base_camera": [
        [0.984807753012208, 0.0, -0.17364817766693033, 0.1],
        [0.0, 1.0, 0.0, 0.0],
        [0.17364817766693033, 0.0, 0.984807753012208, 0.0],
        [0.0, 0.0, 0.0, 1.0]
      ],
      "gravity_in_base": [0.0, 0.0, -9.81],
      "lidar": {
        "beams": 32,
        "horizontal_samples": 1800,
        "vertical_min_deg": -15.0,
        "vertical_max_deg": 45.0,
        "range_min_m": 0.5,
        "range_max_m": 70.0
      },
      "camera": {
        "width_px": 1280,
        "height_px": 800,
        "hfov_deg": 90.0
      }
    }
    with open(os.path.join(scenario_dir, "calib.json"), "w") as f:
        json.dump(calib_data, f, indent=2)

    # 3. camera_info.json
    camera_data = {
      "width": 1280,
      "height": 800,
      "K": [
        640.0002288818359, 0.0, 640.0, 
        0.0, 640.0002479553223, 400.0, 
        0.0, 0.0, 1.0
      ],
      "distortion": [0.0, 0.0, 0.0, 0.0, 0.0]
    }
    with open(os.path.join(scenario_dir, "camera_info.json"), "w") as f:
        json.dump(camera_data, f, indent=2)


def generate_single_scan(map_pts: np.ndarray, base_dir: str, scenario_id: str, 
                         pose_x: float, pose_y: float, pose_yaw: float, gt_file: str):
    """Slices a sensor-compliant scenario from the global map array."""
    scenario_dir = os.path.join(base_dir, "A", scenario_id)
    os.makedirs(scenario_dir, exist_ok=True)
    
    # 1. Define Sensor Rig Matrix (Z is fixed at 1.0 m)
    pose_z = 1.0 
    c, s = np.cos(pose_yaw), np.sin(pose_yaw)
    T_sensor_world = np.array([
        [c, -s, 0.0, pose_x],
        [s,  c, 0.0, pose_y],
        [0.0, 0.0, 1.0, pose_z],
        [0.0, 0.0, 0.0, 1.0]
    ])
    T_world_sensor = np.linalg.inv(T_sensor_world)
    
    # 2. Transform global points to unaligned local sensor frame
    ones = np.ones((map_pts.shape[0], 1))
    pts_h = np.hstack([map_pts, ones])
    pts_sensor = (T_world_sensor @ pts_h.T).T[:, :3]
    
    # 3. Apply Sensor Specifications (Range & FOV)
    x, y, z = pts_sensor[:, 0], pts_sensor[:, 1], pts_sensor[:, 2]
    r = np.linalg.norm(pts_sensor, axis=1)
    
    valid_range = (r >= 0.5) & (r <= 70.0)
    pts_sensor = pts_sensor[valid_range]
    x, y, z, r = x[valid_range], y[valid_range], z[valid_range], r[valid_range]
    
    azimuth_deg = np.where(np.degrees(np.arctan2(y, x)) < 0, np.degrees(np.arctan2(y, x)) + 360.0, np.degrees(np.arctan2(y, x)))
    elevation_deg = np.degrees(np.arcsin(np.clip(z / r, -1.0, 1.0)))
    
    valid_fov = (elevation_deg >= -15.0) & (elevation_deg <= 45.0)
    pts_sensor = pts_sensor[valid_fov]
    r, azimuth_deg, elevation_deg = r[valid_fov], azimuth_deg[valid_fov], elevation_deg[valid_fov]
    
    # 4. Ray-Binning (32 beams x 1800 samples) and Occlusion Filtering
    beam_step = (45.0 - -15.0) / 31
    h_step = 360.0 / 1800
    
    beam_indices = np.clip(np.round((elevation_deg - -15.0) / beam_step).astype(int), 0, 31)
    h_indices = np.clip(np.floor(azimuth_deg / h_step).astype(int), 0, 1799)
    
    bin_keys = beam_indices * 1800 + h_indices
    sort_idx = np.argsort(r)
    
    _, unique_idx = np.unique(bin_keys[sort_idx], return_index=True)
    final_pts = pts_sensor[sort_idx][unique_idx]
    final_r = r[sort_idx][unique_idx]
    
    # 5. Inject 0.02m Gaussian Noise and Save Point Cloud
    noisy_r = np.clip(final_r + np.random.normal(0.0, 0.02, size=final_r.shape), 0.5, 70.0)
    noisy_pts = (final_pts / final_r[:, np.newaxis]) * noisy_r[:, np.newaxis]
    
    pcd_out = o3d.geometry.PointCloud()
    pcd_out.points = o3d.utility.Vector3dVector(noisy_pts)
    o3d.io.write_point_cloud(os.path.join(scenario_dir, "lidar.pcd"), pcd_out, write_ascii=False)
    
    # 6. Write KITTI 3x4 Ground Truth Format (Updated to Match Exact Scientific Notation)
    kitti_matrix = [c, -s, 0.0, pose_x, s, c, 0.0, pose_y, 0.0, 0.0, 1.0, pose_z]
    
    # Formats float to scientific notation with exactly 9 decimal places
    kitti_str = " ".join([f"{v:.9e}" for v in kitti_matrix]) 
    
    with open(gt_file, "a") as f:
        f.write(f"{scenario_id} {kitti_str}\n")
        
    # 7. Write accompanying JSON metadata
    write_scenario_metadata(scenario_dir, scenario_id)


def batch_generate_scenarios(map_path: str, base_dir: str, num_scenarios: int = 20, start_index: int = 40):
    """Loads the map once and iterates sequentially to generate a batch of scenarios."""
    print(f"Loading global map from {map_path} into memory...")
    pcd_map = o3d.io.read_point_cloud(map_path)
    map_pts = np.asarray(pcd_map.points)
    
    # Set this to exactly match your dev folder structure
    gt_dir = os.path.join(base_dir, "gt")
    os.makedirs(gt_dir, exist_ok=True)
    gt_file = os.path.join(gt_dir, "A.txt")

    print(f"Generating {num_scenarios} randomized scenarios starting from ID {start_index:06d}...")
    
    for i in range(start_index, start_index + num_scenarios):
        scenario_id = f"{i:06d}"
        
        # Bounding box derived dynamically from the map points (with a small margin to stay inside)
        x_min, x_max = map_pts[:, 0].min(), map_pts[:, 0].max()
        y_min, y_max = map_pts[:, 1].min(), map_pts[:, 1].max()
        
        rand_x = np.random.uniform(x_min + 1.0, x_max - 1.0)
        rand_y = np.random.uniform(y_min + 1.0, y_max - 1.0)
        # Randomize Yaw for a full 360-degree spread
        rand_yaw = np.random.uniform(0.0, 2 * np.pi)
        
        generate_single_scan(
            map_pts=map_pts, 
            base_dir=base_dir, 
            scenario_id=scenario_id, 
            pose_x=rand_x, 
            pose_y=rand_y, 
            pose_yaw=rand_yaw,
            gt_file=gt_file
        )
        print(f"  -> Generated {scenario_id} at X:{rand_x:.1f}, Y:{rand_y:.1f}, Yaw:{np.degrees(rand_yaw):.1f}°")

    print("\nBatch generation complete!")


if __name__ == "__main__":
    # Forces a unique, time-based seed for every script execution
    np.random.seed(int(time.time()))

    # Point base_dir to scenarios/dev so it writes straight to your existing evaluation folder
    batch_generate_scenarios(
        map_path="map/prior_map.pcd",
        base_dir="scenarios/dev", 
        num_scenarios=40,
        start_index=0
    )