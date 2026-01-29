#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Batch run visual odometry for intrinsic sensitivity analysis.
This script runs AirSLAM visual odometry for each sensitivity config file
and saves trajectories in TUM format.
"""

import os
import sys
import subprocess
import time
import shutil

# Paths
WORKSPACE = "/home/vv/catkin_ws"
PACKAGE_NAME = "air_slam"
CONFIG_DIR = "/home/vv/catkin_ws/src/AirSLAM/configs/camera/intrinsic_sensitivity"
OUTPUT_DIR = "/home/vv/catkin_ws/src/AirSLAM/output/intrinsic_sensitivity"
LAUNCH_FILE = "vo_cerberus.launch"
VO_CONFIG_PATH = "/home/vv/catkin_ws/src/AirSLAM/configs/visual_odometry/vo_cerberus.yaml"

# ROS setup paths
ROS_DISTRO = os.environ.get('ROS_DISTRO', 'noetic')  # Default to noetic
ROS_SETUP = f"/opt/ros/{ROS_DISTRO}/setup.bash"
CATKIN_SETUP = os.path.join(WORKSPACE, "devel", "setup.bash")

def MakeDir(nd):
    """Create directory if it doesn't exist."""
    if not os.path.exists(nd):
        os.makedirs(nd)
        print(f"Created directory: {nd}")

def find_config_files():
    """Find all YAML config files in the sensitivity directory."""
    if not os.path.exists(CONFIG_DIR):
        print(f"Error: Config directory not found: {CONFIG_DIR}")
        print("Please run generate_intrinsic_sensitivity_configs.py first.")
        return []
    
    config_files = []
    for filename in sorted(os.listdir(CONFIG_DIR)):
        if filename.endswith('.yaml') and filename.startswith('cerberus_'):
            config_files.append(filename)
    
    return config_files

def get_trajectory_name(config_filename):
    """Convert config filename to trajectory filename."""
    # Remove .yaml extension and add _trajectory.txt
    base_name = config_filename.replace('.yaml', '')
    return f"{base_name}_trajectory.txt"

def run_visual_odometry(dataroot, camera_config_path, output_trajectory_path):
    """
    Run visual odometry with specified camera config.
    
    Args:
        dataroot: Path to CERBERUS dataset
        camera_config_path: Path to camera config YAML file
        output_trajectory_path: Path where trajectory will be saved
    """
    # Create temporary saving directory for this run
    temp_saving_dir = os.path.join(OUTPUT_DIR, "temp_run")
    MakeDir(temp_saving_dir)
    
    # Check if ROS setup files exist
    if not os.path.exists(ROS_SETUP):
        raise FileNotFoundError(f"ROS setup file not found: {ROS_SETUP}. Please check ROS installation.")
    if not os.path.exists(CATKIN_SETUP):
        raise FileNotFoundError(f"Catkin setup file not found: {CATKIN_SETUP}. Please run 'catkin_make' first.")
    
    # Construct bash command that sources ROS and catkin workspace, then runs roslaunch
    roslaunch_cmd = (
        f"source {ROS_SETUP} && "
        f"source {CATKIN_SETUP} && "
        f"roslaunch {PACKAGE_NAME} {LAUNCH_FILE} "
        f"dataroot:={dataroot} "
        f"camera_config_path:={camera_config_path} "
        f"saving_dir:={temp_saving_dir} "
        f"visualization:=false"
    )
    
    print(f"Running roslaunch with camera config: {camera_config_path}")
    
    try:
        # Run roslaunch (this will block until completion)
        result = subprocess.run(
            ["bash", "-c", roslaunch_cmd],
            cwd=WORKSPACE,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=3600  # 1 hour timeout per run
        )
        
        # Find trajectory file (usually trajectory_v0.txt)
        trajectory_source = os.path.join(temp_saving_dir, "trajectory_v0.txt")
        if os.path.exists(trajectory_source):
            # Copy to final location
            shutil.copy2(trajectory_source, output_trajectory_path)
            print(f"Trajectory saved to: {output_trajectory_path}")
            return True
        else:
            print(f"Warning: Trajectory file not found at {trajectory_source}")
            # Check for keyframe trajectory
            keyframe_traj = os.path.join(temp_saving_dir, "keyframe_trajectory.txt")
            if os.path.exists(keyframe_traj):
                shutil.copy2(keyframe_traj, output_trajectory_path)
                print(f"Using keyframe trajectory: {output_trajectory_path}")
                return True
            return False
            
    except subprocess.TimeoutExpired:
        print(f"Error: Timeout after 1 hour for {camera_config_path}")
        return False
    except subprocess.CalledProcessError as e:
        print(f"Error running visual odometry: {e}")
        print(f"Output: {e.stdout}")
        return False
    finally:
        # Clean up temporary directory (keep trajectory file)
        # We'll clean it up after copying, but keep it for debugging if needed
        pass

def main():
    """Main function to run batch visual odometry."""
    print("=" * 60)
    print("CERBERUS Intrinsic Sensitivity Batch Trajectory Generator")
    print("=" * 60)
    
    # Check ROS environment
    print(f"\nChecking ROS environment...")
    print(f"ROS_DISTRO: {ROS_DISTRO}")
    if not os.path.exists(ROS_SETUP):
        print(f"Error: ROS setup file not found: {ROS_SETUP}")
        print("Please install ROS or set ROS_DISTRO environment variable.")
        sys.exit(1)
    if not os.path.exists(CATKIN_SETUP):
        print(f"Error: Catkin setup file not found: {CATKIN_SETUP}")
        print("Please run 'cd {} && catkin_make' first.".format(WORKSPACE))
        sys.exit(1)
    print("✓ ROS environment OK")
    
    # Check for dataroot argument
    if len(sys.argv) < 2:
        print("\nUsage: python3 run_intrinsic_sensitivity_batch.py <dataroot>")
        print("Example: python3 run_intrinsic_sensitivity_batch.py /media/vv/zyy/DARPA-CERBERUS/seq0")
        sys.exit(1)
    
    dataroot = sys.argv[1]
    if not os.path.exists(dataroot):
        print(f"Error: Dataset directory not found: {dataroot}")
        sys.exit(1)
    
    print(f"\nDataset root: {dataroot}")
    
    # Check config directory exists
    if not os.path.exists(CONFIG_DIR):
        print(f"Error: Config directory not found: {CONFIG_DIR}")
        print("Please run generate_intrinsic_sensitivity_configs.py first.")
        sys.exit(1)
    
    # Create output directory
    MakeDir(OUTPUT_DIR)
    
    # Find all config files
    config_files = find_config_files()
    if not config_files:
        print("No config files found!")
        sys.exit(1)
    
    print(f"\nFound {len(config_files)} config files to process")
    print("=" * 60)
    
    # Process each config file
    successful = 0
    failed = 0
    
    for idx, config_filename in enumerate(config_files, 1):
        print(f"\n[{idx}/{len(config_files)}] Processing: {config_filename}")
        print("-" * 60)
        
        camera_config_path = os.path.join(CONFIG_DIR, config_filename)
        trajectory_filename = get_trajectory_name(config_filename)
        output_trajectory_path = os.path.join(OUTPUT_DIR, trajectory_filename)
        
        # Skip if trajectory already exists
        if os.path.exists(output_trajectory_path):
            print(f"Trajectory already exists: {output_trajectory_path}")
            print("Skipping...")
            successful += 1
            continue
        
        # Run visual odometry
        start_time = time.time()
        success = run_visual_odometry(dataroot, camera_config_path, output_trajectory_path)
        elapsed_time = time.time() - start_time
        
        if success:
            successful += 1
            print(f"✓ Completed in {elapsed_time:.1f} seconds")
        else:
            failed += 1
            print(f"✗ Failed after {elapsed_time:.1f} seconds")
    
    # Print summary
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"Total configs processed: {len(config_files)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Output directory: {OUTPUT_DIR}")
    print("\nDone!")

if __name__ == "__main__":
    main()
