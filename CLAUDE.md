# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build Commands

This is a ROS (Robot Operating System) package that uses catkin for building:

```bash
# Build the entire workspace (from catkin_ws directory)
cd ~/catkin_ws
catkin_make
source ~/catkin_ws/devel/setup.bash

# Build only this package
catkin_make --only-pkg-with-deps air_slam
```

## Running AirSLAM

AirSLAM has three main operational modes, each with specific launch files:

### Visual Odometry/SLAM (Mapping)
```bash
# EuRoC dataset
roslaunch air_slam vo_euroc.launch

# RealSense camera
roslaunch air_slam realsense_ros.launch

# Other datasets: vo_oivio.launch, vo_tartanair.launch, vo_uma_bumblebee.launch
```

### Map Refinement (Loop Closure & Optimization)
```bash
# EuRoC dataset
roslaunch air_slam mr_euroc.launch

# RealSense camera  
roslaunch air_slam mr_realsense.launch
```

### Relocalization
```bash
# EuRoC dataset
roslaunch air_slam reloc_euroc.launch

# RealSense camera
roslaunch air_slam reloc_realsense.launch
```

## Key Architecture Components

AirSLAM is a hybrid visual SLAM system combining deep learning feature detection with traditional optimization:

- **MapBuilder**: Core SLAM pipeline handling feature extraction, tracking, and keyframe insertion. Uses dual threading for feature extraction and pose tracking.
- **MapRefiner**: Handles loop closure detection, pose graph optimization, and map merging using DBoW2 vocabulary.
- **MapUser**: Manages relocalization queries against pre-built maps using feature matching and database lookups.

The system supports both stereo (V-SLAM) and visual-inertial (VI-SLAM) modes.

## Configuration System

All parameters are managed through YAML config files in the `configs/` directory:
- `configs/camera/`: Camera calibration parameters for different datasets
- `configs/visual_odometry/`: VO/VIO pipeline parameters
- `configs/map_refinement/`: Loop closure and optimization settings
- `configs/relocalization/`: Relocalization pipeline parameters

Launch files automatically load the appropriate config based on dataset type.

## Neural Network Components

The system uses TensorRT-accelerated neural networks:
- **SuperPoint**: Keypoint detection and descriptor extraction
- **SuperGlue/LightGlue**: Feature matching networks
- **PLNet**: Line segment detection

Pre-compiled models are stored in `output/` directory as `.engine` and `.onnx` files.

## Dataset Organization

Input data should follow ASL (Autonomous Systems Lab) format:
```
dataroot/
├── cam0/data/  # Left camera images
├── cam1/data/  # Right camera images (stereo)
└── imu0/data.csv  # IMU data (optional)
```

## Evaluation and Batch Processing

Python scripts in `scripts/` directory provide batch processing:
- `run_batch_visual_odometry.py`: Batch VO processing across datasets
- `run_batch_map_refinement.py`: Batch map optimization
- `run_batch_relocalization.py`: Batch relocalization testing
- `evaluation.py`: Trajectory evaluation using EVO toolbox

## Dependencies

Key external dependencies:
- OpenCV 4.2, Eigen3, G2O, Ceres 2.0.0
- TensorRT 8.6.1.6, CUDA 12.1
- ROS Noetic with standard packages
- DBoW2 (included in 3rdparty/)

Docker container available: `xukuanhit/air_slam:v4`