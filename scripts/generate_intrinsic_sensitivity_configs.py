#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate intrinsic sensitivity analysis config files for CERBERUS dataset.
This script creates multiple camera config files with perturbed intrinsic parameters.
"""

import os
import yaml
import shutil

# Paths
BASE_CONFIG_PATH = "/home/vv/catkin_ws/src/AirSLAM/configs/camera/cerberus.yaml"
OUTPUT_DIR = "/home/vv/catkin_ws/src/AirSLAM/configs/camera/intrinsic_sensitivity"

def MakeDir(nd):
    """Create directory if it doesn't exist."""
    if not os.path.exists(nd):
        os.makedirs(nd)
        print(f"Created directory: {nd}")

def load_base_config():
    """Load the base CERBERUS camera configuration."""
    if not os.path.exists(BASE_CONFIG_PATH):
        raise FileNotFoundError(f"Base config file not found: {BASE_CONFIG_PATH}")
    
    with open(BASE_CONFIG_PATH, 'r') as f:
        content = f.read()
        # Skip %YAML:1.0 header if present
        if content.startswith('%YAML'):
            lines = content.split('\n')
            # Find first non-comment, non-empty line
            start_idx = 0
            for i, line in enumerate(lines):
                if line.strip() and not line.strip().startswith('%'):
                    start_idx = i
                    break
            content = '\n'.join(lines[start_idx:])
        config = yaml.safe_load(content)
    return config

def save_config(config, output_path):
    """Save configuration to YAML file with proper formatting."""
    with open(output_path, 'w') as f:
        f.write("%YAML:1.0\n")
        f.write("\n")
        # Use custom dumper to preserve list format for T matrices
        class ListDumper(yaml.SafeDumper):
            def represent_list(self, data):
                return self.represent_sequence('tag:yaml.org,2002:seq', data, flow_style=True)
        ListDumper.add_representer(list, ListDumper.represent_list)
        
        # Write top-level fields first
        f.write(f"image_height: {config['image_height']}\n")
        f.write(f"image_width: {config['image_width']}\n")
        f.write(f"use_imu: {config['use_imu']} # CERBERUS uses IMU\n")
        f.write("\n")
        f.write(f"depth_lower_thr: {config['depth_lower_thr']}\n")
        f.write(f"depth_upper_thr: {config['depth_upper_thr']}\n")
        f.write(f"max_y_diff: {config['max_y_diff']}\n")
        f.write("\n")
        f.write("# Calibration\n")
        f.write(f"distortion_type: {config['distortion_type']}  # 0 for undistorted inputs, 1 for radial-tangential: [k1, k2, p1, p2, k3], 2 for equidistant/fisheye:  [k1, k2, k3, k4, 0].\n")
        
        # Write cam0
        f.write("cam0:\n")
        f.write(f"  intrinsics: {config['cam0']['intrinsics']} # fx, fy, cx, cy\n")
        f.write(f"  distortion_coeffs: {config['cam0']['distortion_coeffs']} # KB8 model: k1, k2, k3, k4, 0\n")
        f.write(f"  T_type: {config['cam0']['T_type']}           # 0 for Euroc format, the following T is Tbc. 1 for Kalibr format, the following T is Tcb\n")
        f.write("  T: \n")
        for row in config['cam0']['T']:
            f.write(f"  - {row}\n")
        
        # Write cam1
        f.write("cam1:\n")
        f.write(f"  intrinsics: {config['cam1']['intrinsics']} \n")
        f.write(f"  distortion_coeffs: {config['cam1']['distortion_coeffs']} # KB8 model: k1, k2, k3, k4, 0\n")
        f.write(f"  T_type: {config['cam1']['T_type']}           \n")
        f.write("  T: \n")
        for row in config['cam1']['T']:
            f.write(f"  - {row}\n")
        
        # Write IMU section
        f.write("\n# IMU\n")
        f.write(f"rate_hz: {config['rate_hz']}\n")
        f.write(f"gyroscope_noise_density: {config['gyroscope_noise_density']}     # [ rad / s / sqrt(Hz) ]   ( gyro \"white noise\" )\n")
        f.write(f"gyroscope_random_walk: {config['gyroscope_random_walk']}       # [ rad / s^2 / sqrt(Hz) ] ( gyro bias diffusion )\n")
        f.write(f"accelerometer_noise_density: {config['accelerometer_noise_density']}  # [ m / s^2 / sqrt(Hz) ]   ( accel \"white noise\" )\n")
        f.write(f"accelerometer_random_walk: {config['accelerometer_random_walk']}    # [ m / s^3 / sqrt(Hz) ].  ( accel bias diffusion )\n")
        f.write(f"g_value: {config['g_value']}\n")

def generate_focal_configs(base_config):
    """Group A: Perturb fx, fy (both cameras synchronously) by factors."""
    factors = [0.90, 0.95, 0.98, 1.00, 1.02, 1.05, 1.10]
    generated_files = []
    
    for factor in factors:
        config = yaml.safe_load(yaml.dump(base_config))  # Deep copy
        
        # Perturb fx, fy for both cameras
        config['cam0']['intrinsics'][0] *= factor  # fx
        config['cam0']['intrinsics'][1] *= factor  # fy
        config['cam1']['intrinsics'][0] *= factor  # fx
        config['cam1']['intrinsics'][1] *= factor  # fy
        
        filename = f"cerberus_focal_{factor:.2f}x.yaml"
        output_path = os.path.join(OUTPUT_DIR, filename)
        save_config(config, output_path)
        generated_files.append((filename, f"fx, fy factor: {factor:.2f}x"))
        print(f"Generated: {filename} (fx, fy = {factor:.2f}x)")
    
    return generated_files

def generate_principal_configs(base_config):
    """Group B: Perturb cx, cy (both cameras synchronously) by pixel offsets."""
    offsets = [-50, -20, -10, -5, 0, 5, 10, 20, 50]
    generated_files = []
    
    for offset in offsets:
        config = yaml.safe_load(yaml.dump(base_config))  # Deep copy
        
        # Perturb cx, cy for both cameras
        config['cam0']['intrinsics'][2] += offset  # cx
        config['cam0']['intrinsics'][3] += offset  # cy
        config['cam1']['intrinsics'][2] += offset  # cx
        config['cam1']['intrinsics'][3] += offset  # cy
        
        sign_str = "p" if offset >= 0 else "m"
        abs_offset = abs(offset)
        filename = f"cerberus_principal_{sign_str}{abs_offset}px.yaml"
        output_path = os.path.join(OUTPUT_DIR, filename)
        save_config(config, output_path)
        generated_files.append((filename, f"cx, cy offset: {offset:+d} px"))
        print(f"Generated: {filename} (cx, cy offset = {offset:+d} px)")
    
    return generated_files

def generate_k1_only_configs(base_config):
    """Group C: Perturb k1 only (both cameras synchronously) by factors."""
    factors = [0.5, 0.8, 0.9, 1.0, 1.1, 1.2, 1.5, 2.0]
    generated_files = []
    
    for factor in factors:
        config = yaml.safe_load(yaml.dump(base_config))  # Deep copy
        
        # Perturb k1 for both cameras
        config['cam0']['distortion_coeffs'][0] *= factor  # k1
        config['cam1']['distortion_coeffs'][0] *= factor  # k1
        
        filename = f"cerberus_distort_k1_{factor:.1f}x.yaml"
        output_path = os.path.join(OUTPUT_DIR, filename)
        save_config(config, output_path)
        generated_files.append((filename, f"k1 factor: {factor:.1f}x"))
        print(f"Generated: {filename} (k1 = {factor:.1f}x)")
    
    return generated_files

def generate_distort_all_configs(base_config):
    """Group D: Perturb k1, k2, k3, k4 (all distortion coeffs, both cameras synchronously) by factors."""
    factors = [0.5, 0.8, 0.9, 1.0, 1.1, 1.2, 1.5, 2.0]
    generated_files = []
    
    for factor in factors:
        config = yaml.safe_load(yaml.dump(base_config))  # Deep copy
        
        # Perturb all distortion coefficients for both cameras
        for i in range(4):  # k1, k2, k3, k4
            config['cam0']['distortion_coeffs'][i] *= factor
            config['cam1']['distortion_coeffs'][i] *= factor
        
        filename = f"cerberus_distort_all_{factor:.1f}x.yaml"
        output_path = os.path.join(OUTPUT_DIR, filename)
        save_config(config, output_path)
        generated_files.append((filename, f"k1-k4 factor: {factor:.1f}x"))
        print(f"Generated: {filename} (k1-k4 = {factor:.1f}x)")
    
    return generated_files

def main():
    """Main function to generate all sensitivity config files."""
    print("=" * 60)
    print("CERBERUS Intrinsic Sensitivity Config Generator")
    print("=" * 60)
    
    # Check base config exists
    if not os.path.exists(BASE_CONFIG_PATH):
        print(f"Error: Base config file not found: {BASE_CONFIG_PATH}")
        return
    
    # Create output directory
    MakeDir(OUTPUT_DIR)
    
    # Load base configuration
    print(f"\nLoading base config from: {BASE_CONFIG_PATH}")
    base_config = load_base_config()
    
    # Generate all config groups
    print("\n" + "=" * 60)
    print("Generating config files...")
    print("=" * 60)
    
    all_files = []
    
    print("\n[Group A] Focal length perturbations (fx, fy)...")
    all_files.extend(generate_focal_configs(base_config))
    
    print("\n[Group B] Principal point perturbations (cx, cy)...")
    all_files.extend(generate_principal_configs(base_config))
    
    print("\n[Group C] k1-only distortion perturbations...")
    all_files.extend(generate_k1_only_configs(base_config))
    
    print("\n[Group D] All distortion coefficient perturbations (k1-k4)...")
    all_files.extend(generate_distort_all_configs(base_config))
    
    # Print summary
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"Total config files generated: {len(all_files)}")
    print(f"Output directory: {OUTPUT_DIR}")
    print("\nGenerated files:")
    for filename, description in all_files:
        print(f"  - {filename:40s} ({description})")
    print("\nDone!")

if __name__ == "__main__":
    main()
