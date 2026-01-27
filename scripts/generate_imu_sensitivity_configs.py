#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
Generate CERBERUS IMU noise-density sensitivity configs.

We only perturb:
  - gyroscope_noise_density
  - accelerometer_noise_density

Three groups:
  A) gyro only: cerberus_gyro_{multiplier}x.yaml
  B) acc only:  cerberus_acc_{multiplier}x.yaml
  C) both:      cerberus_imu_{multiplier}x.yaml

Output:
  /airslam/configs/camera/imu_sensitivity/   (in docker)
  configs/camera/imu_sensitivity/            (local repo)
"""

from __future__ import annotations

import os
from pathlib import Path
import yaml


MULTIPLIERS = [1, 2, 5, 10, 20, 50, 100]

# If the base yaml has these keys, we'll read them; otherwise fall back.
FALLBACK_ORIG_GYRO_NOISE = 1.7e-04  # rad/s/√Hz
FALLBACK_ORIG_ACC_NOISE = 2.0e-03   # m/s²/√Hz


def load_yaml_config(file_path: str) -> dict:
    """Load YAML, ignoring optional '%YAML:1.0' header line."""
    with open(file_path, "r") as f:
        content = f.read()
    if content.startswith("%YAML"):
        lines = content.splitlines()
        content = "\n".join([ln for ln in lines if not ln.startswith("%YAML")])
    data = yaml.safe_load(content)
    if data is None:
        raise RuntimeError(f"Empty yaml: {file_path}")
    return data


def dump_yaml_with_header(data: dict, out_path: str) -> None:
    with open(out_path, "w") as f:
        f.write("%YAML:1.0\n\n")
        yaml.dump(data, f, default_flow_style=None, sort_keys=False, allow_unicode=True)


def resolve_paths() -> tuple[str, str]:
    """Return (base_config_path, output_dir)."""
    if os.path.exists("/airslam/configs/camera/cerberus.yaml"):
        return "/airslam/configs/camera/cerberus.yaml", "/airslam/configs/camera/imu_sensitivity"
    if os.path.exists("configs/camera/cerberus.yaml"):
        return "configs/camera/cerberus.yaml", "configs/camera/imu_sensitivity"
    # fallback to user's machine path from previous usage
    return "/home/zyy/Algs/airslam/configs/camera/cerberus.yaml", "/home/zyy/Algs/airslam/configs/camera/imu_sensitivity"


def get_orig_values(base: dict) -> tuple[float, float]:
    gyro = base.get("gyroscope_noise_density", FALLBACK_ORIG_GYRO_NOISE)
    acc = base.get("accelerometer_noise_density", FALLBACK_ORIG_ACC_NOISE)
    return float(gyro), float(acc)


def main() -> None:
    base_config_path, output_dir = resolve_paths()
    print("=" * 60)
    print("CERBERUS IMU Noise-Density Sensitivity Config Generator")
    print("=" * 60)
    print(f"Base config: {base_config_path}")
    print(f"Output dir:  {output_dir}")

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    base = load_yaml_config(base_config_path)
    orig_gyro, orig_acc = get_orig_values(base)

    # Group A: gyro only
    gyro_files: list[tuple[str, float]] = []
    for m in MULTIPLIERS:
        data = dict(base)  # shallow copy ok (we only overwrite top-level keys)
        data["gyroscope_noise_density"] = orig_gyro * m
        out_name = f"cerberus_gyro_{m}x.yaml"
        out_path = os.path.join(output_dir, out_name)
        dump_yaml_with_header(data, out_path)
        gyro_files.append((out_name, data["gyroscope_noise_density"]))

    # Group B: acc only
    acc_files: list[tuple[str, float]] = []
    for m in MULTIPLIERS:
        data = dict(base)
        data["accelerometer_noise_density"] = orig_acc * m
        out_name = f"cerberus_acc_{m}x.yaml"
        out_path = os.path.join(output_dir, out_name)
        dump_yaml_with_header(data, out_path)
        acc_files.append((out_name, data["accelerometer_noise_density"]))

    # Group C: both
    imu_files: list[tuple[str, float, float]] = []
    for m in MULTIPLIERS:
        data = dict(base)
        data["gyroscope_noise_density"] = orig_gyro * m
        data["accelerometer_noise_density"] = orig_acc * m
        out_name = f"cerberus_imu_{m}x.yaml"
        out_path = os.path.join(output_dir, out_name)
        dump_yaml_with_header(data, out_path)
        imu_files.append((out_name, data["gyroscope_noise_density"], data["accelerometer_noise_density"]))

    print("\n生成完成！")
    print(f"\n陀螺仪噪声实验 ({len(gyro_files)}个文件):")
    for name, val in gyro_files:
        m = int(name.split("_")[-1].split("x")[0])
        print(f"  {name:<24} → gyro_noise = {val:.2e} ({m}×)")

    print(f"\n加速度计噪声实验 ({len(acc_files)}个文件):")
    for name, val in acc_files:
        m = int(name.split("_")[-1].split("x")[0])
        print(f"  {name:<24} → acc_noise  = {val:.2e} ({m}×)")

    print(f"\n联合噪声实验 ({len(imu_files)}个文件):")
    for name, g, a in imu_files:
        m = int(name.split("_")[-1].split("x")[0])
        print(f"  {name:<24} → gyro={g:.2e}, acc={a:.2e} ({m}×)")


if __name__ == "__main__":
    main()


