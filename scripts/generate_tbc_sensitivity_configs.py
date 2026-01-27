#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
Generate CERBERUS Tbc (Camera-IMU外参) sensitivity configs.

参考: /airslam/scripts/generate_imu_sensitivity_configs.py

扰动类型（6组实验）：
  - roll扰动 → cerberus_tbc_roll_{value}deg.yaml
  - pitch扰动 → cerberus_tbc_pitch_{value}deg.yaml
  - yaw扰动 → cerberus_tbc_yaw_{value}deg.yaml
  - tx扰动 → cerberus_tbc_tx_{value}cm.yaml
  - ty扰动 → cerberus_tbc_ty_{value}cm.yaml
  - tz扰动 → cerberus_tbc_tz_{value}cm.yaml

输出:
  /airslam/configs/camera/tbc_sensitivity/   (in docker)
  configs/camera/tbc_sensitivity/            (local repo)
"""

from __future__ import annotations

import os
from pathlib import Path
import yaml
import numpy as np
from scipy.spatial.transform import Rotation as R


# 扰动步长（精简为每组5个值，只用正值）
ROTATION_PERTURBATIONS = [0.0, 0.3, 0.5, 1.0, 2.0]  # 度

TRANSLATION_PERTURBATIONS = [0.0, 1.0, 2.0, 5.0, 10.0]  # 厘米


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
        return "/airslam/configs/camera/cerberus.yaml", "/airslam/configs/camera/tbc_sensitivity"
    if os.path.exists("configs/camera/cerberus.yaml"):
        return "configs/camera/cerberus.yaml", "configs/camera/tbc_sensitivity"
    # fallback to user's machine path
    return "/home/zyy/Algs/airslam/configs/camera/cerberus.yaml", "/home/zyy/Algs/airslam/configs/camera/tbc_sensitivity"


def format_value_for_filename(value: float, unit: str) -> str:
    """格式化扰动值用于文件名，负数用neg表示"""
    if value == 0.0:
        return "0.0"
    elif value < 0:
        abs_val = abs(value)
        if unit == "deg":
            return f"neg{abs_val:.1f}"
        else:  # cm
            return f"neg{abs_val:.0f}"
    else:
        if unit == "deg":
            return f"{value:.1f}"
        else:  # cm
            return f"{value:.0f}"


def perturb_tbc_rotation_left_multiply(T_original: np.ndarray, delta_deg: float, axis: str) -> np.ndarray:
    """
    对Tbc的旋转部分施加扰动（左乘扰动旋转）
    
    参数:
        T_original: 原始4x4变换矩阵
        delta_deg: 扰动角度（度）
        axis: 'roll' (绕x轴), 'pitch' (绕y轴), 'yaw' (绕z轴)
    
    返回:
        扰动后的4x4变换矩阵
    """
    T = T_original.copy()
    R_orig = T[:3, :3]
    t_orig = T[:3, 3]
    
    # 根据轴创建扰动旋转矩阵
    delta_rad = np.deg2rad(delta_deg)
    if axis == 'roll':
        # roll绕x轴旋转
        delta_R = R.from_euler('x', delta_deg, degrees=True).as_matrix()
    elif axis == 'pitch':
        # pitch绕y轴旋转
        delta_R = R.from_euler('y', delta_deg, degrees=True).as_matrix()
    elif axis == 'yaw':
        # yaw绕z轴旋转
        delta_R = R.from_euler('z', delta_deg, degrees=True).as_matrix()
    else:
        raise ValueError(f"Unknown axis: {axis}")
    
    # 左乘扰动: R_new = delta_R @ R_orig
    R_new = delta_R @ R_orig
    
    # 确保旋转矩阵正交（数值稳定性）
    U, S, Vt = np.linalg.svd(R_new)
    R_new = U @ Vt
    
    # 构建新的变换矩阵
    T_new = np.eye(4)
    T_new[:3, :3] = R_new
    T_new[:3, 3] = t_orig
    
    return T_new


def perturb_tbc_translation(T_original: np.ndarray, delta_cm: float, axis: str) -> np.ndarray:
    """
    对Tbc的平移部分施加扰动
    
    参数:
        T_original: 原始4x4变换矩阵
        delta_cm: 扰动距离（厘米）
        axis: 'x', 'y', 'z'
    
    返回:
        扰动后的4x4变换矩阵
    """
    T = T_original.copy()
    delta_m = delta_cm / 100.0  # cm转m
    
    if axis == 'x':
        T[0, 3] += delta_m
    elif axis == 'y':
        T[1, 3] += delta_m
    elif axis == 'z':
        T[2, 3] += delta_m
    else:
        raise ValueError(f"Unknown axis: {axis}")
    
    return T


def compute_rotation_angle_diff(R1: np.ndarray, R2: np.ndarray) -> float:
    """计算两个旋转矩阵之间的角度差（度）"""
    # 检查是否相同（考虑数值误差）
    if np.allclose(R1, R2, atol=1e-6):
        return 0.0
    R_diff = R1.T @ R2
    trace = np.trace(R_diff)
    angle_rad = np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))
    return np.rad2deg(angle_rad)


def main() -> None:
    base_config_path, output_dir = resolve_paths()
    print("=" * 60)
    print("CERBERUS Tbc Sensitivity Config Generator")
    print("=" * 60)
    print(f"Base config: {base_config_path}")
    print(f"Output dir:  {output_dir}")

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    base = load_yaml_config(base_config_path)
    T_cam0_orig = np.array(base['cam0']['T'])
    R_orig = T_cam0_orig[:3, :3]
    t_orig = T_cam0_orig[:3, 3]

    print(f"\n原始Tbc外参:")
    print(f"  旋转矩阵 (前3x3):")
    for row in R_orig:
        print(f"    {row}")
    print(f"  平移向量 (m): [{t_orig[0]:.6f}, {t_orig[1]:.6f}, {t_orig[2]:.6f}]")

    # 存储所有实验信息用于生成清单
    experiment_list = []

    # === 组A: roll扰动 ===
    print(f"\n[组A] Generating roll perturbation configs...")
    roll_files = []
    for deg in ROTATION_PERTURBATIONS:
        if deg == 0.0:
            T_new = T_cam0_orig.copy()
            angle_diff = 0.0
        else:
            T_new = perturb_tbc_rotation_left_multiply(T_cam0_orig, deg, 'roll')
            R_new = T_new[:3, :3]
            angle_diff = compute_rotation_angle_diff(R_orig, R_new)
        
        data = dict(base)  # shallow copy
        data['cam0']['T'] = T_new.tolist()
        
        val_str = format_value_for_filename(deg, "deg")
        out_name = f"cerberus_tbc_roll_{val_str}deg.yaml"
        out_path = os.path.join(output_dir, out_name)
        dump_yaml_with_header(data, out_path)
        
        roll_files.append((out_name, deg, angle_diff))
        experiment_list.append({
            "name": f"roll_{val_str}deg",
            "type": "rotation",
            "axis": "roll",
            "value": float(deg),  # 确保是Python原生float
            "unit": "deg",
            "config_path": out_path,
            "angle_diff_deg": float(angle_diff),  # 转换为Python原生float
        })
        print(f"  ✓ {out_name:<35} → δR={deg:.1f}° (实际角度差: {angle_diff:.3f}°)")

    # === 组B: pitch扰动 ===
    print(f"\n[组B] Generating pitch perturbation configs...")
    pitch_files = []
    for deg in ROTATION_PERTURBATIONS:
        if deg == 0.0:
            T_new = T_cam0_orig.copy()
            angle_diff = 0.0
        else:
            T_new = perturb_tbc_rotation_left_multiply(T_cam0_orig, deg, 'pitch')
            R_new = T_new[:3, :3]
            angle_diff = compute_rotation_angle_diff(R_orig, R_new)
        
        data = dict(base)
        data['cam0']['T'] = T_new.tolist()
        
        val_str = format_value_for_filename(deg, "deg")
        out_name = f"cerberus_tbc_pitch_{val_str}deg.yaml"
        out_path = os.path.join(output_dir, out_name)
        dump_yaml_with_header(data, out_path)
        
        pitch_files.append((out_name, deg, angle_diff))
        experiment_list.append({
            "name": f"pitch_{val_str}deg",
            "type": "rotation",
            "axis": "pitch",
            "value": float(deg),
            "unit": "deg",
            "config_path": out_path,
            "angle_diff_deg": float(angle_diff),
        })
        print(f"  ✓ {out_name:<35} → δR={deg:.1f}° (实际角度差: {angle_diff:.3f}°)")

    # === 组C: yaw扰动 ===
    print(f"\n[组C] Generating yaw perturbation configs...")
    yaw_files = []
    for deg in ROTATION_PERTURBATIONS:
        if deg == 0.0:
            T_new = T_cam0_orig.copy()
            angle_diff = 0.0
        else:
            T_new = perturb_tbc_rotation_left_multiply(T_cam0_orig, deg, 'yaw')
            R_new = T_new[:3, :3]
            angle_diff = compute_rotation_angle_diff(R_orig, R_new)
        
        data = dict(base)
        data['cam0']['T'] = T_new.tolist()
        
        val_str = format_value_for_filename(deg, "deg")
        out_name = f"cerberus_tbc_yaw_{val_str}deg.yaml"
        out_path = os.path.join(output_dir, out_name)
        dump_yaml_with_header(data, out_path)
        
        yaw_files.append((out_name, deg, angle_diff))
        experiment_list.append({
            "name": f"yaw_{val_str}deg",
            "type": "rotation",
            "axis": "yaw",
            "value": float(deg),
            "unit": "deg",
            "config_path": out_path,
            "angle_diff_deg": float(angle_diff),
        })
        print(f"  ✓ {out_name:<35} → δR={deg:.1f}° (实际角度差: {angle_diff:.3f}°)")

    # === 组D: tx扰动 ===
    print(f"\n[组D] Generating tx perturbation configs...")
    tx_files = []
    for cm in TRANSLATION_PERTURBATIONS:
        if cm == 0.0:
            T_new = T_cam0_orig.copy()
            t_new = t_orig.copy()
            trans_diff = 0.0
        else:
            T_new = perturb_tbc_translation(T_cam0_orig, cm, 'x')
            t_new = T_new[:3, 3]
            trans_diff = abs(cm)  # 对于单轴扰动，就是扰动值本身
        
        data = dict(base)
        data['cam0']['T'] = T_new.tolist()
        
        val_str = format_value_for_filename(cm, "cm")
        out_name = f"cerberus_tbc_tx_{val_str}cm.yaml"
        out_path = os.path.join(output_dir, out_name)
        dump_yaml_with_header(data, out_path)
        
        tx_files.append((out_name, cm, t_new[0]))
        experiment_list.append({
            "name": f"tx_{val_str}cm",
            "type": "translation",
            "axis": "tx",
            "value": float(cm),
            "unit": "cm",
            "config_path": out_path,
            "translation_diff_cm": float(trans_diff),
        })
        print(f"  ✓ {out_name:<35} → tx={cm:.1f}cm (新值: {t_new[0]:.6f}m)")

    # === 组E: ty扰动 ===
    print(f"\n[组E] Generating ty perturbation configs...")
    ty_files = []
    for cm in TRANSLATION_PERTURBATIONS:
        if cm == 0.0:
            T_new = T_cam0_orig.copy()
            t_new = t_orig.copy()
            trans_diff = 0.0
        else:
            T_new = perturb_tbc_translation(T_cam0_orig, cm, 'y')
            t_new = T_new[:3, 3]
            trans_diff = abs(cm)  # 对于单轴扰动，就是扰动值本身
        
        data = dict(base)
        data['cam0']['T'] = T_new.tolist()
        
        val_str = format_value_for_filename(cm, "cm")
        out_name = f"cerberus_tbc_ty_{val_str}cm.yaml"
        out_path = os.path.join(output_dir, out_name)
        dump_yaml_with_header(data, out_path)
        
        ty_files.append((out_name, cm, t_new[1]))
        experiment_list.append({
            "name": f"ty_{val_str}cm",
            "type": "translation",
            "axis": "ty",
            "value": float(cm),
            "unit": "cm",
            "config_path": out_path,
            "translation_diff_cm": float(trans_diff),
        })
        print(f"  ✓ {out_name:<35} → ty={cm:.1f}cm (新值: {t_new[1]:.6f}m)")

    # === 组F: tz扰动 ===
    print(f"\n[组F] Generating tz perturbation configs...")
    tz_files = []
    for cm in TRANSLATION_PERTURBATIONS:
        if cm == 0.0:
            T_new = T_cam0_orig.copy()
            t_new = t_orig.copy()
            trans_diff = 0.0
        else:
            T_new = perturb_tbc_translation(T_cam0_orig, cm, 'z')
            t_new = T_new[:3, 3]
            trans_diff = abs(cm)  # 对于单轴扰动，就是扰动值本身
        
        data = dict(base)
        data['cam0']['T'] = T_new.tolist()
        
        val_str = format_value_for_filename(cm, "cm")
        out_name = f"cerberus_tbc_tz_{val_str}cm.yaml"
        out_path = os.path.join(output_dir, out_name)
        dump_yaml_with_header(data, out_path)
        
        tz_files.append((out_name, cm, t_new[2]))
        experiment_list.append({
            "name": f"tz_{val_str}cm",
            "type": "translation",
            "axis": "tz",
            "value": float(cm),
            "unit": "cm",
            "config_path": out_path,
            "translation_diff_cm": float(trans_diff),
        })
        print(f"  ✓ {out_name:<35} → tz={cm:.1f}cm (新值: {t_new[2]:.6f}m)")

    # === 生成实验清单文件 ===
    manifest_path = os.path.join(output_dir, "experiment_manifest.yaml")
    manifest_data = {
        "experiments": experiment_list
    }
    # 使用自定义representer避免numpy对象序列化问题
    def numpy_representer(dumper, data):
        return dumper.represent_float(float(data))
    
    yaml.add_representer(np.floating, numpy_representer)
    yaml.add_representer(np.integer, numpy_representer)
    
    with open(manifest_path, "w") as f:
        yaml.dump(manifest_data, f, default_flow_style=False, sort_keys=False, allow_unicode=True)
    print(f"\n✓ 实验清单已保存: {manifest_path}")

    # === 打印汇总 ===
    print(f"\n{'='*60}")
    print("生成完成！")
    print(f"{'='*60}")
    
    total_files = len(roll_files) + len(pitch_files) + len(yaw_files) + len(tx_files) + len(ty_files) + len(tz_files)
    print(f"\n总计: {total_files}个配置文件")
    print(f"  - Roll扰动:   {len(roll_files)}个")
    print(f"  - Pitch扰动:  {len(pitch_files)}个")
    print(f"  - Yaw扰动:    {len(yaw_files)}个")
    print(f"  - Tx扰动:     {len(tx_files)}个")
    print(f"  - Ty扰动:     {len(ty_files)}个")
    print(f"  - Tz扰动:     {len(tz_files)}个")
    print(f"\n输出目录: {output_dir}")
    print(f"实验清单: {manifest_path}")


if __name__ == "__main__":
    main()
