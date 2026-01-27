#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
Run CERBERUS Tbc (Camera-IMU外参) sensitivity experiments.

参考: /airslam/scripts/run_imu_sensitivity_experiments.py

Usage:
  python3 run_tbc_sensitivity_experiments.py --type roll
  python3 run_tbc_sensitivity_experiments.py --type pitch
  python3 run_tbc_sensitivity_experiments.py --type yaw
  python3 run_tbc_sensitivity_experiments.py --type tx
  python3 run_tbc_sensitivity_experiments.py --type ty
  python3 run_tbc_sensitivity_experiments.py --type tz
  python3 run_tbc_sensitivity_experiments.py --type rotation  # roll+pitch+yaw
  python3 run_tbc_sensitivity_experiments.py --type translation  # tx+ty+tz
  python3 run_tbc_sensitivity_experiments.py --type all

Notes:
  - 0.0扰动作为基准（等同于原始配置）
  - 如果基准结果存在，可复用
  - 所有运行使用标准VO配置: vo_cerberus.yaml
  - 跳过已有结果（trajectory_v0.txt存在且>100字节）
  - 使用与IMU脚本完全一致的覆盖率计算和SE3对齐逻辑
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, List
import numpy as np
import yaml


EXPERIMENTS = {
    "roll": {
        "prefix": "cerberus_tbc_roll_",
        "suffix": "deg",
        "result_subdir": "tbc_roll",
    },
    "pitch": {
        "prefix": "cerberus_tbc_pitch_",
        "suffix": "deg",
        "result_subdir": "tbc_pitch",
    },
    "yaw": {
        "prefix": "cerberus_tbc_yaw_",
        "suffix": "deg",
        "result_subdir": "tbc_yaw",
    },
    "tx": {
        "prefix": "cerberus_tbc_tx_",
        "suffix": "cm",
        "result_subdir": "tbc_tx",
    },
    "ty": {
        "prefix": "cerberus_tbc_ty_",
        "suffix": "cm",
        "result_subdir": "tbc_ty",
    },
    "tz": {
        "prefix": "cerberus_tbc_tz_",
        "suffix": "cm",
        "result_subdir": "tbc_tz",
    },
}


def cleanup_ros_processes() -> None:
    """清理ROS相关进程（从IMU脚本完整复制）"""
    subprocess.run("pkill -9 -f rosmaster 2>/dev/null || true", shell=True)
    subprocess.run("pkill -9 -f roslaunch 2>/dev/null || true", shell=True)
    subprocess.run("pkill -9 -f visual_odometry 2>/dev/null || true", shell=True)
    subprocess.run("pkill -9 -f ros 2>/dev/null || true", shell=True)
    time.sleep(3)


def resolve_runtime_paths() -> Tuple[str, str, str, str]:
    """
    返回: config_dir, result_base, workspace, vo_config_path
    """
    # config dir
    if os.path.exists("/airslam/configs/camera/tbc_sensitivity"):
        config_dir = "/airslam/configs/camera/tbc_sensitivity"
    elif os.path.exists("configs/camera/tbc_sensitivity"):
        config_dir = "configs/camera/tbc_sensitivity"
    else:
        config_dir = "/home/zyy/Algs/airslam/configs/camera/tbc_sensitivity"

    # results base
    if os.path.exists("/ws/results/CERBERUS"):
        result_base = "/ws/results/CERBERUS"
        workspace = "/ws"
    else:
        result_base = "/home/zyy/Algs/airslam/Results_airslam/CERBERUS"
        workspace = "/ws"

    # standard VO config
    if os.path.exists("/airslam/configs/visual_odometry/vo_cerberus.yaml"):
        vo_config_path = "/airslam/configs/visual_odometry/vo_cerberus.yaml"
    elif os.path.exists("configs/visual_odometry/vo_cerberus.yaml"):
        vo_config_path = "configs/visual_odometry/vo_cerberus.yaml"
    else:
        vo_config_path = "/home/zyy/Algs/airslam/configs/visual_odometry/vo_cerberus.yaml"

    return config_dir, result_base, workspace, vo_config_path


def find_original_baseline_result(sequence: str) -> Optional[str]:
    """查找原始baseline结果（从IMU脚本完整复制）"""
    candidates = [
        f"/ws/results/CERBERUS/Original/{sequence}/trajectory_v0.txt",
        f"/ws/results/CERBERUS/original/{sequence}/trajectory_v0.txt",
        f"/ws/results/CERBERUS/baseline/{sequence}/trajectory_v0.txt",
        f"/ws/results/CERBERUS/Baseline/{sequence}/trajectory_v0.txt",
        f"/home/zyy/Algs/airslam/Results_airslam/CERBERUS/Original/{sequence}/trajectory_v0.txt",
    ]
    for p in candidates:
        if os.path.exists(p) and os.path.getsize(p) > 100:
            return p
    return None


def ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def try_symlink_or_copy(src: str, dst: str) -> None:
    """符号链接或复制文件（从IMU脚本完整复制）"""
    ensure_dir(os.path.dirname(dst))
    if os.path.exists(dst):
        return
    try:
        os.symlink(src, dst)
    except Exception:
        shutil.copy2(src, dst)


def build_roslaunch_cmd(workspace: str, vo_config: str, camera_config: str, dataroot: str, saving_dir: str) -> str:
    """构建roslaunch命令（从IMU脚本完整复制）"""
    return (
        f"cd {workspace} && "
        f"source devel/setup.bash && "
        f"roslaunch air_slam vo_cerberus.launch "
        f"config_path:={vo_config} "
        f"dataroot:={dataroot} "
        f"saving_dir:={saving_dir} "
        f"camera_config_path:={camera_config} "
        f"visualization:=false 2>&1; exit 0"
    )


def run_one(cmd: str, timeout_sec: int = 600) -> bool:
    """运行单个实验（从IMU脚本完整复制）"""
    cleanup_ros_processes()
    try:
        proc = subprocess.run(
            cmd,
            shell=True,
            executable="/bin/bash",
            stdin=subprocess.DEVNULL,
            timeout=timeout_sec,
        )
        return proc.returncode == 0
    except subprocess.TimeoutExpired:
        print("  ⚠ Timeout (10min). Cleaning up...")
        cleanup_ros_processes()
        return False
    finally:
        cleanup_ros_processes()


def load_tum_trajectory(file_path: str) -> np.ndarray:
    """
    加载TUM格式轨迹: timestamp x y z qx qy qz qw
    返回numpy数组，形状 (N, 8)
    （从IMU脚本完整复制）
    """
    traj = []
    if not os.path.exists(file_path):
        return np.array([])
    with open(file_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 8:
                traj.append([float(x) for x in parts[:8]])
    return np.array(traj) if traj else np.array([])


def read_tum(file_path: str) -> List[List[float]]:
    """Legacy function for backward compatibility（从IMU脚本完整复制）"""
    arr = load_tum_trajectory(file_path)
    return arr.tolist() if arr.size > 0 else []


def umeyama_alignment(src_points: np.ndarray, dst_points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Umeyama算法：计算两个点集之间的最优SE3变换（旋转R + 平移t）
    与evo的Sim(3)对齐类似，但这里只做SE3对齐
    
    参数:
        src_points: 源点集（估计轨迹）(N, 3)
        dst_points: 目标点集（GT轨迹）(N, 3)
    
    返回:
        R: 旋转矩阵 (3, 3)
        t: 平移向量 (3,)
    
    （从IMU脚本完整复制）
    """
    assert src_points.shape == dst_points.shape and src_points.shape[1] == 3
    assert src_points.shape[0] > 0
    
    n = src_points.shape[0]
    
    # 计算质心
    src_centroid = np.mean(src_points, axis=0)
    dst_centroid = np.mean(dst_points, axis=0)
    
    # 去中心化
    src_centered = src_points - src_centroid
    dst_centered = dst_points - dst_centroid
    
    # 计算协方差矩阵 H = X^T Y
    H = src_centered.T @ dst_centered
    
    # SVD分解: H = U S V^T
    U, S, Vt = np.linalg.svd(H)
    
    # 计算旋转矩阵 R = V U^T
    R = Vt.T @ U.T
    
    # 确保是右手坐标系（det(R) = 1）
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    
    # 计算平移向量 t = dst_centroid - R @ src_centroid
    t = dst_centroid - R @ src_centroid
    
    return R, t


def apply_se3_transform(points: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """
    对点集应用SE3变换: p' = R @ p + t
    
    参数:
        points: 点集 (N, 3)
        R: 旋转矩阵 (3, 3)
        t: 平移向量 (3,)
    
    返回:
        变换后的点集 (N, 3)
    
    （从IMU脚本完整复制）
    """
    return (R @ points.T).T + t


def compute_coverage_metrics(gt_path: str, est_path: str, time_tolerance: float = 0.05) -> dict:
    """
    计算覆盖率指标
    
    参数:
        gt_path: groundtruth轨迹文件路径 (TUM格式)
        est_path: 估计轨迹文件路径 (TUM格式)
        time_tolerance: 时间戳匹配容差(秒)
    
    返回:
        dict: {
            "coverage_pct": float,   # Coverage: 配对成功的时间跨度 / GT总时间跨度 × 100%
            "rmse": float,            # RMSE
            "ate": float,             # ATE (绝对轨迹误差)
            "status": str,            # COMPLETED/CRASHED
        }
    
    （从IMU脚本完整复制）
    """
    # 加载TUM格式轨迹: timestamp x y z qx qy qz qw
    gt = load_tum_trajectory(gt_path)   # shape: (N, 8)
    est = load_tum_trajectory(est_path)  # shape: (M, 8)
    
    if gt.size == 0 or est.size == 0:
        return {
            "coverage_pct": 0.0,
            "rmse": None,
            "ate": None,
            "status": "CRASHED",
        }
    
    # === 1. 时间戳匹配，找出所有匹配成功的点 ===
    matched_pairs = []  # [(gt_idx, est_idx), ...]
    for i, est_t in enumerate(est[:, 0]):
        gt_idx = np.argmin(np.abs(gt[:, 0] - est_t))
        if np.abs(gt[gt_idx, 0] - est_t) < time_tolerance:
            matched_pairs.append((gt_idx, i))
    
    if len(matched_pairs) == 0:
        return {
            "coverage_pct": 0.0,
            "rmse": None,
            "ate": None,
            "status": "CRASHED",
        }
    
    # === 2. Coverage计算：配对成功的时间跨度 / GT总时间跨度 ===
    # 配对成功的时间跨度 = 匹配成功的点中，最大时间戳 - 最小时间戳
    matched_times = [gt[gt_idx, 0] for gt_idx, _ in matched_pairs]
    matched_duration = max(matched_times) - min(matched_times)
    
    # GT序列总时间跨度
    gt_duration = gt[-1, 0] - gt[0, 0]
    
    # Coverage = 配对成功的时间跨度 / GT序列总时间跨度 × 100%
    coverage_pct = (matched_duration / gt_duration) * 100.0 if gt_duration > 0 else 0.0
    
    # === 3. Status ===
    # 如果 Coverage < 80%，标记为失败/崩溃
    time_diff = abs(est[-1, 0] - gt[-1, 0])
    if coverage_pct < 80.0 or time_diff > 10.0:
        status = "CRASHED"
    else:
        status = "COMPLETED"
    
    # === 4. SE3对齐（Umeyama算法）===
    # 提取匹配点的位置用于对齐
    matched_gt_positions = np.array([gt[gt_idx, 1:4] for gt_idx, _ in matched_pairs])  # (N, 3)
    matched_est_positions = np.array([est[est_idx, 1:4] for _, est_idx in matched_pairs])  # (N, 3)
    
    # 使用Umeyama算法计算最优SE3变换
    R, t = umeyama_alignment(matched_est_positions, matched_gt_positions)
    
    # 对估计轨迹的所有匹配点应用变换
    matched_est_positions_aligned = apply_se3_transform(matched_est_positions, R, t)
    
    # === 5. RMSE & ATE ===
    # 在匹配的位姿上计算对齐后的误差
    errors = []
    for i, (gt_idx, est_idx) in enumerate(matched_pairs):
        gt_pos = gt[gt_idx, 1:4]   # x, y, z
        est_pos_aligned = matched_est_positions_aligned[i]  # 使用对齐后的位置
        error = np.linalg.norm(gt_pos - est_pos_aligned)
        errors.append(error)
    
    errors = np.array(errors)
    rmse = np.sqrt(np.mean(errors ** 2))
    ate = np.mean(errors)
    
    return {
        "coverage_pct": round(coverage_pct, 2),
        "rmse": round(rmse, 4) if rmse is not None else None,
        "ate": round(ate, 4) if ate is not None else None,
        "status": status,
    }


def calculate_coverage(gt_traj: list, est_traj: list) -> Tuple[float, str, float]:
    """Legacy function for backward compatibility（从IMU脚本完整复制）"""
    if not gt_traj or not est_traj:
        return 0.0, "CRASHED", 0.0
    gt_duration = gt_traj[-1][0] - gt_traj[0][0]
    est_duration = est_traj[-1][0] - est_traj[0][0]
    time_diff = abs(est_traj[-1][0] - gt_traj[-1][0])
    status = "CRASHED" if time_diff > 10.0 else "COMPLETED"
    coverage = min(100.0, (est_duration / gt_duration) * 100.0) if gt_duration > 0 else 0.0
    return coverage, status, est_duration


def evo_ape_rmse(gt_path: str, est_path: str) -> Optional[float]:
    """
    运行evo_ape并解析RMSE（从IMU脚本完整复制）
    """
    cmd = f"evo_ape tum {gt_path} {est_path} -as --no_warnings"
    r = subprocess.run(cmd, shell=True, executable="/bin/bash", capture_output=True, text=True)
    if r.returncode != 0:
        return None
    # evo_ape prints a table; rmse usually appears as: "rmse 0.1234"
    m = re.search(r"\brmse\s+([0-9]*\.?[0-9]+)", r.stdout, flags=re.IGNORECASE)
    if not m:
        return None
    try:
        return float(m.group(1))
    except Exception:
        return None


def parse_perturbation_from_dirname(name: str, suffix: str) -> Optional[float]:
    """从目录名解析扰动值"""
    # expects like seq1_0.5deg or seq1_neg0.5deg or seq1_1cm or seq1_neg1cm
    if suffix == "deg":
        pattern = r"_([-]?[0-9]*\.?[0-9]+)deg$"
    else:  # cm
        pattern = r"_([-]?[0-9]*\.?[0-9]+)cm$"
    
    m = re.search(pattern, name)
    if not m:
        return None
    try:
        val_str = m.group(1)
        # 处理neg前缀
        if val_str.startswith("neg"):
            return -float(val_str[3:])
        return float(val_str)
    except Exception:
        return None


def load_yaml_config(file_path: str) -> dict:
    """加载YAML配置，处理可选的'%YAML:1.0'头部（从IMU脚本完整复制）"""
    if not os.path.exists(file_path):
        return {}
    with open(file_path, "r") as f:
        content = f.read()
    if content.startswith("%YAML"):
        lines = content.splitlines()
        content = "\n".join([ln for ln in lines if not ln.startswith("%YAML")])
    try:
        data = yaml.safe_load(content)
        return data if data is not None else {}
    except Exception:
        return {}


def get_tbc_matrix_from_config(config_path: str) -> Optional[np.ndarray]:
    """从配置文件中读取Tbc矩阵"""
    data = load_yaml_config(config_path)
    if 'cam0' not in data or 'T' not in data['cam0']:
        return None
    return np.array(data['cam0']['T'])


def compute_tbc_change(orig_T: np.ndarray, new_T: np.ndarray, exp_type: str) -> str:
    """计算并格式化Tbc的变化描述"""
    R_orig = orig_T[:3, :3]
    t_orig = orig_T[:3, 3]
    R_new = new_T[:3, :3]
    t_new = new_T[:3, 3]
    
    if exp_type in ['roll', 'pitch', 'yaw']:
        # 检查是否相同（考虑数值误差）
        if np.allclose(R_orig, R_new, atol=1e-6):
            return "R unchanged"
        # 计算旋转角度差
        R_diff = R_orig.T @ R_new
        trace = np.trace(R_diff)
        angle_rad = np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))
        angle_deg = np.rad2deg(angle_rad)
        if angle_deg < 0.01:
            return "R unchanged"
        return f"δR={angle_deg:.2f}°"
    else:  # translation
        # 检查是否相同（考虑数值误差）
        if np.allclose(t_orig, t_new, atol=1e-6):
            return "t unchanged"
        # 计算平移差
        trans_diff = np.linalg.norm(t_new - t_orig) * 100.0  # 转换为cm
        if trans_diff < 0.01:
            return "t unchanged"
        return f"δt={trans_diff:.2f}cm"


@dataclass
class EvalRow:
    perturbation: str  # 如 "roll_0.0deg", "tx_1cm"
    value: float
    unit: str
    coverage_pct: float
    status: str
    rmse: Optional[float]
    ate: Optional[float]
    duration: float
    tbc_change: str  # Tbc变化描述


def load_experiment_manifest(config_dir: str) -> List[dict]:
    """加载实验清单文件"""
    manifest_path = os.path.join(config_dir, "experiment_manifest.yaml")
    if not os.path.exists(manifest_path):
        return []
    
    data = load_yaml_config(manifest_path)
    return data.get("experiments", [])


def evaluate_result_set(result_root: str, sequence: str, gt_root: str, config_dir: str, exp_type: str, orig_T: np.ndarray) -> List[EvalRow]:
    """评估结果集"""
    gt_path = os.path.join(gt_root, sequence, "gt_tum.txt")
    if not os.path.exists(gt_path):
        raise FileNotFoundError(f"GT not found: {gt_path}")

    rows: List[EvalRow] = []
    
    # 加载实验清单
    manifest = load_experiment_manifest(config_dir)
    manifest_dict = {exp["name"]: exp for exp in manifest}
    
    for entry in sorted(os.listdir(result_root)):
        d = os.path.join(result_root, entry)
        if not os.path.isdir(d):
            continue
        if not entry.startswith(f"{sequence}_"):
            continue
        
        # 解析扰动值
        cfg = EXPERIMENTS[exp_type]
        pert_val = parse_perturbation_from_dirname(entry, cfg["suffix"])
        if pert_val is None:
            continue
        
        traj_path = os.path.join(d, "trajectory_v0.txt")
        if not os.path.exists(traj_path):
            continue
        
        # 使用新的覆盖率指标计算函数
        metrics = compute_coverage_metrics(gt_path, traj_path)
        
        # 计算轨迹时长
        est_traj = read_tum(traj_path)
        duration = est_traj[-1][0] - est_traj[0][0] if est_traj else 0.0
        
        # 如果RMSE为None，尝试用evo_ape获取（作为备用）
        rmse = metrics["rmse"]
        if rmse is None:
            rmse = evo_ape_rmse(gt_path, traj_path)
        
        # 读取Tbc矩阵变化
        config_name = f"{cfg['prefix']}{format_value_for_filename(pert_val, cfg['suffix'])}{cfg['suffix']}.yaml"
        config_path = os.path.join(config_dir, config_name)
        tbc_change = "N/A"
        if os.path.exists(config_path):
            new_T = get_tbc_matrix_from_config(config_path)
            if new_T is not None:
                tbc_change = compute_tbc_change(orig_T, new_T, exp_type)
        
        # 构建扰动名称
        pert_name = f"{exp_type}_{format_value_for_filename(pert_val, cfg['suffix'])}{cfg['suffix']}"
        
        rows.append(EvalRow(
            perturbation=pert_name,
            value=pert_val,
            unit=cfg['suffix'],
            coverage_pct=metrics["coverage_pct"],
            status=metrics["status"],
            rmse=rmse,
            ate=metrics["ate"],
            duration=duration,
            tbc_change=tbc_change,
        ))

    rows.sort(key=lambda r: r.value)
    return rows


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


def print_table(rows: List[EvalRow], exp_type: str = "") -> None:
    """打印表格"""
    print(f"{'扰动值':<20} {'Tbc变化':<15} {'Coverage (%)':<15} {'RMSE (m)':<12} {'ATE (m)':<12}")
    print("-" * 80)
    for r in rows:
        rmse_str = f"{r.rmse:.4f}" if r.rmse is not None else "N/A"
        ate_str = f"{r.ate:.4f}" if r.ate is not None else "N/A"
        print(f"{r.perturbation:<20} {r.tbc_change:<15} {r.coverage_pct:>13.2f}%  {rmse_str:<12} {ate_str:<12}")


def get_all_config_files(config_dir: str, exp_type: str) -> List[Tuple[str, float]]:
    """获取指定类型的所有配置文件及其扰动值"""
    cfg = EXPERIMENTS[exp_type]
    prefix = cfg["prefix"]
    suffix = cfg["suffix"]
    
    configs = []
    if not os.path.exists(config_dir):
        return configs
    
    for fname in os.listdir(config_dir):
        if not fname.startswith(prefix) or not fname.endswith(f".yaml"):
            continue
        
        # 提取扰动值
        # 格式: cerberus_tbc_roll_0.0deg.yaml 或 cerberus_tbc_roll_neg0.5deg.yaml
        pattern = f"{prefix}(.+){suffix}\\.yaml"
        m = re.match(pattern, fname)
        if not m:
            continue
        
        val_str = m.group(1)
        try:
            if val_str.startswith("neg"):
                val = -float(val_str[3:])
            else:
                val = float(val_str)
            configs.append((fname, val))
        except ValueError:
            continue
    
    # 按扰动值排序
    configs.sort(key=lambda x: x[1])
    return configs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--type", choices=["roll", "pitch", "yaw", "tx", "ty", "tz", "rotation", "translation", "all"], 
                    default="all", help="实验类型")
    ap.add_argument("--seq", type=str, default="seq1", help="序列名称，如 seq1, seq2 等")
    ap.add_argument("--run-only", action="store_true", help="只运行实验，不评估")
    ap.add_argument("--eval-only", action="store_true", help="只评估，不运行")
    args = ap.parse_args()
    
    sequence = args.seq

    config_dir, result_base, workspace, vo_config = resolve_runtime_paths()
    gt_root = "/home/zyy/Algs/svo2/Results_svo2/CERBERUS/stereo+imu"
    
    # 加载原始Tbc矩阵
    base_config_path = "/airslam/configs/camera/cerberus.yaml"
    if not os.path.exists(base_config_path):
        if os.path.exists("configs/camera/cerberus.yaml"):
            base_config_path = "configs/camera/cerberus.yaml"
        else:
            base_config_path = "/home/zyy/Algs/airslam/configs/camera/cerberus.yaml"
    
    orig_T = get_tbc_matrix_from_config(base_config_path)
    if orig_T is None:
        print("ERROR: Cannot load original Tbc matrix")
        return

    print("=" * 60)
    print(f"CERBERUS Tbc Sensitivity - {sequence}")
    print("=" * 60)
    print(f"Config dir:   {config_dir}")
    print(f"Result base:  {result_base}")
    print(f"Sequence:     {sequence}")
    print(f"VO config:    {vo_config}")
    print("=" * 60)

    if not os.path.exists(config_dir):
        print(f"ERROR: config dir not found: {config_dir}")
        print("Please run: python3 /airslam/scripts/generate_tbc_sensitivity_configs.py")
        return

    if not os.path.exists(vo_config):
        print(f"ERROR: vo config not found: {vo_config}")
        return

    baseline_src = find_original_baseline_result(sequence)
    if baseline_src:
        print(f"Baseline found: {baseline_src}")
    else:
        print("⚠ Baseline NOT found. 0.0扰动将正常运行。")

    # 确定要运行的实验类型
    if args.type == "all":
        to_run = list(EXPERIMENTS.keys())
    elif args.type == "rotation":
        to_run = ["roll", "pitch", "yaw"]
    elif args.type == "translation":
        to_run = ["tx", "ty", "tz"]
    else:
        to_run = [args.type]
    
    # 汇总所有实验的结果
    all_rows: List[Tuple[str, EvalRow]] = []  # (exp_type, row)

    for exp_type in to_run:
        cfg = EXPERIMENTS[exp_type]
        result_root = os.path.join(result_base, cfg["result_subdir"])
        ensure_dir(result_root)

        print("\n" + "=" * 60)
        print(f"Running experiment type: {exp_type}")
        print(f"Result dir: {result_root}")
        print("=" * 60)

        # 获取所有配置文件
        config_files = get_all_config_files(config_dir, exp_type)
        if not config_files:
            print(f"  ⚠ No config files found for {exp_type}")
            continue

        # 运行实验
        if not args.eval_only:
            for config_name, pert_val in config_files:
                name = f"{sequence}_{format_value_for_filename(pert_val, cfg['suffix'])}{cfg['suffix']}"
                out_dir = os.path.join(result_root, name)
                ensure_dir(out_dir)
                traj_path = os.path.join(out_dir, "trajectory_v0.txt")

                # baseline shortcut for 0.0
                if pert_val == 0.0 and baseline_src:
                    if not (os.path.exists(traj_path) and os.path.getsize(traj_path) > 100):
                        try_symlink_or_copy(baseline_src, traj_path)
                        print(f"  ⊙ Baseline 0.0: linked/copied to {traj_path}")
                    else:
                        print(f"  ⊙ Skip (already exists): {name}")
                    continue

                if os.path.exists(traj_path) and os.path.getsize(traj_path) > 100:
                    print(f"  ⊙ Skip (already exists): {name}")
                    continue

                cam_cfg_path = os.path.join(config_dir, config_name)
                if not os.path.exists(cam_cfg_path):
                    print(f"  ⚠ Missing camera config: {cam_cfg_path}")
                    continue

                dataroot = f"/datasets/CERBERUS/anymal_3/{sequence}"
                cmd = build_roslaunch_cmd(workspace, vo_config, cam_cfg_path, dataroot, out_dir)
                print(f"  ▶ Run {name} using {config_name} (timeout=600s)")
                ok = run_one(cmd, timeout_sec=600)
                if not ok:
                    print(f"  ✗ Failed: {name}")

        # 评估实验结果
        if not args.run_only:
            print("\n" + "=" * 60)
            print(f"Evaluation: {exp_type} ({sequence})")
            print("=" * 60)
            try:
                rows = evaluate_result_set(result_root, sequence, gt_root, config_dir, exp_type, orig_T)
                if not rows:
                    print("No result folders found to evaluate.")
                else:
                    print_table(rows, exp_type=exp_type)
                    
                    # write CSV summary
                    csv_path = os.path.join(result_root, f"{sequence}_summary.csv")
                    with open(csv_path, "w", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow([
                            "perturbation", "value", "unit", "coverage_pct",
                            "status", "rmse_m", "ate_m", "duration_s", "tbc_change"
                        ])
                        for r in rows:
                            writer.writerow([
                                r.perturbation,
                                r.value,
                                r.unit,
                                r.coverage_pct,
                                r.status,
                                r.rmse if r.rmse is not None else "",
                                r.ate if r.ate is not None else "",
                                r.duration,
                                r.tbc_change,
                            ])
                    print(f"\n✓ Saved CSV summary: {csv_path}")
                    
                    # 检查失败实验
                    failed = [r for r in rows if r.status == "CRASHED"]
                    if failed:
                        print(f"\n⚠ 警告: {len(failed)} 个实验标记为失败/崩溃 (Coverage < 80%):")
                        for r in failed:
                            print(f"  - {r.perturbation}: Coverage = {r.coverage_pct:.2f}%")
                    
                    # 保存到汇总列表
                    for r in rows:
                        all_rows.append((exp_type, r))
            except Exception as e:
                print(f"⚠ Evaluation failed: {e}")
                import traceback
                traceback.print_exc()
    
    # 生成汇总CSV文件
    if all_rows and not args.run_only:
        summary_dir = os.path.join(result_base, "tbc_sensitivity")
        ensure_dir(summary_dir)
        
        csv_path = os.path.join(summary_dir, f"{sequence}_summary.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "experiment_type", "perturbation", "value", "unit", "coverage_pct",
                "status", "rmse_m", "ate_m", "duration_s", "tbc_change"
            ])
            for exp_type_val, r in all_rows:
                writer.writerow([
                    exp_type_val,
                    r.perturbation,
                    r.value,
                    r.unit,
                    r.coverage_pct,
                    r.status,
                    r.rmse if r.rmse is not None else "",
                    r.ate if r.ate is not None else "",
                    r.duration,
                    r.tbc_change,
                ])
        print(f"\n{'='*60}")
        print(f"✓ 汇总CSV已保存: {csv_path}")
        print(f"{'='*60}")

    print("\n完成！")


if __name__ == "__main__":
    main()
