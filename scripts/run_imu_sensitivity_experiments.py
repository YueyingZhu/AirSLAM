#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
Run CERBERUS IMU noise-density sensitivity experiments on seq1 (default).

Usage:
  python3 run_imu_sensitivity_experiments.py --type gyro
  python3 run_imu_sensitivity_experiments.py --type acc
  python3 run_imu_sensitivity_experiments.py --type imu
  python3 run_imu_sensitivity_experiments.py --type all

Notes:
  - 1x is the baseline (original parameters). No separate "Original".
  - If original baseline result exists, we copy/symlink it into each 1x result dir.
  - All runs use STANDARD VO config: vo_cerberus.yaml (no relaxed config).
  - Skips runs if trajectory_v0.txt exists and >100 bytes.
  - Aggressive ROS process cleanup to avoid hangs.
  - Evaluates coverage + ATE RMSE (evo_ape) into a summary table.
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
    "gyro": {
        "prefix": "cerberus_gyro_",
        "multipliers": [1, 2, 5, 10, 20, 50, 100],
        "result_subdir": "imu_gyro",
    },
    "acc": {
        "prefix": "cerberus_acc_",
        "multipliers": [1, 2, 5, 10, 20, 50, 100],
        "result_subdir": "imu_acc",
    },
    "imu": {
        "prefix": "cerberus_imu_",
        "multipliers": [1, 2, 5, 10, 20, 50, 100],
        "result_subdir": "imu_both",
    },
}


def cleanup_ros_processes() -> None:
    subprocess.run("pkill -9 -f rosmaster 2>/dev/null || true", shell=True)
    subprocess.run("pkill -9 -f roslaunch 2>/dev/null || true", shell=True)
    subprocess.run("pkill -9 -f visual_odometry 2>/dev/null || true", shell=True)
    subprocess.run("pkill -9 -f ros 2>/dev/null || true", shell=True)
    time.sleep(3)


def resolve_runtime_paths() -> Tuple[str, str, str, str]:
    """
    Returns:
      config_dir, result_base, workspace, vo_config_path
    """
    # config dir
    if os.path.exists("/airslam/configs/camera/imu_sensitivity"):
        config_dir = "/airslam/configs/camera/imu_sensitivity"
    elif os.path.exists("configs/camera/imu_sensitivity"):
        config_dir = "configs/camera/imu_sensitivity"
    else:
        config_dir = "/home/zyy/Algs/airslam/configs/camera/imu_sensitivity"

    # results base
    if os.path.exists("/ws/results/CERBERUS"):
        result_base = "/ws/results/CERBERUS"
        workspace = "/ws"
    else:
        # local fallback (host-side path from earlier scripts)
        result_base = "/home/zyy/Algs/airslam/Results_airslam/CERBERUS"
        workspace = "/ws"  # still inside docker when running there

    # standard VO config
    if os.path.exists("/airslam/configs/visual_odometry/vo_cerberus.yaml"):
        vo_config_path = "/airslam/configs/visual_odometry/vo_cerberus.yaml"
    elif os.path.exists("configs/visual_odometry/vo_cerberus.yaml"):
        vo_config_path = "configs/visual_odometry/vo_cerberus.yaml"
    else:
        vo_config_path = "/home/zyy/Algs/airslam/configs/visual_odometry/vo_cerberus.yaml"

    return config_dir, result_base, workspace, vo_config_path


def find_original_baseline_result(sequence: str) -> Optional[str]:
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
    ensure_dir(os.path.dirname(dst))
    if os.path.exists(dst):
        return
    try:
        os.symlink(src, dst)
    except Exception:
        shutil.copy2(src, dst)


def build_roslaunch_cmd(workspace: str, vo_config: str, camera_config: str, dataroot: str, saving_dir: str) -> str:
    # no relaxed config; always pass standard vo config_path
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
    Load TUM format trajectory: timestamp x y z qx qy qz qw
    Returns numpy array of shape (N, 8)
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
    """Legacy function for backward compatibility."""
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
    """Legacy function for backward compatibility."""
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
    Run evo_ape and parse RMSE from stdout.
    We avoid evo_res (Qt) here.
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


def parse_multiplier_from_dirname(name: str) -> Optional[int]:
    # expects like seq1_10x
    m = re.search(r"_([0-9]+)x$", name)
    if not m:
        return None
    return int(m.group(1))


def load_yaml_config(file_path: str) -> dict:
    """Load YAML config, handling optional '%YAML:1.0' header."""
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


def get_imu_noise_params(config_dir: str, exp_type: str, multiplier: int) -> Tuple[Optional[float], Optional[float]]:
    """
    从配置文件中读取IMU噪声参数
    
    返回:
        (gyro_noise, acc_noise) 或 (None, None) 如果文件不存在
    """
    prefix_map = {
        "gyro": "cerberus_gyro_",
        "acc": "cerberus_acc_",
        "imu": "cerberus_imu_",
    }
    prefix = prefix_map.get(exp_type, "")
    if not prefix:
        return None, None
    
    config_name = f"{prefix}{multiplier}x.yaml"
    config_path = os.path.join(config_dir, config_name)
    
    data = load_yaml_config(config_path)
    gyro_noise = data.get("gyroscope_noise_density")
    acc_noise = data.get("accelerometer_noise_density")
    
    return (
        float(gyro_noise) if gyro_noise is not None else None,
        float(acc_noise) if acc_noise is not None else None,
    )


@dataclass
class EvalRow:
    multiplier: int
    coverage_pct: float
    status: str
    rmse: Optional[float]
    ate: Optional[float]
    duration: float
    gyro_noise: Optional[float] = None  # gyroscope_noise_density
    acc_noise: Optional[float] = None   # accelerometer_noise_density


def evaluate_result_set(result_root: str, sequence: str, gt_root: str, config_dir: str, exp_type: str) -> List[EvalRow]:
    gt_path = os.path.join(gt_root, sequence, "gt_tum.txt")
    if not os.path.exists(gt_path):
        raise FileNotFoundError(f"GT not found: {gt_path}")

    rows: List[EvalRow] = []
    for entry in sorted(os.listdir(result_root)):
        d = os.path.join(result_root, entry)
        if not os.path.isdir(d):
            continue
        if not entry.startswith(f"{sequence}_"):
            continue
        mult = parse_multiplier_from_dirname(entry)
        if mult is None:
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
        
        # 读取IMU噪声参数
        gyro_noise, acc_noise = get_imu_noise_params(config_dir, exp_type, mult)
        
        rows.append(EvalRow(
            multiplier=mult,
            coverage_pct=metrics["coverage_pct"],
            status=metrics["status"],
            rmse=rmse,
            ate=metrics["ate"],
            duration=duration,
            gyro_noise=gyro_noise,
            acc_noise=acc_noise,
        ))

    rows.sort(key=lambda r: r.multiplier)
    return rows


def print_table(rows: List[EvalRow], exp_type: str = "") -> None:
    """打印表格，exp_type用于显示ng或na前缀，并显示IMU噪声参数"""
    prefix = ""
    if exp_type == "gyro":
        prefix = "ng"
    elif exp_type == "acc":
        prefix = "na"
    elif exp_type == "imu":
        prefix = "ng+na"
    
    print(f"{'参数倍数':<12} {'ng值':<15} {'na值':<15} {'Coverage (%)':<15} {'RMSE (m)':<12} {'ATE (m)':<12}")
    print("-" * 90)
    for r in rows:
        rmse_str = f"{r.rmse:.4f}" if r.rmse is not None else "N/A"
        ate_str = f"{r.ate:.4f}" if r.ate is not None else "N/A"
        mult_str = f"{prefix}{r.multiplier}x" if prefix else f"{r.multiplier}x"
        
        # 格式化噪声参数（科学计数法）
        ng_str = f"{r.gyro_noise:.2e}" if r.gyro_noise is not None else "N/A"
        na_str = f"{r.acc_noise:.2e}" if r.acc_noise is not None else "N/A"
        
        print(f"{mult_str:<12} {ng_str:<15} {na_str:<15} {r.coverage_pct:>13.2f}%  {rmse_str:<12} {ate_str:<12}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--type", choices=["gyro", "acc", "imu", "all"], default="all")
    ap.add_argument("--seq", type=str, default="seq1",
                    help="要运行的序列名称，如 seq1, seq2 等")
    args = ap.parse_args()
    # 为了向后兼容，也支持 --sequence 参数
    sequence = args.seq

    config_dir, result_base, workspace, vo_config = resolve_runtime_paths()
    gt_root = "/home/zyy/Algs/svo2/Results_svo2/CERBERUS/stereo+imu"

    print("=" * 60)
    print(f"CERBERUS IMU Noise-Density Sensitivity - {sequence}")
    print("=" * 60)
    print(f"Config dir:   {config_dir}")
    print(f"Result base:  {result_base}")
    print(f"Sequence:     {sequence}")
    print(f"VO config:    {vo_config}")
    print("=" * 60)

    if not os.path.exists(config_dir):
        print(f"ERROR: config dir not found: {config_dir}")
        print("Please run: python3 /airslam/scripts/generate_imu_sensitivity_configs.py")
        return

    if not os.path.exists(vo_config):
        print(f"ERROR: vo config not found: {vo_config}")
        return

    baseline_src = find_original_baseline_result(sequence)
    if baseline_src:
        print(f"Baseline found: {baseline_src}")
    else:
        print("⚠ Baseline NOT found under /ws/results/CERBERUS. 1x runs will be executed normally.")

    to_run = list(EXPERIMENTS.keys()) if args.type == "all" else [args.type]
    
    # 汇总所有实验的结果
    all_rows: List[Tuple[str, EvalRow]] = []  # (exp_type, row)

    for exp_type in to_run:
        cfg = EXPERIMENTS[exp_type]
        prefix = cfg["prefix"]
        multipliers = cfg["multipliers"]
        result_root = os.path.join(result_base, cfg["result_subdir"])
        ensure_dir(result_root)

        print("\n" + "=" * 60)
        print(f"Running experiment type: {exp_type}")
        print(f"Result dir: {result_root}")
        print("=" * 60)

        for m in multipliers:
            name = f"{sequence}_{m}x"
            out_dir = os.path.join(result_root, name)
            ensure_dir(out_dir)
            traj_path = os.path.join(out_dir, "trajectory_v0.txt")

            # baseline shortcut for 1x
            if m == 1 and baseline_src:
                if not (os.path.exists(traj_path) and os.path.getsize(traj_path) > 100):
                    try_symlink_or_copy(baseline_src, traj_path)
                    print(f"  ⊙ Baseline 1x: linked/copied to {traj_path}")
                else:
                    print(f"  ⊙ Skip (already exists): {name}")
                continue

            if os.path.exists(traj_path) and os.path.getsize(traj_path) > 100:
                print(f"  ⊙ Skip (already exists): {name}")
                continue

            cam_cfg_name = f"{prefix}{m}x.yaml"
            cam_cfg_path = os.path.join(config_dir, cam_cfg_name)
            if not os.path.exists(cam_cfg_path):
                print(f"  ⚠ Missing camera config: {cam_cfg_path}")
                continue

            dataroot = f"/datasets/CERBERUS/anymal_3/{sequence}"
            cmd = build_roslaunch_cmd(workspace, vo_config, cam_cfg_path, dataroot, out_dir)
            print(f"  ▶ Run {name} using {cam_cfg_name} (timeout=600s)")
            ok = run_one(cmd, timeout_sec=600)
            if not ok:
                print(f"  ✗ Failed: {name}")

        # evaluate this experiment set
        print("\n" + "=" * 60)
        print(f"Evaluation: {exp_type}")
        print("=" * 60)
        try:
            rows = evaluate_result_set(result_root, sequence, gt_root, config_dir, exp_type)
            if not rows:
                print("No result folders found to evaluate.")
            else:
                print_table(rows, exp_type=exp_type)
                
                # write CSV summary
                csv_path = os.path.join(result_root, f"{sequence}_summary.csv")
                with open(csv_path, "w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        "multiplier", "ng", "na", "coverage_pct",
                        "status", "rmse_m", "ate_m", "duration_s"
                    ])
                    for r in rows:
                        prefix = ""
                        if exp_type == "gyro":
                            prefix = "ng"
                        elif exp_type == "acc":
                            prefix = "na"
                        elif exp_type == "imu":
                            prefix = "ng+na"
                        mult_str = f"{prefix}{r.multiplier}x" if prefix else f"{r.multiplier}x"
                        
                        writer.writerow([
                            mult_str,
                            f"{r.gyro_noise:.2e}" if r.gyro_noise is not None else "",
                            f"{r.acc_noise:.2e}" if r.acc_noise is not None else "",
                            r.coverage_pct,
                            r.status,
                            r.rmse if r.rmse is not None else "",
                            r.ate if r.ate is not None else "",
                            r.duration,
                        ])
                print(f"\n✓ Saved CSV summary: {csv_path}")
                
                # write text summary (backward compatibility)
                summary_path = os.path.join(result_root, f"{sequence}_summary.txt")
                with open(summary_path, "w") as f:
                    f.write(f"{'multiplier':<12} {'ng':<15} {'na':<15} {'coverage_pct':<15} {'status':<12} {'rmse_m':<12} {'ate_m':<12} {'duration_s':<10}\n")
                    for r in rows:
                        prefix = ""
                        if exp_type == "gyro":
                            prefix = "ng"
                        elif exp_type == "acc":
                            prefix = "na"
                        elif exp_type == "imu":
                            prefix = "ng+na"
                        mult_str = f"{prefix}{r.multiplier}x" if prefix else f"{r.multiplier}x"
                        
                        ng_str = f"{r.gyro_noise:.2e}" if r.gyro_noise is not None else "N/A"
                        na_str = f"{r.acc_noise:.2e}" if r.acc_noise is not None else "N/A"
                        
                        f.write(
                            f"{mult_str:<12} {ng_str:<15} {na_str:<15} {r.coverage_pct:<15.2f} {r.status:<12} "
                            f"{(r.rmse if r.rmse is not None else float('nan')):<12.4f} "
                            f"{(r.ate if r.ate is not None else float('nan')):<12.4f} {r.duration:<10.2f}\n"
                        )
                print(f"✓ Saved text summary: {summary_path}")
                
                # 检查失败实验
                failed = [r for r in rows if r.status == "CRASHED"]
                if failed:
                    print(f"\n⚠ 警告: {len(failed)} 个实验标记为失败/崩溃 (Coverage < 80%):")
                    for r in failed:
                        print(f"  - {r.multiplier}x: Coverage = {r.coverage_pct:.2f}%")
                
                # 保存到汇总列表
                for r in rows:
                    all_rows.append((exp_type, r))
        except Exception as e:
            print(f"⚠ Evaluation failed: {e}")
            import traceback
            traceback.print_exc()
    
    # 生成汇总CSV文件
    if all_rows:
        summary_dir = "/ws/results/imu_sensitivity"
        if not os.path.exists("/ws/results"):
            # fallback to local path
            summary_dir = os.path.join(result_base, "imu_sensitivity")
        ensure_dir(summary_dir)
        
        csv_path = os.path.join(summary_dir, "summary.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "experiment_type", "multiplier", "ng", "na", "coverage_pct",
                "status", "rmse_m", "ate_m", "duration_s"
            ])
            for exp_type_val, r in all_rows:
                prefix = ""
                if exp_type_val == "gyro":
                    prefix = "ng"
                elif exp_type_val == "acc":
                    prefix = "na"
                elif exp_type_val == "imu":
                    prefix = "ng+na"
                mult_str = f"{prefix}{r.multiplier}x" if prefix else f"{r.multiplier}x"
                
                writer.writerow([
                    exp_type_val,
                    mult_str,
                    f"{r.gyro_noise:.2e}" if r.gyro_noise is not None else "",
                    f"{r.acc_noise:.2e}" if r.acc_noise is not None else "",
                    r.coverage_pct,
                    r.status,
                    r.rmse if r.rmse is not None else "",
                    r.ate if r.ate is not None else "",
                    r.duration,
                ])
        print(f"\n{'='*60}")
        print(f"✓ 汇总CSV已保存: {csv_path}")
        print(f"{'='*60}")

    print("\n完成！")


if __name__ == "__main__":
    main()


