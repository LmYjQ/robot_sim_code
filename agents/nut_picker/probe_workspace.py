"""一次性脚本: 扫一个 XYZ 网格, 记录 arm.pose_check 的 OK/FAIL。

用于确定 LinkerArmA7 在 base_link 下 end-effector XYZ 的可达范围。
不需要相机、不需要 hand、不动臂,只 instantiate arm + pose_check。

用法:
    # 扫右臂(默认 robot_id 即 nut_picker 当前右臂)
    python -m agents.nut_picker.probe_workspace

    # 自定义网格
    python -m agents.nut_picker.probe_workspace \\
        --xs "-0.45,0.10:0.05" --ys "-0.30,0.20:0.05" --zs "0.05,0.55:0.05" \\
        --robot-id <LEFT_OR_RIGHT_ID>

输出:
    logs/workspace_<ts>.npy   → (N, 4) float32: [x, y, z, ok]
    logs/workspace_<ts>.csv   → 人类可读
    stdout                     → 按 Z 高度汇总的 XY 边界 + 半径范围
"""

import argparse
import csv
import logging
import math
import os
import time

import numpy as np

import rabo_robocap

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger("probe_workspace")


def parse_range(spec: str) -> list[float]:
    """'start,stop:step' -> 含两端点的等差数列。
    例: '-0.4,0.4:0.05' -> [-0.4, -0.35, ..., 0.4]
    """
    span, step = spec.split(":")
    start_s, stop_s = span.split(",")
    start = float(start_s)
    stop = float(stop_s)
    step = float(step)
    n = int(round((stop - start) / step)) + 1
    return [start + i * step for i in range(n)]


def main():
    p = argparse.ArgumentParser(
        description="扫描 LinkerArmA7 工作空间 (XYZ 网格 + arm.pose_check)"
    )
    # 默认用 nut_picker 当前右臂 ID
    p.add_argument(
        "--robot-id",
        default="r412d237980e3167577d7aece10f7aedb",
        help="arm robot_id (默认 = nut_picker 当前 RIGHT_ARM_ID)",
    )
    p.add_argument("--mode", default="sim", choices=["sim", "real"])
    p.add_argument("--xs", default="-0.45,0.10:0.05", help="X 网格 'start,stop:step'")
    p.add_argument("--ys", default="-0.30,0.20:0.05", help="Y 网格")
    p.add_argument("--zs", default="0.05,0.55:0.05",  help="Z 网格")
    p.add_argument("--roll",  type=float, default=0.0)
    p.add_argument("--pitch", type=float, default=math.pi)
    p.add_argument("--yaw",   type=float, default=0.0)
    p.add_argument("--out-dir", default="logs")
    args = p.parse_args()

    xs = parse_range(args.xs)
    ys = parse_range(args.ys)
    zs = parse_range(args.zs)
    total = len(xs) * len(ys) * len(zs)
    logger.info(
        f"网格: X={len(xs)} Y={len(ys)} Z={len(zs)} = {total} 个点"
    )
    logger.info(f"robot_id={args.robot_id} mode={args.mode}")
    logger.info(f"rpy=({args.roll:.3f}, {args.pitch:.3f}, {args.yaw:.3f})")

    arm = rabo_robocap.LinkerArmA7(robot_id=args.robot_id, mode=args.mode)
    try:
        results = np.zeros((total, 4), dtype=np.float32)
        idx = 0
        t0 = time.time()
        for z in zs:
            for y in ys:
                for x in xs:
                    try:
                        ok, msg = arm.pose_check(
                            x, y, z,
                            roll=args.roll, pitch=args.pitch, yaw=args.yaw,
                        )
                    except Exception as e:
                        logger.warning(f"pose_check({x:.3f},{y:.3f},{z:.3f}) 异常: {e}")
                        ok = False
                    results[idx] = (x, y, z, 1.0 if ok else 0.0)
                    idx += 1
        dt = time.time() - t0
        n_ok = int(results[:, 3].sum())
        logger.info(
            f"扫描完成: {n_ok}/{total} 可达 ({n_ok/total*100:.1f}%)"
            f"  用时 {dt:.1f}s ({dt/total*1000:.1f}ms/点)"
        )
    finally:
        try:
            arm.shutdown()
        except Exception as e:
            logger.warning(f"arm.shutdown 异常: {e}")

    os.makedirs(args.out_dir, exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S")
    npy_path = os.path.join(args.out_dir, f"workspace_{ts}.npy")
    np.save(npy_path, results)
    logger.info(f"numpy 结果: {npy_path}")

    csv_path = os.path.join(args.out_dir, f"workspace_{ts}.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x", "y", "z", "ok"])
        for row in results:
            w.writerow([f"{row[0]:.4f}", f"{row[1]:.4f}", f"{row[2]:.4f}", int(row[3])])
    logger.info(f"CSV 结果: {csv_path}")

    # 按 Z 汇总边界
    print("\n" + "=" * 72)
    print(f"按 Z 高度汇总 (robot_id={args.robot_id[:16]}...):")
    print("=" * 72)
    for z in zs:
        mask = np.isclose(results[:, 2], z, atol=1e-4) & (results[:, 3] > 0.5)
        if not mask.any():
            print(f"  Z={z:.3f}: 无可达点")
            continue
        xs_ok = results[mask, 0]
        ys_ok = results[mask, 1]
        r_ok = np.sqrt(xs_ok ** 2 + ys_ok ** 2)
        print(
            f"  Z={z:.3f}: 可达 {mask.sum():>3d} 点 | "
            f"X∈[{xs_ok.min():+.3f}, {xs_ok.max():+.3f}] | "
            f"Y∈[{ys_ok.min():+.3f}, {ys_ok.max():+.3f}] | "
            f"R∈[{r_ok.min():.3f}, {r_ok.max():.3f}]"
        )
    print("=" * 72)
    print(f"原始数据: {npy_path} / {csv_path}")


if __name__ == "__main__":
    main()