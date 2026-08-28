"""nut_picker agent 入口。

────────────────────────────────────────────────────────────────────────
非 LLM agent(plain script 风格,跟 camera_demo / arm_hand_demo 一致)。
平台以 `python3 -u main.py` 启动,加载本子包并调 run()。

流程:
  1. CameraHub 订阅 head_rgb + head_depth,等首帧
  2. detector.detect_nuts / detect_box 找 3 个螺母(按面积排大/中/小)+ 3 个 cell
  3. geometry.pixel_to_base 把每个像素反投影到 base_link XYZ
  4. motion.PickPlaceRunner 顺序执行 big→cell0、medium→cell1、small→cell2

环境变量:
  NUT_PICKER_DRY_RUN=1   只检测+打印动作序列,不实际驱动机械臂
  NUT_PICKER_SAVE_OVERLAY=0  不保存带标注的 PNG(默认保存到 camera_frames/)

────────────────────────────────────────────────────────────────────────
"""

import logging
import os
import time

import numpy as np

from drivers.camera import CameraHub
import rabo_robocap
from rabo_robocap import LinkerArmA7
# LinkerHandO6Left / LinkerHandO6Right 不在这里 import,
# 用 getattr 动态拿 — SDK 没 LinkerHandO6Right 时给清晰错误而不是 ImportError。

# 加载场景 GT(用于 [compare] 三列对比日志)
from agents.position_validation import validation as pv_validation

from . import config
from . import detector
from . import geometry
from . import motion as motion_module


__all__ = ["run"]


logger = logging.getLogger("nut_picker")


def _wait_first_frames(hub: CameraHub, timeout: float) -> dict:
    """等到所有相机都收到至少一帧,返回 get_all() 快照。"""
    deadline = time.time() + timeout
    while time.time() < deadline:
        frames = hub.get_all()
        missing = [n for n in config.CAMERAS if n not in frames]
        if not missing:
            return frames
        time.sleep(0.2)
    return hub.get_all()


def _save_overlay(rgb: np.ndarray, nuts: list[dict], box: dict) -> None:
    """把检测结果画到 RGB 上,保存为 PNG(便于人工调参)。"""
    import cv2
    os.makedirs(config.OVERLAY_DIR, exist_ok=True)
    bgr = detector.draw_overlay(rgb, nuts, box)
    ts = time.strftime("%Y%m%d-%H%M%S")
    out = os.path.join(config.OVERLAY_DIR, f"nut_picker_overlay_{ts}.png")
    cv2.imwrite(out, bgr)
    logger.info(f"[nut_picker] 可视化已保存: {out}")


def _save_debug_overlay(rgb: np.ndarray, *, note: str = "",
                        nuts: list[dict] | None = None,
                        box: dict | None = None,
                        prefix: str = "debug") -> str | None:
    """即使 nuts 或 box 为空也保存调试图(显示 mask/候选轮廓等)。返回路径。"""
    import cv2
    n_info = detector.inspect_nuts(rgb)
    b_info = detector.inspect_box(rgb)
    panel = detector.draw_debug_overlay(
        rgb,
        nut_mask=n_info["mask"],
        box_mask=b_info["mask"],
        raw_contours=n_info["raw_contours"],
        kept_contours=n_info["kept_contours"],
        box_candidates=b_info["box_candidates"],
        nuts=nuts,
        box=box,
        note=note,
    )
    os.makedirs(config.OVERLAY_DIR, exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S")
    out = os.path.join(config.OVERLAY_DIR, f"nut_picker_{prefix}_{ts}.png")
    cv2.imwrite(out, panel)
    logger.info(f"[nut_picker] 调试图已保存: {out}")
    return out


def run():
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(
        log_dir, f"nut_picker_{time.strftime('%Y%m%d-%H%M%S')}.log"
    )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(),   # stderr,保留平台可见性
        ],
        force=True,   # 防止别处已 basicConfig 过导致本设置被忽略
    )
    logger.info(f"[nut_picker] 日志写入: {log_path}")

    dry_run = config.DRY_RUN
    save_overlay = config.SAVE_OVERLAY
    logger.info(
        f"[nut_picker] 启动:DRY_RUN={dry_run} SAVE_OVERLAY={save_overlay} "
        f"ARM_MODE={config.ARM_MODE}"
    )

    # ── 0. 启动自检:占位 ID + hand 类存在性 ─────────────────────
    arm_id, hand_id = config.selected_arm_ids()
    hand_cls_name = "LinkerHandO6Right" if config.is_right_arm() else "LinkerHandO6Left"
    if "TODO_FILL" in arm_id or "TODO_FILL" in hand_id:
        logger.error(
            f"[nut_picker] ARM_TO_USE={config.ARM_TO_USE!r},"
            f" 但 RIGHT_*_ID 仍有 TODO_FILL 占位未填: arm_id={arm_id!r} hand_id={hand_id!r}。"
            f" 改 agents/nut_picker/config.py 后再跑。"
        )
        return None
    if not hasattr(rabo_robocap, hand_cls_name):
        logger.error(
            f"[nut_picker] rabo_robocap.{hand_cls_name} 不存在(SDK 类名可能不同),"
            f" 用 `python -c \"import rabo_robocap; print([n for n in dir(rabo_robocap) if 'Hand' in n])\"`"
            f" 查 SDK 实际类名后改 __init__.run 的 hand_cls_name。"
        )
        return None
    hand_cls = getattr(rabo_robocap, hand_cls_name)
    logger.info(
        f"[nut_picker] ARM_TO_USE={config.ARM_TO_USE}"
        f" arm_id={arm_id} hand_id={hand_id} hand_cls={hand_cls_name}"
    )

    # ── 0b. 加载场景 GT(供 [compare] 三列对比用,缺失不致命) ────────
    gt_by_label: dict = {}
    try:
        scene = pv_validation.load_scene_params()
        scene_nuts = [o for o in scene["objects"] if o["kind"] == "nut"]
        gt_by_label = {
            label: tuple(o["xyz"])
            for label, o in zip(["big", "medium", "small"], scene_nuts)
        }
        logger.info(
            f"[nut_picker] 已加载场景 GT: {gt_by_label}"
        )
    except pv_validation.ValidationError as e:
        logger.warning(f"[nut_picker] 场景 GT 加载失败,[compare] 跳过对比: {e}")

    # ── 1. 相机 ────────────────────────────────────────────────────
    hub = CameraHub(config.CAMERAS, node_name="nut_picker")
    logger.info(f"[nut_picker] 已订阅 {len(config.CAMERAS)} 路相机: {list(config.CAMERAS)}")

    frames = _wait_first_frames(hub, config.WAIT_TIMEOUT)
    rgb_frame = frames.get("head_rgb")
    depth_frame = frames.get("head_depth")
    if rgb_frame is None or depth_frame is None:
        logger.error(
            f"[nut_picker] 未收到 head_rgb 或 head_depth,frames={list(frames.keys())}"
        )
        hub.shutdown()
        return None
    rgb = rgb_frame["array"]
    depth = depth_frame["array"]
    rgb_shape = (rgb_frame["height"], rgb_frame["width"])  # (H, W)
    logger.info(f"[nut_picker] rgb.shape={rgb.shape}  depth.shape={depth.shape}")

    # ── 2. 检测 ────────────────────────────────────────────────────
    nuts = None
    box = None
    try:
        nuts = detector.detect_nuts(rgb)
        box = detector.detect_box(rgb)
    except detector.DetectionError as e:
        logger.error(f"[nut_picker] 检测失败: {e}")
        # 即使失败也输出可视调试图(显示 mask/候选轮廓等),方便调参
        _save_debug_overlay(rgb, note=f"DETECTION FAILED: {e}",
                            nuts=nuts, box=box, prefix="fail")
        hub.shutdown()
        return None

    # ── 3. 可视化(可选)───────────────────────────────────────────────
    if save_overlay:
        _save_overlay(rgb, nuts, box)

    # ── 4. 反投影到 base 坐标 ────────────────────────────────────────
    # 完整坐标链路(2026-08-28 修复):
    #   像素 → depth → 相机内参 → camera frame
    #     → HEAD_TO_BASE_T (camera → 世界)        [标定得出,见 config.HEAD_TO_BASE_T]
    #     → selected_arm_to_world_T() 的 inverse    [「世界 → 臂 base_link」,必填]
    #     → arm.move_to()
    #
    # 之前 bug:直接把 pixel_to_base 的输出(世界 XYZ)喂给 arm.move_to() ——
    # 但 arm.move_to() 用的是「臂自己的 base_link」系,不在世界原点上,差一个
    # 刚体变换,所以 IK 解出来坐标对不上,触发 out_of_workspace。
    T_arm_to_world = config.selected_arm_to_world_T()
    if (config.is_right_arm() and config.RIGHT_ARM_TO_WORLD_T is None) or (
        not config.is_right_arm() and config.LEFT_ARM_TO_WORLD_T is None
    ):
        logger.warning(
            f"[nut_picker] ⚠️ {config.ARM_TO_USE!r} 臂的 *_ARM_TO_WORLD_T 未填,"
            f" fallback 单位矩阵(世界 ≈ 臂 base_link)→ 大概率 out_of_workspace。"
            f" 请在 config.py 填好并跑 calibrate_arm_base.py 重测。"
        )
    T_world_to_arm = np.linalg.inv(T_arm_to_world)
    logger.info(
        f"[nut_picker] 坐标系链: pixel → cam → HEAD_TO_BASE_T (→ 世界) → inv(T_arm_to_world) → 臂 base_link"
    )

    pairs = list(zip(nuts, box["cells"]))   # 按 (big, cell0), (medium, cell1), (small, cell2)
    targets = []  # [(nut_label, nut_xyz_world, nut_xyz_arm, cell_idx, cell_xyz_world, cell_xyz_arm), ...]
    for nut, cell in pairs:
        n_xyz_world = geometry.pixel_to_base(
            *nut["centroid_px"], rgb_shape=rgb_shape, depth=depth,
            intrinsics=config.HEAD_CAMERA_INTRINSICS,
            head_to_base_T=config.HEAD_TO_BASE_T,
            table_z_fallback_m=config.TABLE_Z_FALLBACK_M,
        )
        c_xyz_world = geometry.pixel_to_base(
            *cell["centroid_px"], rgb_shape=rgb_shape, depth=depth,
            intrinsics=config.HEAD_CAMERA_INTRINSICS,
            head_to_base_T=config.HEAD_TO_BASE_T,
            table_z_fallback_m=config.TABLE_Z_FALLBACK_M,
        )
        if n_xyz_world is None or c_xyz_world is None:
            logger.error(f"[nut_picker] 反投影失败: nut={nut['label']} cell={cell['index']}")
            hub.shutdown()
            return None
        # 世界 → 臂 base_link
        n_xyz_arm = tuple(
            float(v) for v in (T_world_to_arm @ np.array([*n_xyz_world, 1.0]))[:3]
        )
        c_xyz_arm = tuple(
            float(v) for v in (T_world_to_arm @ np.array([*c_xyz_world, 1.0]))[:3]
        )
        targets.append(
            (nut["label"], n_xyz_world, n_xyz_arm, cell["index"], c_xyz_world, c_xyz_arm)
        )
        logger.info(
            f"[plan] 计算坐标  nut {nut['label']:>6s}"
            f"  world=({n_xyz_world[0]:+.4f}, {n_xyz_world[1]:+.4f}, {n_xyz_world[2]:+.4f})"
            f"  arm_base=({n_xyz_arm[0]:+.4f}, {n_xyz_arm[1]:+.4f}, {n_xyz_arm[2]:+.4f})"
            f"  |  cell{cell['index']}"
            f"  world=({c_xyz_world[0]:+.4f}, {c_xyz_world[1]:+.4f}, {c_xyz_world[2]:+.4f})"
            f"  arm_base=({c_xyz_arm[0]:+.4f}, {c_xyz_arm[1]:+.4f}, {c_xyz_arm[2]:+.4f})"
        )

    # ── 5. 执行抓放 ─────────────────────────────────────────────────
    arm = LinkerArmA7(robot_id=arm_id, mode=config.ARM_MODE)
    hand = hand_cls(robot_id=hand_id, mode=config.HAND_MODE)
    runner = motion_module.PickPlaceRunner(arm, hand, config)

    try:
        runner.home()
        # 预备姿态决策树(2026-08-28):
        #   1. PREPARE_JOINT_POSES 非空 → 关节角预备(直接定姿态,不走 pose_check 凑)
        #   2. 否则 PREPARE_POSES 非空 → XYZ 预备(走 pose_check)
        #   3. 两条都空 → motion.prepare_safe() 基于 arm.get_pose() 实读做小幅抬升
        #      (取代之前硬编码占位值 -0.15/-0.15/0.28 必 out_of_workspace 的旧实现)
        ok_prep = True
        if config.PREPARE_JOINT_POSES:
            labels = [label for _, label in config.PREPARE_JOINT_POSES]
            logger.info(
                f"[nut_picker] 关节角预备姿态 {len(config.PREPARE_JOINT_POSES)} 步: {labels}"
            )
            ok_prep = runner.prepare_by_joints(config.PREPARE_JOINT_POSES)
        elif config.PREPARE_POSES:
            labels = [p[-1] for p in config.PREPARE_POSES]
            logger.info(
                f"[nut_picker] XYZ 预备姿态 {len(config.PREPARE_POSES)} 步: {labels}"
            )
            ok_prep = runner.prepare_pose(config.PREPARE_POSES)
        else:
            logger.info(
                "[nut_picker] PREPARE_JOINT_POSES / PREPARE_POSES 都为空,"
                " 用 prepare_safe()(基于 arm.get_pose() 实读 + 安全增量)"
            )
            ok_prep = runner.prepare_safe()
        if not ok_prep:
            logger.error("[nut_picker] 预备姿态失败,中止")
            runner.shutdown()
            hub.shutdown()
            return None
        for label, n_xyz_world, n_xyz_arm, c_idx, c_xyz_world, c_xyz_arm in targets:
            if dry_run:
                logger.info(
                    f"[dry-run] pick {label} @ {n_xyz_arm} (world={n_xyz_world})"
                    f" → cell{c_idx} @ {c_xyz_arm} (world={c_xyz_world}) (skip motion)"
                )
                continue
            # 直接用臂 base_link 系下的 XYZ(motion 内部加 APPROACH/GRASP/PLACE 偏移)
            nx, ny, nz = n_xyz_arm
            cx, cy, cz = c_xyz_arm
            # 「发给 arm.move_to 的入参」= motion.pick / motion.place 的第一参数 = n_xyz_arm / c_xyz_arm
            # (motion 内部再加 APPROACH/GRASP/PLACE 偏移,见 motion._move_to 日志)
            logger.info(
                f"[exec] world → arm_base 变换已应用,即将发给 arm.move_to:"
                f" pick target=({nx:+.4f}, {ny:+.4f}, {nz:+.4f})"
                f" | place target=({cx:+.4f}, {cy:+.4f}, {cz:+.4f})"
                f" | {label} → cell{c_idx}"
            )
            # [compare] 四列一行:场景 GT / 反投影到世界 / 转到臂 base / 即将发给 motion
            # (现在 APPROACH=0,world_base == arm_base + 0;调 APPROACH 后 arm_base 的 Z 会再加偏移)
            gt = gt_by_label.get(label)
            if gt is not None:
                err_world_mm = (
                    float(np.linalg.norm(np.array(n_xyz_world) - np.array(gt)))
                    * 1000.0
                )
                logger.info(
                    f"[compare] {label:>6s} | "
                    f"gt_scene=({gt[0]:+.4f}, {gt[1]:+.4f}, {gt[2]:+.4f}) | "
                    f"detected_world=({n_xyz_world[0]:+.4f}, {n_xyz_world[1]:+.4f}, {n_xyz_world[2]:+.4f}) | "
                    f"to_arm_base=({nx:+.4f}, {ny:+.4f}, {nz:+.4f}) | "
                    f"move_to_input=({nx:+.4f}, {ny:+.4f}, {nz:+.4f}) | "
                    f"err_world_vs_gt={err_world_mm:6.1f}mm"
                )
            else:
                logger.warning(
                    f"[compare] {label:>6s} | scene GT 缺失,跳过对比"
                )
            ok_pick = runner.pick(nx, ny, nz)
            if not ok_pick:
                logger.warning(f"[exec] pick {label} 失败,跳过 place")
                continue
            ok_place = runner.place(cx, cy, cz)
            if not ok_place:
                logger.warning(f"[exec] place {label} 失败")
        runner.home()
    except motion_module.MotionError as e:
        logger.error(f"[nut_picker] 运动失败: {e}")
    finally:
        runner.shutdown()
        hub.shutdown()

    logger.info("[nut_picker] 退出")
    return targets