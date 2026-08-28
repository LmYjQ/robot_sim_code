"""PickPlaceRunner:在 LinkerArmA7 + LinkerHandO6Left 上封装 pick/place 原语。

────────────────────────────────────────────────────────────────────────
约定:
  - 每个 move_to 之前先 pose_check,不可达直接放弃,不再尝试(避免无效 IK)。
  - IKSolutionError / JointLimitError / RobocapError 一律捕获并按
    MOTION_RETRIES 重试,超过 raise MotionError 给 __init__.run() 处理。
  - 抓取:hand.grasp_force(strength, fingers) — 该方法在 LinkerHandO6Left 上存在。
    (arm_hand_demo 里的 hand.clench(...) 是过期方法,会 AttributeError。)
  - 释放:hand.open(blocking=True)。
────────────────────────────────────────────────────────────────────────
"""

import logging
from typing import Optional

logger = logging.getLogger("nut_picker.motion")


class MotionError(RuntimeError):
    """单步动作重试耗尽后抛出。"""


class PickPlaceRunner:
    """封装 pick / place / home / shutdown。"""

    def __init__(self, arm, hand, cfg):
        self.arm = arm
        self.hand = hand
        self.cfg = cfg

    # ── 内部辅助 ─────────────────────────────────────────────────────
    def _rpy_str(self) -> str:
        return (
            f"rpy=({self.cfg.GRIPPER_ROLL:.3f}, "
            f"{self.cfg.GRIPPER_PITCH:.3f}, "
            f"{self.cfg.GRIPPER_YAW:.3f})"
        )

    def _xyz_str(self, x: float, y: float, z: float) -> str:
        return f"@({x:.4f}, {y:.4f}, {z:.4f})"

    def _pose_check(self, x: float, y: float, z: float) -> bool:
        """调 arm.pose_check,记录失败原因。

        日志:每次都打印入参 (x, y, z, rpy) + OK/FAIL。
        """
        xyz = self._xyz_str(x, y, z)
        rpy = self._rpy_str()
        try:
            ok, msg = self.arm.pose_check(
                x, y, z,
                roll=self.cfg.GRIPPER_ROLL,
                pitch=self.cfg.GRIPPER_PITCH,
                yaw=self.cfg.GRIPPER_YAW,
            )
        except Exception as e:
            logger.warning(f"[pose_check] {xyz} {rpy} -> EXC: {e}")
            return False
        if ok:
            logger.info(f"[pose_check] {xyz} {rpy} -> OK")
        else:
            logger.warning(
                f"[pose_check] {xyz} {rpy} -> FAIL ({msg});"
                f" [motion] pose_check 不可达 @({x:.3f},{y:.3f},{z:.3f}): {msg}"
            )
        return bool(ok)

    def _move_to(self, x: float, y: float, z: float, label: str) -> bool:
        """带重试的 move_to,异常按 MOTION_RETRIES 次数重试。

        日志:每次真正调用 arm.move_to 前打印完整入参 (x, y, z, rpy) + 标签 + 重试次数。
        """
        xyz = self._xyz_str(x, y, z)
        rpy = self._rpy_str()
        last_err = None
        for attempt in range(1, self.cfg.MOTION_RETRIES + 1):
            logger.info(
                f"[move_to]   -> arm.move_to {xyz} {rpy}"
                f" | attempt={attempt}/{self.cfg.MOTION_RETRIES} | label={label}"
            )
            try:
                self.arm.move_to(
                    x, y, z,
                    roll=self.cfg.GRIPPER_ROLL,
                    pitch=self.cfg.GRIPPER_PITCH,
                    yaw=self.cfg.GRIPPER_YAW,
                    blocking=True,
                )
                return True
            except Exception as e:
                last_err = e
                logger.warning(
                    f"[motion] {label} attempt {attempt}/{self.cfg.MOTION_RETRIES} 失败: {e}"
                )
        raise MotionError(f"{label} 重试 {self.cfg.MOTION_RETRIES} 次仍失败: {last_err}")

    # ── 高层动作 ─────────────────────────────────────────────────────
    def home(self) -> bool:
        """回到 home 姿态 + 张开手。"""
        logger.info("[motion] 调用 arm.home")
        try:
            self.arm.home(blocking=True)
            logger.info("[motion] arm.home 完成, 调用 hand.open")
            self.hand.open(blocking=True)
            logger.info("[motion] home 成功完成")
            return True
        except Exception as e:
            logger.warning(f"[motion] home 失败: {e}")
            return False

    def prepare_pose(self, poses: list) -> bool:
        """按 poses 列表顺序跑一系列 arm.move_to,用于跳出默认 home 卡位。

        poses: 每个元素是 (x, y, z, label) 或 (x, y, z)
               label 可选,默认 "step N"
        返回:全部 pose_check OK + move_to 成功 → True
              任一步 pose_check FAIL → False(不抛 MotionError)
        日志:每步都打 [prepare] / [pose_check] / [move_to],坐标系不对会立刻看到。
        """
        for i, pose in enumerate(poses):
            if len(pose) == 4:
                x, y, z, label = pose
            elif len(pose) == 3:
                x, y, z = pose
                label = f"step{i+1}"
            else:
                logger.warning(f"[prepare] 跳过非法 pose (长度={len(pose)}): {pose}")
                continue
            logger.info(
                f"[prepare] step {i+1}/{len(poses)}: {label}"
                f" target=({x:.4f}, {y:.4f}, {z:.4f})"
            )
            if not self._pose_check(x, y, z):
                logger.error(
                    f"[prepare] step {i+1} {label} pose_check 不可达"
                    f" @({x:.3f}, {y:.3f}, {z:.3f}) → 中断后续预备动作"
                )
                return False
            self._move_to(
                x, y, z, f"prepare {label} @({x:.3f}, {y:.3f}, {z:.3f})"
            )
        logger.info(f"[prepare] {len(poses)} 步全部完成")
        return True

    def pick(self, x: float, y: float, z: float) -> bool:
        """在 (x, y, z) 抓一个目标。z 是从 depth 反投影到 base 系的高度(米)。

        流程:approach(抬升到 z+APPROACH) → descend(降到 z+GRASP) →
              grasp_force → lift(回 approach)。
        GRASP_HEIGHT_M 是 z 之上的小偏移(避免压桌面)。

        日志:打印入参 (x, y, z) + 经高度偏移后传给 arm.move_to 的 plan(approach_z / grasp_z)。
        """
        approach_z = z + self.cfg.APPROACH_HEIGHT_M
        grasp_z = z + self.cfg.GRASP_HEIGHT_M

        logger.info(
            f"[pick] target input=({x:.4f}, {y:.4f}, {z:.4f})"
            f" | APPROACH_OFFSET={self.cfg.APPROACH_HEIGHT_M:+.3f}"
            f" GRASP_OFFSET={self.cfg.GRASP_HEIGHT_M:+.3f}"
        )
        logger.info(
            f"[pick]   plan approach_z = {z:.4f} + {self.cfg.APPROACH_HEIGHT_M:+.3f} = {approach_z:.4f}"
        )
        logger.info(
            f"[pick]   plan grasp_z    = {z:.4f} + {self.cfg.GRASP_HEIGHT_M:+.3f} = {grasp_z:.4f}"
        )

        if not self._pose_check(x, y, approach_z):
            return False
        self._move_to(x, y, approach_z, f"pick approach @({x:.3f},{y:.3f},{approach_z:.3f})")

        if not self._pose_check(x, y, grasp_z):
            return False
        self._move_to(x, y, grasp_z, f"pick descend @({x:.3f},{y:.3f},{grasp_z:.3f})")

        # 抓取:grasp_force 返回 False 表示力矩未达阈值,但螺母可能已经握住,
        # 不立即 abort,继续 lift + place,看末端是否成功带走。
        grasped = self.hand.grasp_force(
            strength=self.cfg.GRASP_FORCE,
            fingers=self.cfg.GRASP_FINGERS,
            blocking=True,
        )
        logger.info(f"[motion] grasp_force 返回 {grasped}")

        self._move_to(x, y, approach_z, f"pick lift @({x:.3f},{y:.3f},{approach_z:.3f})")
        return True

    def place(self, x: float, y: float, z: float) -> bool:
        """在 (x, y, z) 释放目标。z 是 cell 中心/底面在 base 系的高度(米)。

        流程:approach(抬升到 z+APPROACH) → descend(降到 z+PLACE) →
              open → lift(回 approach)。
        PLACE_HEIGHT_M 是 z 之上的小偏移(避免撞 cell 底)。

        日志:打印入参 (x, y, z) + 经高度偏移后传给 arm.move_to 的 plan(approach_z / place_z)。
        """
        approach_z = z + self.cfg.APPROACH_HEIGHT_M
        place_z = z + self.cfg.PLACE_HEIGHT_M

        logger.info(
            f"[place] target input=({x:.4f}, {y:.4f}, {z:.4f})"
            f" | APPROACH_OFFSET={self.cfg.APPROACH_HEIGHT_M:+.3f}"
            f" PLACE_OFFSET={self.cfg.PLACE_HEIGHT_M:+.3f}"
        )
        logger.info(
            f"[place]   plan approach_z = {z:.4f} + {self.cfg.APPROACH_HEIGHT_M:+.3f} = {approach_z:.4f}"
        )
        logger.info(
            f"[place]   plan place_z    = {z:.4f} + {self.cfg.PLACE_HEIGHT_M:+.3f} = {place_z:.4f}"
        )

        if not self._pose_check(x, y, approach_z):
            return False
        self._move_to(x, y, approach_z, f"place approach @({x:.3f},{y:.3f},{approach_z:.3f})")

        if not self._pose_check(x, y, place_z):
            return False
        self._move_to(x, y, place_z, f"place descend @({x:.3f},{y:.3f},{place_z:.3f})")

        self.hand.open(blocking=True)
        logger.info("[motion] hand.open")

        self._move_to(x, y, approach_z, f"place lift @({x:.3f},{y:.3f},{approach_z:.3f})")
        return True

    def shutdown(self) -> None:
        """关掉 arm/hand,异常吞掉。"""
        for name, obj in (("arm", self.arm), ("hand", self.hand)):
            try:
                obj.shutdown()
            except Exception as e:
                logger.warning(f"[motion] {name}.shutdown 异常: {e}")