"""nut_picker 的全部常量与配置。

────────────────────────────────────────────────────────────────────────
约定:所有可调常量集中在这一处,运行期由环境变量或运行时校验覆盖。
标定相关量(相机内参、head→base 变换)以 TODO 标记,见文末「标定 TODO」节
以及同目录的 README.md。
────────────────────────────────────────────────────────────────────────
"""

import math
import os

import numpy as np

# 复用 camera_demo 的相机 topic 表,只取头部两路(head_rgb + head_depth)。
# 这样不需要再列一遍 topic 名,且只要 camera_demo/config.py 不变这里就跟着不变。
from agents.camera_demo.config import CAMERAS as _ALL_CAMERAS

CAMERAS = {k: v for k, v in _ALL_CAMERAS.items() if k.startswith("head_")}

# 等待首帧的最长时间(秒)
WAIT_TIMEOUT = 20.0


# ══════════════════════════════════════════════════════════════════════
#  机器人
# ══════════════════════════════════════════════════════════════════════
# 复用 arm_hand_demo 的机器人 ID,只动左臂(右手不动)
LEFT_ARM_ID = "rbd03ebf4ebf83c6a6a64754454bc520a"
LEFT_HAND_ID = "r136d7b4b6e527ea3875679b4bf7eeb7d"

# 右臂 ID(2026-08-28 改成右臂抓取 —— medium/small 在左臂工作空间外)
#   arm_id: 已从场景 SDF @name 确认 → r412d237980e3167577d7aece10f7aedb
#   hand_id: 用户未提供,先用 TODO_FILL_RIGHT_HAND_ID 占位,跑前必填:
#       - 仿真里 `ros2 topic list | grep r412d23` 看 hand topic 前缀
#       - 或查场景 SDF 里 right_hand link 的 model @name
RIGHT_ARM_ID = "r412d237980e3167577d7aece10f7aedb"
RIGHT_HAND_ID = "rcd72e2daf71f064c29aa45d4eeceeca9"   # ← 跑前必填

# ─────────────────────────────────────────────────────────────────────
#  左/右臂 base_link → 世界系 的 4×4 变换
# ─────────────────────────────────────────────────────────────────────
# **必填**(2026-08-28 修复):之前的版本把 pixel_to_base 的输出(世界 XYZ)
# 直接喂 arm.move_to() —— 但 arm.move_to() 用的是「臂自己的 base_link」系,
# 二者差一个刚体变换,不补就会在错误原点上求解 IK,触发 out_of_workspace。
#
# 默认值 None:留空时会在 __init__.run() 打印 warning,并 fallback 到单位矩阵
# (即「世界系 ≈ 臂 base_link」,治不好但不会崩)。正确做法:
#
#   1. 仿真里把臂抬到任意已知姿态(比如 home)
#   2. `ros2 topic echo /gazebo/model_states --once`
#      或 `ros2 service call /gazebo/get_model_state ... gazebo_msgs/GetModelState`
#      拿到 arm_id 对应 SDF model 的世界 pose(若 link 不是 model 的根就再 lookup_transform)
#   3. 把 (xyz, rpy) 填到下面 / 跑 world_pose_to_T() 算 4×4 贴回来
#
# 也可写一个一次性脚本 calibrate_arm_base.py:
#   - 控臂走 3 个显著姿态,读 arm.get_pose() 得 (x_arm, y_arm, z_arm) in base_link
#   - 同步读 gazebo model_state 得 (x_world, y_world, z_world) in world
#   - 算 T_world→base(由 2 组对应点 PnP 或直接 4×4)
# 首次跑前建议先看 README.md 新增的「arm base_link 世界位姿」章节。
LEFT_ARM_TO_WORLD_T: np.ndarray | None = None
RIGHT_ARM_TO_WORLD_T: np.ndarray | None = None

# 用哪只臂去抓。可选 "left" | "right"。
#   - "left"  → 沿用原配置 (LEFT_ARM_ID + LEFT_HAND_ID + LinkerHandO6Left)
#   - "right" → (RIGHT_ARM_ID + RIGHT_HAND_ID + LinkerHandO6Right)
# 修正(2026-08-28):head_rgb 反投影出的 XYZ 是**世界系**(由 gt.json GT 标定得出),
# 不是底盘 base_link,也不是臂 base_link。要喂 arm.move_to() 必须先经
# `selected_arm_to_world_T() → inverse()` 转成所选臂的 base_link。
ARM_TO_USE = "right"


# ─────────────────────────────────────────────────────────────────────
#  预备姿态(prepare)
# ─────────────────────────────────────────────────────────────────────
# 修复(2026-08-28):之前 PREPARE_POSES 是硬编码的 XYZ 占位值,实测 -0.15/-0.15/0.28
# 直接 out_of_workspace(臂 base_link 系不在那个位置)。现在改为:
#   1. PREPARE_JOINT_POSES — 关节角预备(直接定姿态,不靠 pose_check 凑)。
#      单位 rad,7 个关节角(LinkerArmA7 是 7-DoF)。空列表 = 跳过关节预备。
#   2. PREPARE_POSES — XYZ 预备(arm base_link 系下的米),仅在关节角为空时启用。
#      空列表 = 跳过 XYZ 预备(交给 motion.prepare_safe() 做基于实读的安全增量)。
#      填值前必须先跑 probe_workspace.py 确认可达范围,否则还是会 out_of_workspace。
#
# 关节角参考 arm_hand_demo 已验证的左臂三段前伸:
#   arm.move_joints([0, -3.14/2, 0, 0, 0, 0, 0])         ← 中间
#   arm.move_joints([-3.14/2, -3.14/2, 0, 0, 0, 0, 0])   ← 中间
#   arm.move_joints([-3.14/2, -3.14/2, -3.14/2, 0, 0, 0, 0]) ← 完全前伸
# arm_hand_demo 用左臂;右臂关节角可能镜像 —— 如果臂跑反方向就把 J1 符号反一下。
# 右臂工作空间是臂 base_link 系下(左/右臂的 base_link 位置不同),所以关节角
# 可能需要重新标定,先用 0 列表,跑 `python -m agents.nut_picker.probe_workspace`
# 看可达范围后再填。

# 关节角预备姿态(优先于 XYZ 预备)
PREPARE_JOINT_POSES: list = [
    # ([0.0, -3.14159/2, 0.0, 0.0, 0.0, 0.0, 0.0], "侧平举"),
    # ([-3.14159/2, -3.14159/2, -3.14159/2, 0.0, 0.0, 0.0, 0.0], "前平举"),
]

# XYZ 预备姿态(仅当 PREPARE_JOINT_POSES 为空时启用)
# 空列表 → motion 用 arm.get_pose() 实读当前末端,在 arm base_link 系下做小幅安全增量
PREPARE_POSES: list = [
    # (-0.15, -0.05, 0.30, "侧平举"),
    # (-0.15, -0.15, 0.28, "前平举"),
]


def selected_arm_ids() -> tuple[str, str]:
    """根据 ARM_TO_USE 返回 (arm_id, hand_id)。"""
    if ARM_TO_USE == "right":
        return RIGHT_ARM_ID, RIGHT_HAND_ID
    if ARM_TO_USE == "left":
        return LEFT_ARM_ID, LEFT_HAND_ID
    raise ValueError(
        f"ARM_TO_USE 必须 'left' 或 'right',得到 {ARM_TO_USE!r}"
    )


def is_right_arm() -> bool:
    return ARM_TO_USE == "right"


def selected_arm_to_world_T() -> np.ndarray:
    """根据 ARM_TO_USE 返回所选臂的 `T_arm_base → world` 4×4 矩阵。

    若对应 *_TO_WORLD_T 还没填(None),返回单位矩阵并由调用方负责打 warning。
    业务里要算「世界 → 臂 base」时取 inverse。
    """
    T = RIGHT_ARM_TO_WORLD_T if is_right_arm() else LEFT_ARM_TO_WORLD_T
    if T is None:
        # fallback:身份(单位矩阵),即「世界系 ≈ 臂 base_link」—— 通常是错的。
        return np.eye(4, dtype=np.float64)
    return T


def world_pose_to_T(xyz: tuple[float, float, float],
                    rpy: tuple[float, float, float]) -> np.ndarray:
    """(xyz, rpy) → 4×4 齐次变换矩阵(欧拉约定:Rx @ Ry @ Rz,内旋 XYZ)。

    给 LEFT/RIGHT_ARM_TO_WORLD_T 填值时用的 helper。
    不依赖 scipy(本环境不一定装),用纯 numpy 手写 Rx/Ry/Rz。
    """
    roll, pitch, yaw = rpy
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    Rm = Rx @ Ry @ Rz
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rm
    T[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return T


# sim: 用平台仿真;real: 真机;切换只需改下面两个值
ARM_MODE = "sim"
HAND_MODE = "sim"


# ══════════════════════════════════════════════════════════════════════
#  运动 (高度/姿态/抓取力)
# ══════════════════════════════════════════════════════════════════════
# 注意:这三个常量都是「相对 depth 反投影出的 Z 的偏移」,不是绝对高度。
# motion.pick/place 会把传入的 depth-Z 加上这些偏移:
#   approach_z = depth_z + APPROACH_HEIGHT_M   # 抓/放前的安全抬升
#   grasp_z    = depth_z + GRASP_HEIGHT_M      # 抓螺母:略高于 nut 表面
#   place_z    = depth_z + PLACE_HEIGHT_M      # 放螺母:略高于 cell 底面
#
# 2026-08-20 raw depth 标定后,nut Z ≈ 0.28m(原 PNG 路径 0.17m 是凑出来的)。
# APPROACH_HEIGHT_M=0.15 会让 approach Z=0.43,超出 LinkerArmA7 工作空间,
# 报 out_of_workspace。先降到 0.05 让 approach Z=0.33 落在工作空间边界,
# 但实际 nut Z 跑到 0.28-0.29m,approach Z=0.33-0.34 还是超工作空间
# (2026-08-21 实测 3 个螺母 pick 全部 out_of_workspace)。
# 再降到 0.02 → approach Z=0.30-0.31,应能进工作空间。
APPROACH_HEIGHT_M = 0.0     # 2026-08-21 实测:depth Z ≈ 0.28m,工作空间上限 ~0.28-0.29
                            # → APPROACH/GRASP/PLACE 全 0(没有安全缓冲,见底直接抓)
GRASP_HEIGHT_M    = 0.0
PLACE_HEIGHT_M    = 0.0

# 抓取姿态:默认俯视(roll=0, pitch=π, yaw=0)
GRIPPER_ROLL  = 0.0
GRIPPER_PITCH = math.pi
GRIPPER_YAW   = 0.0

# LinkerHandO6Left:11 个电机,5 指 + 拇指旋转。grasp_force 用 5 指全收。
GRASP_FORCE   = 60          # 0~100,首次跑根据螺母重量调
GRASP_FINGERS = [0, 1, 2, 3, 4]

# 每个 move_to 失败后重试次数
MOTION_RETRIES = 2


# ══════════════════════════════════════════════════════════════════════
#  检测 (OpenCV 规则识别)
# ══════════════════════════════════════════════════════════════════════
# 螺母是深灰色(场景中实测 HSV ≈ (0, 0, 59)),框边是黑色(V=41)。
# V 阈值上限用来排除桌子/箱体亮区,下限全开(黑/灰 S=0 H 无意义)。
NUT_HSV_LOW  = (0,   0,   0)
NUT_HSV_HIGH = (179, 255, 120)

# 螺母检测:先找框,再在框内(扣掉边框厚度)找螺母。
# FRAME_INNER_PADDING 是从框 bbox 内缩的像素数,需 >= 框边厚度。
# 场景里框边约 30-40 像素,所以 padding 35 留点余量。
FRAME_INNER_PADDING = 35

# 螺母面积下限(像素²),小于它的当噪点
MIN_NUT_AREA_PX = 500
# 螺母 bbox 长宽比上限,>该值认为是残留框边(细长)
NUT_MAX_ASPECT = 3.0

# 螺母个数(场景有 3 个:大/中/小)
NUT_COUNT = 3

# 黑色框(螺母所在的方形容器):找最大的 4 顶点凸四边形
MIN_FRAME_AREA_PX = 5000

# 箱子是浅蓝色(场景中实测 HSV ≈ (109, 214, 255),RGB = (41, 116, 255))。
# H 收窄到蓝青区,S/V 放宽。
BOX_HSV_LOW  = (100,  30, 100)
BOX_HSV_HIGH = (130, 255, 255)

# 箱子轮廓最小面积(像素²)
MIN_BOX_AREA_PX = 5000


# ══════════════════════════════════════════════════════════════════════
#  几何 (像素→base 坐标)
# ══════════════════════════════════════════════════════════════════════
# 相机内参 + head→base 4×4 来自 calibrate.py 标定结果
# (用 4 个 GT 点(3 螺母 + 箱)+ saved head_depth.png + saved head_rgb.png)。
#
# 精度(nut 误差):最大 87mm,平均 57mm。
# cell 误差:cell0 6mm,cell1/2 因箱 yaw=1.57 不在 GT 中心而大(用户说忽略 yaw)。
#
# ─────────────────────────────────────────────────────────────────────
#  2026-08-21 双模式对照(agents/position_validation/validate_scene_intrinsics.py)
# ─────────────────────────────────────────────────────────────────────
# 场景给的 intrinsics(假设方像素 fx=fy=554.3)替换本 K 后:
#
#   Mode A (scene K + calibrated T):  mean=80.7mm  ← 退化 17mm
#   Mode B (scene K + scene T):       mean=973.9mm ← obzg_33≠base_link
#   Mode R (calibrated K + T,本文件): mean=63.0mm  ← ★ 当前最优
#
# 结论:calibrated 非方像素 K (fx=657, fy=862) 比「h_fov 推方像素 K」更准。
# 本文件的 K + T 就是 Mode R,验证已通过。
#
# 同时由 scene T_cam_obzg + calibrated T_cam_base 反推出 obzg_33 → base_link:
#   position = [-0.8349, -0.1037, +0.8945]
#   RPY(deg) = [-124.52, +32.23, -39.98]
# → obzg_33 不是 base_link(在 base_link 左前上方 89cm,带显著旋转)。
#
# 重新标定流程(后续场景/相机换了都重做一次):
#   1. 平台侧跑 camera_demo,带环境变量保存 raw depth:
#        SAVE_DEPTH_NPY=1 python main.py camera_demo
#      → 产物: camera_frames/head_depth_raw.npy(float32, 米数)
#   2. 平台 API 拿到 4+ 个 GT(世界坐标)
#   3. 写 gt.json(name + xyz + rgb_uv),跑:
#        python -m agents.nut_picker.calibrate \
#          --gt-json gt.json --depth-raw-path camera_frames/head_depth_raw.npy \
#          --print-config
#      → 打印新的 K + T,贴回本文件。

HEAD_CAMERA_INTRINSICS = {
    "fx": 656.84,    # 标定得出(raw depth 路径,2026-08-20) → Mode R 验证最优
    "fy": 862.11,    # 标定得出(raw depth 路径,2026-08-20) → 非方像素,scene K 方像素假设反而退化
    "cx": 320.00,    # depth 宽度 640 的一半(主点近似在中心)
    "cy": 180.00,    # depth 高度 360 的一半
}

HEAD_TO_BASE_T = np.array([
    [ 0.2380546,  -0.70082673,  0.67243729, -0.81146391],
    [-0.97085648, -0.1519524,   0.18533259, -0.15560256],
    [-0.02770757, -0.69695937, -0.71657514,  0.88222458],
    [ 0.0,         0.0,         0.0,         1.0],
], dtype=np.float64)

# 深度图无效或缺失时,假设螺母/格子离桌面这么高(米)。
TABLE_Z_FALLBACK_M = 0.02


# ══════════════════════════════════════════════════════════════════════
#  环境变量控制
# ══════════════════════════════════════════════════════════════════════
# NUT_PICKER_DRY_RUN=1: 只检测 + 打印动作序列,不实际驱动机械臂(用于静态调参)
DRY_RUN = os.getenv("NUT_PICKER_DRY_RUN", "0") == "1"
# NUT_PICKER_SAVE_OVERLAY=0: 不保存带标注的可视化 PNG
SAVE_OVERLAY = os.getenv("NUT_PICKER_SAVE_OVERLAY", "1") == "1"
OVERLAY_DIR = "camera_frames"