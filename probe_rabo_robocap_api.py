"""临时探测脚本: 列出 rabo_robocap 全部公开 API, 看是否有 set_joint / forward_kinematics。

不需要仿真启动, 只需要 SDK 模块被 import(可能 init rclpy 等)。

用法:
    python probe_rabo_robocap_api.py
"""

import inspect

import rabo_robocap


def _walk(cls, indent=2):
    print(f"\n{cls.__module__}.{cls.__name__} 方法签名:")
    print("-" * 70)
    for name in sorted(dir(cls)):
        if name.startswith("_"):
            continue
        obj = getattr(cls, name)
        if not callable(obj):
            continue
        try:
            sig = str(inspect.signature(obj))
        except (ValueError, TypeError):
            sig = "(...)"
        doc = inspect.getdoc(obj)
        first = doc.split("\n")[0].strip() if doc else ""
        print(f"  {' ' * indent}{name}{sig}")
        if first:
            print(f"  {' ' * indent}    {first[:90]}")


print("=" * 70)
print("rabo_robocap 模块顶层符号 (排除 _ 开头):")
print("=" * 70)
for name in sorted(dir(rabo_robocap)):
    if name.startswith("_"):
        continue
    obj = getattr(rabo_robocap, name)
    kind = (
        "class" if inspect.isclass(obj) else
        "func" if callable(obj) else
        "data"
    )
    print(f"  {name:35s} ({kind})")

# 关注这些类(已知 nut_picker 用过的)
for cls_name in ("LinkerArmA7", "LinkerHandO6Left", "LinkerHandO6Right"):
    cls = getattr(rabo_robocap, cls_name, None)
    if cls is None:
        print(f"\n!!! {cls_name} 不存在 in rabo_robocap")
        continue
    _walk(cls)