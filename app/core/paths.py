# -*- coding: utf-8 -*-
"""工程内资源路径（模型、词典、GAME 引擎）—— 单一事实源。"""
from __future__ import annotations

import os
import pathlib
import sys

# 单文件运行时，只有内置资源位于临时解包目录。模型和用户数据留在 EXE 旁。
APP_DIR = pathlib.Path(__file__).resolve().parents[1]
if "__compiled__" in globals():
    ROOT = pathlib.Path(sys.argv[0]).resolve().parent
    ASSETS_DIR = APP_DIR / "assets"
else:
    ROOT = APP_DIR.parent
    ASSETS_DIR = ROOT / "assets"
ENGINE_DIR = ROOT / "engine"
MODELS_DIR = ROOT / "models"

# 软件级设置（跨工程共用，放软件文件夹根目录）：
# 界面设置（ProjectSettings：波形 / PIT / 配色 / 面板顺序 / 频谱参数）+ 面板布局记忆
# 默认落软件根目录；可用环境变量 DSL_APP_SETTINGS 改到别处（回归测试隔离用）。
APP_SETTINGS_FILE = pathlib.Path(
    os.environ.get("DSL_APP_SETTINGS") or (ROOT / "app_settings.json"))

# 翻新工程（旧数据集，csv + wavs）的**私有存储根**：工程文件与 F0 缓存都落这里，
# 绝不往数据目录里写任何东西（那是上游流水线的领地）。
# 默认落软件根目录 `refurbish/`；可用环境变量 DSL_REFURBISH_HOME 改到别处（回归测试隔离用）。
REFURBISH_DIR = pathlib.Path(
    os.environ.get("DSL_REFURBISH_HOME") or (ROOT / "refurbish"))

# 推理模型
RMVPE_MODEL = MODELS_DIR / "rmvpe" / "rmvpe.onnx"
# 优先使用 models，兼容原 engine 目录和上游压缩包的版本子目录。
GAME_MODEL_DIR = next(
    (folder for base in (MODELS_DIR / "GAME-ONNX", ENGINE_DIR / "GAME-ONNX")
     for folder in (base / "GAME-1.0.3-medium-onnx", base)
     if (folder / "config.json").is_file()),
    MODELS_DIR / "GAME-ONNX",
)
# 口型（开口度）提取：R3MOE 的 ONNX 导出（自备，见 README/CREDITS）。
# 上游：https://github.com/KakaruHayate/R3MOE（MPL-2.0）。本仓库不打包权重。
MOUTH_MODEL = MODELS_DIR / "r3moe" / "opec.onnx"

# 内置元辅词典
DICT_DIR = ASSETS_DIR / "dictionaries"


def lang_dict(lang: str) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    """某语言内置词典的 (元音, 辅音, 流音) txt 路径（文件可能不存在 = 该表为空）。

    **四个语言（zh / ja / en / yue）的元辅表与英文流音都在这里**，是音素分类的
    唯一事实源；用户可直接编辑 / 增删这些 txt（见 README「音素词典」一节）。
    """
    def table(name: str) -> pathlib.Path:
        override = ROOT / "assets" / "dictionaries" / lang / name
        return override if override.is_file() else DICT_DIR / lang / name

    return table("vowels.txt"), table("consonants.txt"), table("liquids.txt")
