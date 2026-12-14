# Dataset Labeler（DS-Labeler）

面向 DiffSinger 数据集的标注工具：**TextGrid 音素层（texts / words / phones）+ 音高（MIDI 音符）**一体化标注。

读入 `wav/` + `TextGrid/` 或 `transcriptions.csv` + `wavs/`，修正歌词、音素边界和音符，可导出普通 CSV、音高训练 CSV、TextGrid 或 `.ds`。

## 功能

- **自动推理**：RMVPE 在 CPU 上提取 F0，GAME 生成音符（Windows 优先用 DirectML GPU），R3MOE 提取口型曲线
- **句子列表**默认勾选「采用」和「用于音高」。取消「采用」会同时取消「用于音高」，之后可单独勾回。右键表头可显示五项诊断指标，单击表头可排序。「上一个」「下一个」按当前排序和筛选结果切句。
- **音素搜索**：多音素任一命中；`[z ai]` 按顺序连续匹配；命中时段在面板常亮
- **精细编辑**：音素、words / texts、音符均可编辑；层间边界向上联动；切分音符自动对齐音高；全程撤销 / 重做
- **两类工程**：标准 TextGrid 工程，与只有 `transcriptions.csv` + 音频的翻新工程

## 基础编辑操作

- **播放**时单击时间区域会暂停并定位。双击波形、口型、频谱、钢琴窗空白处或 `ph_num` 行，从点击处播放到视窗右端。按 `空格` 从定位点播放或停止。右键单击频谱、口型或钢琴窗空白处可试听音素。
- **层信息栏**从上到下是 `words`、`ph_num`、`phones`，标准工程最上方还有 `texts`。直接拖动音素边界，和它对齐的词及音符边界会跟随。
- **连续改名**用鼠标双击词或音素原位输入，按 `Tab` 保存并转到下一项，`Shift+Tab` 回到上一项，`Enter` 确认，`Esc` 取消。选中条目后也可用 `Ctrl+R` 改名、`Ctrl+D` 复制、`Delete` 删除。
- **音素标签**可在波形、口型、频谱和钢琴窗顶部单击，也可在钢琴窗音符下方的小波形上单击，直接打开 `phones` 行的输入框。右键单击 `words` 或 `phones` 行的条目可选「删除」。
- **切分词或音素**时，按住 `Ctrl` 单击词层虚线或音素，立即切开并选中左侧名称。按住 `Alt` 则编辑右侧。直接输入新名称，按 `Esc` 保留切分并取消改名。
- **停顿与换气**可在 `phones` 行右键单击 SP 或 AP 互换，或在点击处切成 `SP | AP`、`AP | SP`。词和音符分组同步调整。
- **批量替换音素**在「工具」菜单中。用空格分隔连续音素，如将 `sh en` 换成 `s en`。两边音素数须相同。可选当前句或整个工程，仅当前句可撤销。
- **音符分组**中，每个 `ph_num` 块覆盖一个非连音音符及其后续连音。拖动边界新增一组，`Ctrl+拖动` 调整相邻两组。两种方式都可将一组拖到零，自动删组并把音素并入邻组。
- **钢琴卷帘**中选中音符后按 `Tab` 或 `Shift+Tab` 切换到下一个或上一个音符，跳过休止符，播放头停在音符起点。双击音符切分，拖动音符改音高，拖动边界改时长。视窗按需平滑上下滚动，给当前音符上下各留两行。
- **重跑 GAME** 在钢琴卷帘右下角。`ph_num` 改变后（包括增删音素引起的变化）及推理期间，钢琴卷帘锁定。重跑成功后恢复，失败可重试。
- **导出 CSV** 按「采用」列生成 `transcriptions-export.csv`，**导出音高训练 CSV** 按「用于音高」列生成 `transcriptions-pitch.csv`。
- **TextGrid 和 .ds** 均可在「工程」菜单另存当前句，或批量导出全部句子。两列复选框只影响 CSV。
- **视图**用滚轮左右滚动，`Shift+滚轮` 在钢琴卷帘上下滚动，在其他面板仍左右滚动。`Ctrl+滚轮` 缩放时间轴，中键平移，`Z` 适配全曲。`Alt+滚轮` 在对应面板调整波形大小、频谱亮度或钢琴卷帘行高。波形和频谱可分别点击右下角的「还原」。
- **撤销 / 重做**：`Ctrl+Z` / `Ctrl+Y`

## 快速开始

### Windows 单文件版

把 `DS-Labeler.exe` 和 `models/` 放在同一个可写目录，双击 EXE 即可，无需安装 Python。模型的目录结构见下表。更新时只需替换 EXE，保留同目录的模型和 `app_settings.json`。如果旧版在软件目录里建过 `refurbish/`，请一并保留，打开其中的 `*.refurbish.json` 即可继续旧工程。

按 `Ctrl+O` 直接打开 `transcriptions.csv`，也可以把它拖到 EXE 上。首次打开时选择主语言。标注自动保存到源 CSV 同目录的 `refurbish/`，移动数据集时请连同这个文件夹一起移动。

四种语言的词典已内置。要自定义某一张表，把对应的 txt 放到 EXE 旁的 `assets/dictionaries/<语言>/`，同名文件会覆盖内置表。

### 从源码运行

需要 **Python ≥ 3.10**（已在 3.12 上验证）。

```bash
pip install -r requirements.txt
```

| 依赖 | 用途 |
|---|---|
| `PySide6-Essentials` | 界面（Qt6；只要 Essentials） |
| `textgrid` | 读取 Praat TextGrid 标注 |
| `numpy` | 数值计算、STFT 和 mel 频谱 |
| `PyYAML` | 读取音素类型表 |
| `soundfile` / `sounddevice` | 音频读写与播放 |
| `soxr` | 音频重采样 |
| `onnxruntime-directml` | RMVPE / GAME / R3MOE 推理。GAME 可在 Windows 上使用 DX12 显卡。纯 CPU 环境换成 `onnxruntime`，其余不变 |

> `onnxruntime` 必须在任何 Qt 绑定**之前**导入，否则会因 VC 运行时冲突报「DLL 初始化例程失败」。入口 `app/main.py` 已内置守卫，请勿打乱导入顺序。

双击 `run.bat` 启动（依次解析环境变量 `DSLABELER_PY`、同目录 `python_path.txt`、`PATH` 上的 `python`）。

### 从源码构建 Windows x64 单文件版

本机验证环境为 Python 3.12 x64、VS 2022 C++ Build Tools 和 Windows SDK。在项目根目录运行以下命令。

```bat
python -m venv build\venv
build\venv\Scripts\python.exe -m pip install -r requirements-build.txt
build.bat
```

首次构建时按 Nuitka 提示下载依赖检测工具。后续可直接运行 `build.bat`，它只更新 `dist/DS-Labeler.exe`，不会复制或覆盖模型。首次使用时将模型按下表放在 `dist/models/`。

`requirements-build.txt` 包含运行依赖，并固定 Nuitka、Zstandard 和 DirectML 运行时版本。该版本的 ONNX Runtime 已在 Python 扩展中包含推理引擎，因此脚本省略独立的 `onnxruntime.dll`。Nuitka 会提示该文件缺失，升级运行时后请重新验证。

在命令提示符中运行 `start /wait "" dist\DS-Labeler.exe --self-test` 可用合成音检查词典、频谱、RMVPE、GAME 以及已安装的 R3MOE。成功时结果写入 `dist/.dsl/self-test.log`，异常见 `dist/.dsl/run.log`。

## 模型下载

权重**不随源码分发**，下载后按下列路径放置即可：

| 文件 | 放置位置 | 下载 |
|---|---|---|
| `rmvpe.onnx`（约 362 MB） | `models/rmvpe/rmvpe.onnx` | [RVC 项目的 RMVPE ONNX 导出](https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.onnx) |
| `GAME-1.0.3-medium-onnx/`（约 190 MB） | `models/GAME-ONNX/` | [GAME release v1.0.3](https://github.com/openvpi/GAME/releases/tag/v1.0.3) |
| `opec.onnx`（约 40 MB，可选） | `models/r3moe/opec.onnx` | [R3MOE](https://github.com/KakaruHayate/R3MOE)，需按上游 `export_onnx.py` 自行导出 |

RMVPE 自动识别上表的 [RVC 导出](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/blob/main/infer/rmvpe.py)（128 维 log-mel 输入），也支持直接输入 `waveform` 和 `threshold`、输出 `f0` 和 `uv` 的版本。

`GAME-1.0.3-medium-onnx/` 下应有 `encoder.onnx`、`segmenter.onnx`、`estimator.onnx`、`dur2bd.onnx`、`bd2dur.onnx`、`config.json`。
也可将这些文件直接放入 `models/GAME-ONNX/`。旧版 `engine/GAME-ONNX/` 路径仍然可用。
缺少 GAME 时仍能显示 RMVPE 提取的 F0。口型权重缺失只影响口型面板。

## 目录结构

```
DS-Labeler/
├── run.bat                 # 启动脚本
├── build.bat               # Nuitka 单文件构建脚本
├── requirements.txt        # 运行依赖
├── requirements-build.txt  # Windows 构建依赖（含运行依赖）
├── app/                    # 软件代码
│   ├── main.py             #   入口（环境引导 + 导入顺序守卫 + 崩溃日志）
│   ├── core/               #   数据模型与算法
│   │   ├── project.py      #     工程（文件夹级，project.json；含翻新工程）
│   │   ├── textgrid_io.py  #     TextGrid 读写（自写 Praat 写出器）
│   │   ├── sentence.py     #     单句工作数据（<工作目录>/<句名>.json）
│   │   ├── csv_io.py       #     读取源 transcriptions.csv，导出新 CSV
│   │   ├── storage.py      #     工程和句子的安全写入、备份与恢复
│   │   ├── recording.py    #     校验 F0、口型和频谱缓存对应的 WAV 版本
│   │   ├── notes.py        #     音符模型（MIDI 保留音分）
│   │   ├── phonemes.py     #     多语言元辅分类 + ph_num
│   │   ├── spectrogram.py  #     mel 频谱（整段缓存 + 配色）
│   │   ├── curve.py        #     口型（开口度）曲线：R3MOE ONNX 推理 + 缓存读写
│   │   ├── pitch.py        #     传统音高判定（F0 曲线查表 / YIN），供切分对齐
│   │   ├── edit.py         #     编辑操作 + 层间联动 + 标签计算
│   │   ├── undo.py         #     命令栈（命令式 / 快照式）
│   │   ├── export.py       #     校验并导出 CSV 和 .ds
│   │   └── paths.py        #     资源路径单一事实源
│   ├── ui/
│   │   ├── theme.py        #     深色主题
│   │   ├── main_window.py  #     主窗口（菜单 / 句子列表与音素搜索 / 层信息栏 / 自动保存）
│   │   ├── views.py        #     波形 / 频谱 / 钢琴卷帘 / 口型四视图 + 交互
│   │   ├── settings_dialog.py #  统一设置面板（语言 / 频谱 / 波形 / 面板 / 配色）
│   │   ├── worker.py       #     后台推理线程（RMVPE + GAME + 口型）
│   │   └── audio.py        #     音频播放（从定位点播放、音素试听、琴键试听）
│   └── engine/
│       ├── onnx_util.py    #     ONNX 会话（DirectML 优先 / CPU 回退）
│       ├── f0.py           #     RMVPE F0 提取 + F0 缓存
│       └── game.py         #     GAME 音符生成（压缩时间轴映射）
├── models/rmvpe/           # RMVPE 权重（自备，见「模型下载」）
├── models/r3moe/           # R3MOE 口型权重（自备，见「模型下载」）
├── models/GAME-ONNX/       # GAME ONNX 模型（自备，见「模型下载」）
└── assets/dictionaries/    # 内置音素词典（可直接编辑，见使用手册）
```

## 工程类型

由目录结构自动判定：

| 类型 | 数据目录 | 工程文件 |
|---|---|---|
| 标准工程 | `wav/` + `TextGrid/` | `<数据目录>/project.json` |
| 翻新工程 | `transcriptions.csv` + `wavs/`、`wav/` 或同目录 WAV | `<CSV 所在目录>/refurbish/<名>.refurbish.json` |

翻新工程的编辑、缓存和日志都在 `refurbish/cache/<工程名>/` 下。六种导出操作默认选择源 CSV 所在目录，标准工程默认选择工程根目录。自动保存不改写源 CSV、TextGrid 或音频。

切句时，标注和音频先加载，频谱在后台计算并写入工作目录的 `spectrum/`。频谱窗打开时，还会预先缓存列表里的下一句。切回已缓存的句子可直接读取频谱。录音或计算参数变化后会自动重算。

有改动时，程序约每 5 秒合并保存一次。自动保存使用后台线程，写盘期间可以继续编辑和播放。拖动时只预览，松手后才提交。按 `Ctrl+S`、切句或关闭窗口时会等最新修改写完。写入失败会在状态栏提示并自动重试。详见[工程保存与恢复](docs/manual.md#保存与恢复)。

## 文档

- [使用手册](docs/manual.md)：工程类型、完整编辑操作、搜索 / 排序、导出、音符标签规则、音素词典

## 第三方组件与致谢

| 组件 | 用途 | 许可 |
|---|---|---|
| [GAME](https://github.com/openvpi/GAME)（openvpi） | 音符自动生成 | 代码开源；附带的 ONNX 模型为 **CC BY-NC-SA 4.0（非商业）** |
| [RMVPE](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) | F0 提取 | 见上游 |
| [R3MOE](https://github.com/KakaruHayate/R3MOE) | 口型（开口度）曲线 | 代码 **MPL-2.0**；权重需自行导出，不随源码分发 |
| [DiffSinger](https://github.com/openvpi/DiffSinger) / [MakeDiffSinger](https://github.com/openvpi/MakeDiffSinger) | 数据格式与流水线约定 | 见各自仓库 |
| [Qt for Python (PySide6)](https://doc.qt.io/qtforpython/) | 界面框架 | LGPLv3 |
| numpy / soxr / soundfile / sounddevice / onnxruntime / PyYAML | 数值、音频、推理、词典 | 见 [CREDITS.md](CREDITS.md) |

**设计参考**：[VLabeler](https://github.com/sdercolin/vlabeler)（sdercolin，Apache-2.0）——界面布局与交互设计参考了它的部分方案；本软件是独立的 Python + Qt 实现，未复制其代码。

完整归属与许可全文见 [CREDITS.md](CREDITS.md)。

## 许可

本仓库源码采用 **Apache License 2.0**，版权归 **Aotianlinglong** 所有（见 [LICENSE](LICENSE) / [NOTICE](NOTICE)）。
GAME 的 ONNX 模型为 **CC BY-NC-SA 4.0（非商业）**，独立于本仓库许可。

## 反馈

Bug 与功能建议请提交到 [Issues](https://github.com/Aotianlinglong/DS-Labeler/issues)，附版本号、系统与复现步骤。
