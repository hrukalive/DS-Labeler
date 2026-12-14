# -*- coding: utf-8 -*-
"""
主窗口：
  菜单栏（工程：新建/打开/最近/保存/导出 ＋ 编辑 ＋ 工具 ＋ 视图 ＋ 设置 ＋ 帮助）
  （工具栏已整条去掉：撤销重做在编辑菜单、推理与批量替换在工具菜单、配色在视图→频谱配色）
  + 顶部层信息栏：显示当前句、时长、选中音素/音符的详细信息
  + 左侧句子列表 │ 右侧多面板 QSplitter（波形 / 钢琴卷帘 / 口型 / mel 频谱，均可拖拽调整）
"""
from __future__ import annotations

import copy
import datetime
import pathlib
from dataclasses import replace
from time import monotonic

from PySide6.QtCore import Qt, QThread, QTimer, QSettings, QPointF, QRectF, QSize
from PySide6.QtGui import (QAction, QActionGroup, QColor, QIcon, QKeySequence, QPainter,
                           QPen, QPixmap, QShortcut)
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QHBoxLayout,
    QFileDialog, QMessageBox, QInputDialog, QSplitter, QProgressBar, QLabel,
    QLineEdit, QHeaderView, QAbstractItemView, QMenu, QToolButton, QPushButton, QGridLayout, QDialog,
    QComboBox, QDialogButtonBox, QFormLayout, QStyle, QStyledItemDelegate, QStyleOptionViewItem,
)

import ui.theme as th

from core.csv_io import write_csv
from core.curve import FPS as CURVE_FPS
from core.edit import EditModel, group_intervals, note_labels, sync_word_marks
from core.export import ExportValidationError, export_ds, valid_clip_name
from core.paths import APP_SETTINGS_FILE, MOUTH_MODEL, lang_dict
from core.phonemes import LANGS
from core.project import (
    DEFAULT_COLORS, KIND_REFURBISH, PANE_KEYS, PROJECT_FILE, REFURBISH_SUFFIX, Project,
    detect_kind, find_refurbish_project, load_app_settings, save_app_settings,
)
from core.sentence import SentenceData
from core.storage import DamagedFile
from core.spectrogram import CMAP_LABELS, CMAPS, DEFAULT_CMAP, SpecData
from core.textgrid_io import parse_textgrid, write_edited_textgrid
from ui.audio import AudioEngine
from ui.settings_dialog import SettingsDialog
from ui.views import CurveCanvas, SpectroRollView, TierBar, ViewState, WaveformView
from ui.worker import (InferenceWorker, MouthCurveWorker, SentenceLoader, SpectrumWorker,
                       inference_ready, read_curve, read_f0, read_work, sentence_data)

BUILD = "2026.12.14-r54"    # 版本指纹（启动日志可见；改动未生效时先核对这个）

RECENT_MAX = 12
AUTOSAVE_MS = 5000
DEBOUNCE_MS = 250

# 面板显隐：面板 key → 软件级设置字段 / 界面标题（「显示」菜单与 设置→「面板」页共用）
_PANEL_ATTR = {"wave": "wave_panel", "roll": "roll_panel",
               "curve": "curve_panel", "spec": "spec_panel"}
_PANEL_TITLE = {"wave": "波形面板", "roll": "钢琴卷帘",
                "curve": "口型面板", "spec": "频谱窗"}

# 句子列表的列（资源管理器式「详细信息」视图）：
# 默认显示名称和两项导出选择，五个诊断指标可在表头右键勾选。
_LIST_COLS = (
    ("name", "名称"),
    ("excluded", "采用"),
    ("pitch_excluded", "用于音高"),
    ("confidence", "置信度"),
    ("determinacy", "确定性"),
    ("monotonicity", "单调性"),
    ("agreement", "一致性"),
    ("num_skipped_tokens", "跳过数"),
)
_ADOPT_COL, _PITCH_COL = 1, 2


class _SentenceHeader(QHeaderView):
    def sectionSizeFromContents(self, col):
        size = super().sectionSizeFromContents(col)
        # Qt 默认给每列都预留排序箭头，复选框列只在排序时留出这段宽度。
        if col in (_ADOPT_COL, _PITCH_COL) and col != self.sortIndicatorSection():
            size.setWidth(self.fontMetrics().horizontalAdvance(_LIST_COLS[col][1]) + 8)
        return size


class _CenteredCheckDelegate(QStyledItemDelegate):
    def _centered(self, option, index):
        opt = QStyleOptionViewItem(option)
        opt.rect = QStyle.alignedRect(opt.direction, Qt.AlignCenter, self.sizeHint(opt, index), opt.rect)
        return opt

    def paint(self, painter, option, index):
        option.widget.style().drawPrimitive(QStyle.PE_PanelItemViewItem, option, painter, option.widget)
        super().paint(painter, self._centered(option, index), index)

    def editorEvent(self, event, model, option, index):
        return super().editorEvent(event, model, self._centered(option, index), index)


def _panel_visibility(st) -> dict[str, bool]:
    """面板显隐（**软件级**设置：wave_panel / roll_panel / curve_panel / spec_panel）；
    无设置时全开。"""
    if st is None:
        return {k: True for k in _PANEL_ATTR}
    return {k: bool(getattr(st, attr, True)) for k, attr in _PANEL_ATTR.items()}


def _bare_phone(token: str) -> str:
    """音素名归一：小写、去掉语言前缀（`zh/a` → `a`）。"""
    return str(token).strip().lower().split("/", 1)[-1]


def _search_icon(color: str) -> QIcon:
    """放大镜图标（运行时绘制，不依赖主题或资源文件）。"""
    pm = QPixmap(18, 18)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    pen = QPen(QColor(color))
    pen.setWidth(2)
    pen.setCapStyle(Qt.RoundCap)
    p.setPen(pen)
    p.drawEllipse(QRectF(2.0, 2.0, 10.0, 10.0))
    p.drawLine(QPointF(11.5, 11.5), QPointF(16.0, 16.0))
    p.end()
    return QIcon(pm)


class _SaveWorker(QThread):
    """自动保存只接收快照。手动保存直接调用 run，沿用同一套写入顺序和错误处理。"""

    def __init__(self, project, data, revision, progress, full, preferences):
        super().__init__()
        self.project = project
        self.data = data
        self.revision = revision
        self.progress = progress
        self.full = full
        self.preferences = preferences
        self.sentence_saved = False
        self.error = None

    def run(self):
        project = self.project
        path = project.sidecar_file
        try:
            if self.data is not None:
                path = project.sentence_work_file(self.data.name)
                project.save_sentence(self.data)
                self.sentence_saved = True
                if self.data.name not in project.edited:
                    project.edited.add(self.data.name)
                    self.progress = True
            if not (self.full or self.progress):
                return
            path = project.project_file if self.full else project.sidecar_file
            if not project.dataset_dir.is_dir():
                raise FileNotFoundError(f"数据集目录不可用，未重新创建 {project.dataset_dir}")
            if self.full:
                project.save()
                if self.preferences:
                    path = APP_SETTINGS_FILE
                    save_app_settings(*self.preferences)
            else:
                project.save_progress()
        except Exception as error:
            self.error = error
            path = getattr(error, "filename", None) or path
            self.message = f"保存失败，文件为 {path}\n{error}"
            MainWindow._log_static(project, self.message)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("DS-Labeler")
        self.resize(1560, 940)

        self.project: Project | None = None
        self.audio = AudioEngine()
        self.state = ViewState(duration=10.0)
        self.editor: EditModel | None = None
        self.spec: SpecData | None = None
        self._samples = None                     # 当前句采样（改频谱设置时重算用）
        self._recording = None
        self._sr: int = 0
        self._load_worker: SentenceLoader | None = None
        self._pending_load: SentenceLoader | None = None
        self._spec_worker: SpectrumWorker | None = None
        self._pending_spec: SpectrumWorker | None = None
        self._curve: np.ndarray | None = None            # 当前句口型曲线（缓存/现算）
        self.mouth_worker: MouthCurveWorker | None = None  # 批量计算口型的后台线程
        self._sentences: list[str] = []
        self._items_by_name: dict[str, QTreeWidgetItem] = {}
        self._current: str = ""
        # 音素搜索：每句的音素序列缓存（工作文件优先，其次源 TextGrid / csv）；
        # 打开/切换工程时清空。只有点搜索（或 Enter）时才真正解析文件。
        self._phone_lists: dict[str, list[str]] = {}
        self._search_version = None
        # 句子列表排序（详细信息视图：点表头切换升降序）
        self._sort_key: str = "name"
        self._sort_desc: bool = False
        # 切换/重建句子列表期间屏蔽选中事件：Qt 在 list.clear()/addItem() 时会自动
        # 发出 itemSelectionChanged（带旧行号、旧选中项），若照它去 _load_sentence，
        # 就会拿**上一份工程的句名**去新工程里找 wav（报"文件不存在/加载失败"），
        # 还会把新工程侧车的 last_sentence 污染成旧句名。
        self._switching: bool = False
        self.worker: InferenceWorker | None = None
        self._game_pending: set[str] = set()
        self._initial_game = False
        self._classifier = None                  # PhonemeClassifier（语言设置/标签用）
        self._settings = QSettings("DS-Labeler", "DS-Labeler")
        # 软件级设置 / 布局记忆（存软件根目录 app_settings.json，跨工程共用）
        self._preferences_available = True
        try:
            self.app_settings, self.app_layout = load_app_settings(strict=True)
        except DamagedFile as error:
            try:
                self._preferences_available = self._recover(error)
                if not self._preferences_available:
                    raise error
                self.app_settings, self.app_layout = load_app_settings(strict=True)
            except (OSError, ValueError) as e:
                self._preferences_available = False
                QMessageBox.warning(self, "无法读取界面设置", f"{e}\n本次使用默认设置，并保留原文件。")
                self.app_settings, self.app_layout = load_app_settings()
        self._autosave_timer = QTimer(self)
        self._autosave_timer.setSingleShot(True)
        self._autosave_timer.setTimerType(Qt.PreciseTimer)
        self._autosave_timer.timeout.connect(self._autosave)
        self._save_deadline = 0
        self._autosave_due = False
        self._save_worker: _SaveWorker | None = None
        self._edit_revision = 0
        self._progress_dirty = False
        self._position_dirty = False
        self._project_dirty = False
        self._save_after_drag = False
        self._initial_after_drag = None
        self._save_warning = QLabel()
        self.statusBar().addPermanentWidget(self._save_warning)

        self._build_ui()
        self._build_menu()

        self._timer = QTimer(self)
        self._timer.setInterval(66)
        self._timer.timeout.connect(self._refresh_play_pos)

        # 软件级设置**无工程也生效**：启动即按 app_settings.json 挂面板 / 上色 / 波形参数
        self._sync_settings_from_project()
        self._apply_panes()
        self._apply_wave_metrics()
        self._apply_colors()
        self._apply_curve_options()
        self._apply_kind()             # 无工程时禁用导出
        self._restore_layout()

        # 空格 = 播放/停止（窗口级快捷键：不依赖面板焦点；
        # 只在视图 keyPressEvent 里处理时，焦点在句子列表按空格无反应）
        QShortcut(QKeySequence(Qt.Key_Space), self, activated=self._toggle_play)

        # 版本指纹：启动日志可见，用于确认实际运行的构建（排查"改了但没生效"）
        import ui.views as _views_mod
        print(f"[boot] build={BUILD}\n[boot] views={_views_mod.__file__}", flush=True)

        self.statusBar().showMessage(
            f"build {BUILD} ｜ 打开工程开始工作（Ctrl+O，或工程菜单 → 新建工程）")

    # ================= UI 构建 =================
    def _build_ui(self):
        central = QWidget()
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.main_split = main_split = QSplitter(Qt.Horizontal)   # 左列表 │ 右面板（尺寸进布局记忆）

        # 左：句子列表（顶部音素搜索；排序/添加项在表头，详细信息视图）
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.setSpacing(0)
        # 列表顶部一行：音素搜索框（左，占满）+ 搜索按钮（右）
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("搜索音素：空格分隔多个（任一命中）；[z ai] 搜连续序列")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setToolTip("空格分隔多个音素 = 满足任一即显示；[z ai] = 按顺序连续出现的序列。\n"
                                    "点搜索按钮或按 Enter 执行；命中的时段在右侧面板常亮。")
        self.search_edit.returnPressed.connect(self._run_search)
        # 点输入框右侧的叉（清空）要**立即撤销筛选**并恢复列表；
        # 输入过程中仍不逐键搜索（只在点按钮 / Enter 时执行）。
        self.search_edit.textChanged.connect(self._on_search_text_changed)
        top_row = QHBoxLayout()
        top_row.setContentsMargins(6, 6, 6, 4)
        top_row.setSpacing(6)
        top_row.addWidget(self.search_edit, 1)
        self.search_btn = QToolButton()
        self.search_btn.setIcon(_search_icon(th.TEXT_DIM))
        self.search_btn.setIconSize(QSize(16, 16))
        self.search_btn.setFixedSize(28, 28)
        self.search_btn.setToolTip("搜索音素（也可按 Enter）")
        self.search_btn.clicked.connect(self._run_search)
        top_row.addWidget(self.search_btn)
        lv.addLayout(top_row)
        # 句子列表 = 资源管理器式「详细信息」视图：
        #   表头点击排序（升降序切换）、右键勾选「添加项」。
        self.list = QTreeWidget()
        self.list.setHeader(_SentenceHeader(Qt.Horizontal, self.list))
        self.list.setColumnCount(len(_LIST_COLS))
        self.list.setHeaderLabels([t for _k, t in _LIST_COLS])
        self.list.setRootIsDecorated(False)
        self.list.setUniformRowHeights(True)
        self.list.setIndentation(0)
        self.list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.list.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.list.setSortingEnabled(False)       # 排序在重建时自己做（数值列按数值比）
        hdr = self.list.header()
        hdr.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        hdr.setSectionsMovable(True)
        hdr.setSectionsClickable(True)
        hdr.setSortIndicatorShown(True)
        hdr.setStretchLastSection(False)
        hdr.setSectionResizeMode(0, QHeaderView.Stretch)
        for i in range(1, len(_LIST_COLS)):
            hdr.setSectionResizeMode(i, QHeaderView.ResizeToContents)
        checks = _CenteredCheckDelegate(self.list)
        for i in (_ADOPT_COL, _PITCH_COL):
            hdr.moveSection(hdr.visualIndex(i), hdr.count() - 1)
            self.list.headerItem().setTextAlignment(i, Qt.AlignCenter)
            self.list.setItemDelegateForColumn(i, checks)
        hdr.sectionClicked.connect(self._on_header_clicked)
        hdr.setContextMenuPolicy(Qt.CustomContextMenu)
        hdr.customContextMenuRequested.connect(self._on_header_menu)
        for i in range(_PITCH_COL + 1, len(_LIST_COLS)):
            self.list.setColumnHidden(i, True)
        self._update_sort_indicator()
        self.list.itemSelectionChanged.connect(self._on_select_sentence)
        self.list.itemChanged.connect(self._on_sentence_flag_changed)
        lv.addWidget(self.list, 1)
        nav = QHBoxLayout()
        nav.setContentsMargins(6, 6, 6, 2)
        nav.setSpacing(6)
        self.prev_btn = QPushButton("上一个")
        self.next_btn = QPushButton("下一个")
        self.prev_btn.clicked.connect(lambda: self._step_sentence(-1))
        self.next_btn.clicked.connect(lambda: self._step_sentence(1))
        nav.addWidget(self.prev_btn)
        nav.addWidget(self.next_btn)
        lv.addLayout(nav)
        self._update_navigation()
        # 列表底部：人工标记进度条 + 右侧数字。数字不画在条内——
        # 条内文字横跨「蓝色填充 + 深色底」两段，无论明度都不易读，故与条分开。
        self.progress_bar = QProgressBar()
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(12)
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        self.progress_bar.setStyleSheet(
            f"QProgressBar {{ border: 1px solid {th.LINE}; border-radius: 3px; "
            f"background: {th.BASE}; }}"
            f"QProgressBar::chunk {{ background: {th.ACCENT}; border-radius: 2px; }}")
        self.progress_label = QLabel("0/0 · 0%")
        self.progress_label.setStyleSheet(f"color: {th.TEXT_DIM};")
        prog = QHBoxLayout()
        prog.setContentsMargins(6, 4, 6, 4)
        prog.setSpacing(6)
        prog.addWidget(self.progress_bar, 1)
        prog.addWidget(self.progress_label)
        lv.addLayout(prog)
        main_split.addWidget(left)

        # 右：层信息栏 + 三面板
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.setSpacing(0)

        self.tier_bar = TierBar(self.state)
        self.tier_bar.sig_seek.connect(self._seek)
        self.tier_bar.sig_play_from.connect(self._play_from)
        self.tier_bar.sig_status.connect(self.statusBar().showMessage)
        self.tier_bar.sig_phone_selected.connect(self._on_tier_phone_selected)
        self.tier_bar.sig_tier_selected.connect(self._on_tier_item_selected)
        self.tier_bar.sig_viewport.connect(self._sync_viewport)
        self.tier_bar.sig_changed.connect(self._on_edited)
        self.tier_bar.sig_drag_finished.connect(self._drag_finished)
        rv.addWidget(self.tier_bar)

        # 顺序：层信息栏（上）→ 波形（中）→ 钢琴卷帘 → 口型 → 频谱窗（下，可拉小）
        # 各面板共用同一 ViewState（同一浮点时间映射），所以时间轴逐像素对齐；
        # 挂载顺序与显隐由设置决定（panel_order + *_panel），由 _apply_panes 负责。
        self.panes = QSplitter(Qt.Vertical)
        self.view = SpectroRollView(self.state, layers=("notes",))       # 钢琴卷帘
        # 钢琴窗锁定期间仍要能点击重跑按钮。
        self.roll_panel = QWidget()
        roll_layout = QGridLayout(self.roll_panel)
        roll_layout.setContentsMargins(0, 0, 0, 0)
        roll_layout.addWidget(self.view, 0, 0)
        self.game_message = QLabel()
        self.game_message.setAlignment(Qt.AlignCenter)
        self.game_message.setStyleSheet("background: rgba(18, 21, 28, 176); color: #e2e5ea;")
        self.game_message.hide()
        roll_layout.addWidget(self.game_message, 0, 0)
        self.game_btn = QToolButton(self.roll_panel)
        self.game_btn.setText("重跑 GAME")
        self.game_btn.setToolTip("按当前句的音素边界和 ph_num 重新生成音符（可撤销）")
        self.game_btn.clicked.connect(self._rerun_game)
        self.game_btn.setEnabled(False)
        button_layout = QVBoxLayout()
        button_layout.setContentsMargins(0, 0, 8, 8)
        button_layout.addWidget(self.game_btn, 0, Qt.AlignBottom | Qt.AlignRight)
        roll_layout.addLayout(button_layout, 0, 0)
        self.spec_view = SpectroRollView(self.state, layers=("spec",))   # mel 频谱窗
        self.wave = WaveformView(self.state)
        self.curve = CurveCanvas(self.state)                             # 口型（R3MOE 开口度）
        for v in (self.view, self.spec_view, self.wave, self.curve):
            v.sig_seek.connect(self._seek)
            v.sig_play_from.connect(self._play_from)
            v.sig_edit_phone.connect(self.tier_bar.edit_phone)
            v.sig_play_toggle.connect(self._toggle_play)
            v.sig_play_phoneme.connect(self._play_range)
            v.sig_changed.connect(self._on_edited)
            v.sig_drag_finished.connect(self._drag_finished)
            v.sig_status.connect(lambda s: self.statusBar().showMessage(s))
            v.sig_selection.connect(self._on_view_selection)
            v.sig_viewport.connect(self._sync_viewport)
            v.sig_cursor.connect(self._on_cursor_moved)   # 光标竖直虚线跨面板同步
        self.view.sig_audition_note.connect(self._audition_note)   # 琴键列按下试听
        self.view.sig_audition_stop.connect(self.audio.stop_tone)  # 琴键列松开停止
        for k, w in (("wave", self.wave), ("roll", self.roll_panel),
                     ("curve", self.curve), ("spec", self.spec_view)):
            if self.app_settings and bool(getattr(self.app_settings,
                                                  _PANEL_ATTR[k], True)):
                self.panes.addWidget(w)
        self.panes.setSizes([160, 360, 160, 240])
        self.panes.setChildrenCollapsible(False)
        rv.addWidget(self.panes, 1)
        main_split.addWidget(right)

        main_split.setSizes([240, 1320])
        main_split.setChildrenCollapsible(False)
        main_split.setStretchFactor(0, 0)
        main_split.setStretchFactor(1, 1)
        root.addWidget(main_split)
        self.setCentralWidget(central)

    def _build_menu(self):
        mb = self.menuBar()

        m_proj = mb.addMenu("工程(&P)")
        a_new = QAction("新建工程…", self)
        a_new.setShortcut("Ctrl+N")
        a_new.triggered.connect(self._new_project)
        m_proj.addAction(a_new)

        a_open = QAction("打开工程…", self)
        a_open.setShortcut("Ctrl+O")
        a_open.triggered.connect(self._open_project)
        m_proj.addAction(a_open)

        self.m_recent = m_proj.addMenu("最近工程")
        self._rebuild_recent_menu()

        m_proj.addSeparator()
        a_save = QAction("保存工程", self)
        a_save.setShortcut("Ctrl+S")
        a_save.triggered.connect(self._save_project)
        m_proj.addAction(a_save)
        m_proj.addSeparator()
        self.a_export_csv = QAction("导出 CSV…", self)
        self.a_export_csv.triggered.connect(lambda: self._export_csv())
        m_proj.addAction(self.a_export_csv)
        self.a_pitch_csv = QAction("导出音高训练 CSV…", self)
        self.a_pitch_csv.triggered.connect(lambda: self._export_csv(pitch=True))
        m_proj.addAction(self.a_pitch_csv)
        m_proj.addSeparator()
        self.a_tg = QAction("导出当前句 TextGrid…", self)
        self.a_tg.triggered.connect(self._export_current_tg)
        m_proj.addAction(self.a_tg)
        self.a_current_ds = QAction("导出当前句 .ds 文件…", self)
        self.a_current_ds.triggered.connect(self._export_current_ds)
        m_proj.addAction(self.a_current_ds)
        self.a_export_tg = QAction("批量导出 TextGrid…", self)
        self.a_export_tg.triggered.connect(lambda: self._export_files("TextGrid"))
        m_proj.addAction(self.a_export_tg)
        self.a_ds = QAction("批量导出 .ds 文件…", self)
        self.a_ds.triggered.connect(lambda: self._export_files("ds"))
        m_proj.addAction(self.a_ds)
        m_proj.addSeparator()
        a_quit = QAction("退出", self)
        a_quit.setShortcut("Ctrl+Q")
        a_quit.triggered.connect(self.close)
        m_proj.addAction(a_quit)

        m_edit = mb.addMenu("编辑(&E)")
        self.act_undo_menu = QAction("撤销", self)
        self.act_undo_menu.setShortcut("Ctrl+Z")
        self.act_undo_menu.triggered.connect(self._undo)
        m_edit.addAction(self.act_undo_menu)
        self.act_redo_menu = QAction("重做", self)
        self.act_redo_menu.setShortcuts(["Ctrl+Y", "Ctrl+Shift+Z"])
        self.act_redo_menu.triggered.connect(self._redo)
        m_edit.addAction(self.act_redo_menu)

        # 工具菜单：原先挂在工具栏上的三项都收进这里（工具栏整条已去掉）
        m_tool = mb.addMenu("工具(&T)")
        a_batch = QAction("批量预处理", self)
        a_batch.triggered.connect(self._batch_infer)
        m_tool.addAction(a_batch)
        a_retry = QAction("重跑当前句", self)
        a_retry.triggered.connect(self._rerun_current)
        m_tool.addAction(a_retry)
        a_replace = QAction("批量替换音素…", self)
        a_replace.triggered.connect(self._batch_replace)
        m_tool.addAction(a_replace)
        m_tool.addSeparator()
        # 口型（R3MOE）：后台批量算出全部句的口型并缓存（切句时按需计算之外的批量入口）
        self.act_batch_mouth = QAction("计算所有文件口型", self)
        self.act_batch_mouth.triggered.connect(self._batch_mouth)
        m_tool.addAction(self.act_batch_mouth)

        m_view = mb.addMenu("视图(&V)")
        a_fit = QAction("适配全曲", self)
        a_fit.setShortcut("Z")
        a_fit.triggered.connect(self._fit_view)
        m_view.addAction(a_fit)
        a_zin = QAction("放大", self)
        a_zin.triggered.connect(lambda: self._zoom(1.3))
        m_view.addAction(a_zin)
        a_zout = QAction("缩小", self)
        a_zout.triggered.connect(lambda: self._zoom(1 / 1.3))
        m_view.addAction(a_zout)
        m_view.addSeparator()
        a_eq = QAction("面板均分", self)
        a_eq.triggered.connect(self._reset_panes)
        m_view.addAction(a_eq)
        m_view.addSeparator()
        self.act_wave = QAction("波形预览", self)
        self.act_wave.setCheckable(True)
        self.act_wave.triggered.connect(self._on_wave_toggle)
        m_view.addAction(self.act_wave)
        m_cmap = m_view.addMenu("频谱配色")
        self._cmap_group = QActionGroup(self)
        self._cmap_group.setExclusive(True)
        for name in CMAPS:
            act = QAction(CMAP_LABELS.get(name, name), self)
            act.setCheckable(True)
            act.setData(name)
            act.triggered.connect(self._on_cmap_action)
            self._cmap_group.addAction(act)
            m_cmap.addAction(act)
        self._cmap_group.actions()[0].setChecked(True)

        # 「显示」菜单：各面板的显隐 + 口型纵轴（软件级设置，与 设置→「面板」页同一份）
        m_disp = mb.addMenu("显示(&D)")
        self.act_wave_panel = QAction("波形面板", self)
        self.act_wave_panel.setCheckable(True)
        self.act_wave_panel.triggered.connect(self._on_wave_panel_toggle)
        m_disp.addAction(self.act_wave_panel)
        self.act_roll_panel = QAction("钢琴卷帘", self)
        self.act_roll_panel.setCheckable(True)
        self.act_roll_panel.triggered.connect(
            lambda c: self._on_panel_visibility("roll", c))
        m_disp.addAction(self.act_roll_panel)
        self.act_curve_panel = QAction("口型面板", self)
        self.act_curve_panel.setCheckable(True)
        self.act_curve_panel.triggered.connect(
            lambda c: self._on_panel_visibility("curve", c))
        m_disp.addAction(self.act_curve_panel)
        self.act_spec_panel = QAction("频谱窗", self)
        self.act_spec_panel.setCheckable(True)
        self.act_spec_panel.triggered.connect(
            lambda c: self._on_panel_visibility("spec", c))
        m_disp.addAction(self.act_spec_panel)
        m_disp.addSeparator()
        # 口型面板的纵轴标尺（显示菜单里给个快捷开关，等价于 设置→「面板」页里那一项）
        self.act_curve_fit = QAction("口型按峰值自适应高度", self)
        self.act_curve_fit.setCheckable(True)
        self.act_curve_fit.triggered.connect(self._on_curve_autoscale)
        m_disp.addAction(self.act_curve_fit)

        m_set = mb.addMenu("设置(&S)")
        a_set = QAction("设置…", self)
        a_set.triggered.connect(self._open_settings)
        m_set.addAction(a_set)

        m_help = mb.addMenu("帮助(&H)")
        a_about = QAction("关于 / 快捷键", self)
        a_about.triggered.connect(self._about)
        m_help.addAction(a_about)

    # ================= 最近工程 =================
    def _load_recent(self) -> list[str]:
        val = self._settings.value("recent/projects", [])
        if isinstance(val, str):
            val = [val]
        return [str(v) for v in (val or [])]

    def _push_recent(self, path: pathlib.Path):
        path = pathlib.Path(path)
        items = [p for p in self._load_recent() if pathlib.Path(p) != path]
        items.insert(0, str(path))
        self._settings.setValue("recent/projects", items[:RECENT_MAX])
        self._rebuild_recent_menu()

    def _rebuild_recent_menu(self):
        if not hasattr(self, "m_recent"):
            return
        self.m_recent.clear()
        items = self._load_recent()
        if not items:
            act = QAction("（无）", self)
            act.setEnabled(False)
            self.m_recent.addAction(act)
            return
        for p in items:
            q = pathlib.Path(p)
            # 翻新工程的近项记的是 `<名>.refurbish.json` 文件 → 前缀标注类型，避免混淆
            tag = "翻新 · " if str(p).endswith(REFURBISH_SUFFIX) else ""
            act = QAction(f"{tag}{q.name}  —  {p}", self)
            act.setEnabled(q.exists() or (bool(q.name) and q.with_name(q.name + ".bak").is_file()))
            act.triggered.connect(lambda _=False, qq=p: self._open_project_at(qq))
            self.m_recent.addAction(act)
        self.m_recent.addSeparator()
        clear = QAction("清空列表", self)
        clear.triggered.connect(lambda: (self._settings.setValue("recent/projects", []),
                                         self._rebuild_recent_menu()))
        self.m_recent.addAction(clear)

    # ================= 工程 =================
    def _new_project(self):
        """新建工程：选文件夹 → 按**目录结构**判类型 → **手动**选主语言（不做任何猜测）。"""
        folder = QFileDialog.getExistingDirectory(
            self, "选择新工程文件夹（标准：wav/ + TextGrid/；翻新：transcriptions.csv + wavs/）")
        if folder:
            self._open_project_at(folder)

    def _create_project_ask_lang(self, root: pathlib.Path, kind: str) -> Project | None:
        """手动选主语言后建工程（标准 / 翻新都问；绝不自动猜）。"""
        lang, ok = QInputDialog.getItem(self, "新建工程", "主语言：", list(LANGS), 0, False)
        if not ok:
            return None
        proj = Project.create(root, name=root.name, main_lang=lang, kind=kind)
        label = "翻新" if kind == KIND_REFURBISH else "标准"
        self._log_static(proj, f"新建{label}工程（主语言 {lang}）")
        return proj

    def _open_project(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "打开 DS-Labeler 工程或 transcriptions.csv",
            self._project_dir_hint(),
            f"DS-Labeler 工程 ({PROJECT_FILE} *{REFURBISH_SUFFIX} transcriptions.csv);;"
            f"翻新数据集 (transcriptions.csv);;标准工程 ({PROJECT_FILE});;"
            f"翻新工程 (*{REFURBISH_SUFFIX});;所有文件 (*)")
        if not path:
            return
        self._open_project_at(path)

    def _project_dir_hint(self) -> str:
        """文件对话框的起始目录：当前工程根目录 / 最近工程所在目录。"""
        if self.project is not None:
            return str(self.project.dataset_dir)
        for p in self._load_recent():
            q = pathlib.Path(p)
            if q.is_dir():
                return str(q)
            if q.is_file():
                return str(q.parent)
        return ""

    def _recover(self, error: DamagedFile) -> bool:
        if not error.can_restore():
            return False
        answer = QMessageBox.question(
            self, "恢复备份", f"{error}\n\n从上一次有效备份恢复吗？\n{error.backup}\n"
            "原文件将另存为 .damaged，取消将保留原文件。",
            QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel)
        if answer != QMessageBox.Yes:
            return False
        error.restore()
        return True

    def _open_project_at(self, path: str):
        """打开工程文件、源 CSV 或数据目录，所有入口共用同一套检测规则。"""
        p = pathlib.Path(path)
        try:
            if not p.exists() and not p.with_name(p.name + ".bak").is_file():
                raise FileNotFoundError(f"路径不存在：{p}")
            while True:
                try:
                    if (p.is_dir() and not (p / PROJECT_FILE).exists()
                            and not (p / (PROJECT_FILE + ".bak")).exists()):
                        proj = self._adopt_folder(p)
                    elif p.is_file() and p.name.lower() == "transcriptions.csv":
                        proj = self._adopt_folder(p)
                    elif p.is_dir() or p.name.lower() == PROJECT_FILE or p.name.lower().endswith(REFURBISH_SUFFIX):
                        proj = Project.load(p)
                    else:
                        raise ValueError(f"请打开 {PROJECT_FILE}、*{REFURBISH_SUFFIX} 或 transcriptions.csv")
                    break
                except DamagedFile as error:
                    if not self._recover(error):
                        raise
            if proj is None or not self._ensure_main_lang(proj):
                return
            proj.list_sentences()   # 先确认新工程可读，再释放当前编辑器
            self._activate_project(proj)
        except Exception as e:
            QMessageBox.critical(self, "打开失败", str(e))
            self._rebuild_recent_menu()

    def _adopt_folder(self, root: pathlib.Path) -> Project | None:
        """优先复用源 CSV 旁已有的翻新工程。"""
        existing = find_refurbish_project(root)
        if existing is not None:
            return existing
        kind = detect_kind(root)
        if kind is None:
            QMessageBox.warning(
                self, "无法打开",
                f"文件夹内没有 {PROJECT_FILE}，也不是可识别的新数据：\n"
                "· 标准工程需 wav/ 与 TextGrid/ 子文件夹；\n"
                "· 翻新工程需 transcriptions.csv 与 wavs/（或 wav/）。")
            return None
        return self._create_project_ask_lang(root, kind)

    def _ensure_main_lang(self, proj: Project) -> bool:
        """主语言**必填**：打开工程时若尚未设定，先强制补选，否则不打开。

        新建工程（含翻新工程）都必须先设定主语言才能打开：不做任何猜测，
        `Project.load` 也不再静默回退 zh（缺字段读成空串，到这里必须补上）。补选成功后
        写回工程，下次不再问。
        """
        if proj.main_lang in LANGS:
            return True
        lang, ok = QInputDialog.getItem(
            self, "设定主语言",
            f"工程「{proj.name}」尚未设定主语言。\n"
            "音素分类和缺失的 ph_num 分组会根据主语言推算，请先选择主语言。",
            list(LANGS), 0, False)
        if not ok or lang not in LANGS:
            QMessageBox.warning(self, "需要主语言", "未设定主语言，已取消打开该工程。")
            return False
        proj.main_lang = lang
        proj.save()
        self._log_static(proj, f"设定主语言：{lang}")
        return True

    def _activate_project(self, proj: Project):
        if self.project is not None:
            if not self._save_current(full=True, leaving=True):
                return
            # 从另一个入口重开同一个工程时，加载刚刚写入的进度。
            if proj.project_file == self.project.project_file:
                proj = Project.load(proj.project_file)
        self.project = proj
        self._pending_load = self._pending_spec = None
        self._samples, self._sr, self._recording = None, 0, None
        self._reset_save_state()
        self._game_pending.clear()
        self._initial_game = False
        self._phone_lists.clear()
        self._search_version = None
        # 界面设置与布局是**软件级**的：把工程接到同一份对象上，
        # 软件设置只由主窗口写入 app_settings.json。
        proj.settings = self.app_settings
        proj.layout = self.app_layout
        self.audio.stop()
        self.state.play_start = None
        self._set_play_pos(0.0)
        for v in (self.view, self.spec_view, self.wave, self.curve):
            v.set_model(None)
        for v in (self.view, self.spec_view):
            v.set_spec(None)
        self.view.set_f0(None)
        self.wave.set_audio(None, 44100)
        self.view.set_audio(None, 44100)
        self._set_curve(None)
        self.editor = None
        self.tier_bar.set_model(None)
        self._update_tier_bar()
        self.spec = None
        self._current = ""
        self._sentences = []
        self._items_by_name.clear()
        self.list.clear()
        self._push_recent(proj.project_file)
        self._sync_settings_from_project()
        self._apply_panes()            # 按 panel_order 挂载面板 + 波形面板显隐
        self._apply_wave_metrics()     # 钢琴窗波形上下宽度 / 段落外扩时长 / PIT 线粗细
        self._apply_colors()           # 音符 / PIT / 两处波形的颜色
        self._apply_curve_options()    # 口型纵轴自适应
        self._apply_kind()
        self._restore_layout()         # 恢复上次关闭时的面板长宽 / 钢琴窗纵高
        # 音符标签器（惯例：前面的辅音 + 当前的元音）
        self._classifier = proj.make_classifier()
        self.view.labeler = lambda md: note_labels(md, self._classifier)
        self._diagnosis = proj.load_diagnosis()     # 标注质量指标（TextGrid/statistics）
        self._reload_sentence_list()

    def _apply_kind(self):
        """两种工程共用导出菜单，标准工程多一行 texts。"""
        p = self.project
        std = p is not None and not p.is_refurbish
        tiers = ("words", "ph_num", "phones")
        self.tier_bar.set_tier_names(("texts", *tiers) if std else tiers)
        for action in (self.a_export_csv, self.a_pitch_csv, self.a_export_tg, self.a_ds):
            action.setEnabled(p is not None)
        self.a_tg.setEnabled(False)
        self.a_current_ds.setEnabled(False)

    def _sync_settings_from_project(self):
        """按**软件级**设置刷新工具栏/视图（无工程也调用，启动即生效）。"""
        st = self.app_settings
        cmap = st.spectrum_preset if st.spectrum_preset in CMAPS else DEFAULT_CMAP
        for v in (self.view, self.spec_view):
            v.set_cmap(cmap)
        wave = bool(st.wave_show)
        self.view.set_wave(wave)
        self.act_wave.setChecked(wave)
        self._sync_panel_actions()
        self._apply_wave_metrics()          # 波形宽度 / 外扩时长 / PIT 线粗细
        self._apply_colors()               # 音符 / PIT / 两处波形的颜色
        self._apply_curve_options()        # 口型纵轴自适应
        for act in self._cmap_group.actions():   # 视图→频谱配色 的勾选态跟着当前配色走
            if act.data() == cmap:
                act.setChecked(True)

    def _save_preferences(self):
        if not self._preferences_available:
            self.statusBar().showMessage("原界面设置文件不可读，本次界面设置仅在当前会话生效")
            return False
        if self._save_worker and self._save_worker.preferences:
            self._cancel_switch()
            self._wait_for_autosave()
        try:
            save_app_settings(self.app_settings, self.app_layout)
            return True
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "无法保存界面设置", f"{APP_SETTINGS_FILE}\n{error}")
            return False

    def _open_settings(self):
        """统一设置面板（左栏导航：语言 / 频谱 / 波形 / 面板 / 配色）。

        **无工程也可打开**：主语言页会置灰（语言随工程走），其余页照常可用——
        因为频谱 / 波形 / 面板 / 配色是**软件级**设置（写软件根目录 app_settings.json）。
        确定后：重建分类器与音符标签、按新顺序重挂面板，并按频谱设置重算当前句。
        """
        if self._current:
            self._cancel_switch()
        dlg = SettingsDialog(self.app_settings, self.project, self)
        if not dlg.exec():
            return
        dlg.apply_to_settings()
        if self.project is not None:
            saved = self._save_current(full=True)
            self._refresh_language_state()
        else:
            saved = self._save_preferences()
        self._apply_panes()                         # 面板上下顺序 / 波形面板显隐立即生效
        st = self.app_settings
        self._sync_panel_actions()
        self._apply_wave_metrics()                  # 波形宽度 / 外扩时长 / PIT 线粗细
        self._apply_colors()                        # 音符 / PIT / 两处波形颜色立即生效
        self._apply_curve_options()                 # 口型纵轴自适应立即生效
        self._set_cmap(st.spectrum_preset)          # 同步工具栏/视图菜单配色
        self._request_spectrum()
        if not saved:
            return
        lang = self.project.main_lang if self.project is not None else "-"
        self._log(f"设置已保存（软件级）：主语言 {lang} ｜ 面板顺序"
                  f"{'>'.join(st.panel_order)} ｜ 频谱窗={st.spec_window} 轴={st.spec_scale} "
                  f"hop={st.spec_hop} max={st.spec_max_freq:g}Hz 分辨率={st.spec_mel_res:g} "
                  f"dB=[{st.spec_db_min:g},{st.spec_db_max:g}] 配色={st.spectrum_preset} "
                  f"｜ PIT={st.pit_width:g}px ｜ 颜色 音符={st.note_color} "
                  f"PIT={st.pit_color} 波形={st.wave_panel_color}/{st.wave_roll_color} "
                  f"｜ 自存配色预设 {len(st.color_presets)} 套")
        self.statusBar().showMessage(
            "设置已保存（语言随工程 / 其余跨工程共用）", 5000)

    def _apply_wave_metrics(self):
        """把**软件级**设置里的「波形上下最大宽度 / 每段外扩时长 / PIT 线粗细 / 标签字号
        / 音符块内文字开关」推给钢琴卷帘。"""
        st = self.app_settings
        self.view.set_wave_metrics(st.wave_h, st.wave_ext_ms)
        self.view.set_pit_width(st.pit_width)
        self.view.set_note_label_inner(st.note_label_inner)
        for v in (self.view, self.spec_view):        # 两窗共用同一套标签字号（音素名/边界标注）
            v.set_label_font(st.label_font_size)

    def _apply_colors(self):
        """把**软件级**设置里的「音符 / PIT / 两处波形 / 口型两色」颜色推给各视图
        （设置→「配色」页）。

        三个波形视图都推：波形面板看 wave_panel_color、钢琴卷帘看 wave_roll_color，
        音符 / PIT 只有钢琴卷帘画（推给频谱窗无副作用，保持状态一致）；口型两色推给口型画布。
        """
        st = self.app_settings
        note = st.note_color if st is not None else DEFAULT_COLORS["note_color"]
        pit = st.pit_color if st is not None else DEFAULT_COLORS["pit_color"]
        wp = st.wave_panel_color if st is not None else DEFAULT_COLORS["wave_panel_color"]
        wr = st.wave_roll_color if st is not None else DEFAULT_COLORS["wave_roll_color"]
        cl = st.curve_line_color if st is not None else DEFAULT_COLORS["curve_line_color"]
        cf = st.curve_fill_color if st is not None else DEFAULT_COLORS["curve_fill_color"]
        se = st.search_color if st is not None else DEFAULT_COLORS["search_color"]
        self.wave.set_wave_color(wp)
        for v in (self.view, self.spec_view):
            v.set_wave_color(wr)
            v.set_note_colors(note)
            v.set_pit_color(pit)
        self.curve.set_curve_colors(cl, cf)
        for v in (self.view, self.spec_view, self.wave, self.curve):
            v.set_search_color(se)

    def _refresh_language_state(self):
        """语言表/音素系统/全局音素/主语言变化后：重建分类器与音符标签。"""
        self._classifier = self.project.make_classifier()
        self.view.labeler = lambda md: note_labels(md, self._classifier)
        for v in (self.view, self.spec_view, self.wave):
            v.update()
        self.tier_bar.update()
        sys_txt = "／".join(f"{lg}:{self.project.system_of(lg)}" for lg in LANGS)
        self._log(f"更新语言设置，主语言 {self.project.main_lang}（系统 {sys_txt}）")

    def _reload_sentence_list(self):
        if self.project is None:         # 未打开工程：搜索框输入不重建列表
            return
        # 搜索项在 try 之外解析：异常时也不至于让后面的分支取到未定义名
        text = (self.search_edit.text() if hasattr(self, "search_edit") else "").strip()
        items = self._parse_search(text)
        # 重建期间屏蔽选中事件（Qt 会在 clear()/addItem() 时自动发 itemSelectionChanged，
        # 带的是旧行号/旧选中项 → 会拿上一份工程的句名去新工程里找 wav 而报"加载失败"）
        self._switching = True
        try:
            try:
                self._sentences = self.project.list_sentences()
                version = self.project.source_version
                if self._search_version is not None and self._search_version != version:
                    self._phone_lists.clear()
                self._search_version = version
            except (OSError, ValueError) as e:
                self._sentences = []
                QMessageBox.critical(self, "无法读取句子列表", str(e))
                return
            names = list(self._sentences)
            # 音素搜索：空格分隔的多项满足**任一**即显示（OR）；[z ai] 要求按序
            # 连续出现。按裸音素名精确匹配（"a" 不误伤 "aa"/"ia"，"zh/a" → "a"）
            if items:
                try:
                    names = [n for n in names
                             if self._search_match(self._sentence_phones(n), items)]
                except (OSError, ValueError) as e:
                    QMessageBox.critical(self, "搜索失败", str(e))
                    return
            self._items_by_name.clear()
            self._pending_load = None
            self.list.clear()
            names = self._sort_names(names)
            missing = [n for n in self._sentences if not self._is_ready(n)]
            missing_set = set(missing)
            for name in names:
                item = QTreeWidgetItem()
                item.setData(0, Qt.UserRole, name)
                item.setText(0, self._item_text(name))
                for c in (_ADOPT_COL, _PITCH_COL):
                    excluded = getattr(self.project, _LIST_COLS[c][0])
                    item.setCheckState(c, Qt.Unchecked if name in excluded else Qt.Checked)
                # 只给**当前显示的列**填值：五个细分指标默认不加载。
                for c, (key, _t) in enumerate(_LIST_COLS):
                    if c <= _PITCH_COL or self.list.isColumnHidden(c):
                        continue
                    v = self._diag_metric(name, key)
                    if v is not None:
                        item.setText(c, self._format_metric(key, v))
                item.setToolTip(0, self._diagnosis_tooltip(name))
                if name not in missing_set:
                    for c in range(len(_LIST_COLS)):
                        item.setForeground(c, QColor(Qt.gray))
                self.list.addTopLevelItem(item)
                self._items_by_name[name] = item
        finally:
            self._switching = False
            self._update_navigation()
        self._update_progress()          # 列表重建后刷新底部「已标记」进度
        self._apply_search()             # 搜索词推给各面板（命中的音素时段常亮）
        self._bind_worker()
        self.statusBar().showMessage(
            f"工程：{self.project.name}｜主语言 {self.project.main_lang}｜"
            f"{len(self._sentences)} 句｜待预处理 {len(missing)}")
        self._log(f"打开工程 {self.project.name}（{len(self._sentences)} 句，待预处理 {len(missing)}）· build {BUILD}")
        if names:
            # 记忆上次停留的句（工程侧车）；无记忆或已不在列表中 → 回落第一句
            # 行号必须按列表显示顺序取。
            want = self.project.last_sentence
            row = names.index(want) if want in names else 0
            self.list.setCurrentItem(self.list.topLevelItem(row))   # 触发 _load_sentence，当前句插队优先
            # 重建期间 Qt 可能已把当前行设成 row（事件被屏蔽）→ setCurrentRow 不再发信号，
            # 这时必须显式加载，否则打开工程后停在空白界面（"什么都没载入"）
            if self._current != names[row] and self.list.currentItem() is self.list.topLevelItem(row):
                self._on_select_sentence()
        if items:
            self.statusBar().showMessage(
                (f"音素搜索「{text}」：{len(names)}/{len(self._sentences)} 句" if names
                 else f"音素搜索「{text}」无匹配句子（本工程共 {len(self._sentences)} 句）"),
                5000)
        if missing and self.worker is not None:
            self.worker.enqueue([n for n in missing if n != self._current or not self._initial_game],
                                skip_cached=False)

    def _on_search_text_changed(self, text: str) -> None:
        """搜索框内容变化：只有**清空**（如点右侧叉）才立即撤销筛选。"""
        if not (text or "").strip():
            self._run_search()

    def _run_search(self):
        """搜索按钮 / Enter：按当前输入重建列表（筛选 + 面板常亮）。"""
        self._reload_sentence_list()

    @staticmethod
    def _parse_search(text: str) -> tuple[tuple[str, ...], ...]:
        """解析搜索框：空格分隔的各项满足任一（OR）；`[z ai]` 为按序连续的序列。"""
        text = (text or "").strip().lower()
        items: list[tuple[str, ...]] = []
        i, n = 0, len(text)
        while i < n:
            ch = text[i]
            if ch.isspace() or ch == "]":
                i += 1
                continue
            if ch == "[":                    # 组合：中括号内按空格分词，需连续相邻
                j = text.find("]", i + 1)
                if j < 0:
                    j = n
                seq = tuple(x for x in (_bare_phone(t) for t in text[i + 1:j].split()) if x)
                if seq:
                    items.append(seq)
                i = j + 1
                continue
            j = i
            while j < n and not text[j].isspace() and text[j] not in "[]":
                j += 1
            tok = _bare_phone(text[i:j])
            if tok:
                items.append((tok,))
            i = j
        return tuple(items)

    @staticmethod
    def _search_match(phones: list[str], items) -> bool:
        """句子是否命中搜索项：单音素命中同名即算；音素组要求按序连续出现。"""
        for seq in items:
            if len(seq) == 1:
                if seq[0] in phones:
                    return True
                continue
            k = len(seq)
            for i in range(len(phones) - k + 1):
                if tuple(phones[i:i + k]) == seq:
                    return True
        return False

    def _sentence_phones(self, name: str) -> list[str]:
        """句子的音素序列（搜索用）：工作文件优先，其次源 TextGrid（标准）/ csv（翻新）。

        音素名统一去掉语言前缀（`zh/a` → `a`），且**保持语序**（组合搜索要看相邻关系）。
        结果按工程生命周期缓存——搜索只在点按钮/Enter 时触发，不逐键解析。
        """
        if self.editor is not None and self.editor.name == name:
            return [_bare_phone(m) for _, _, m in self.editor.phones if m.strip()]
        if name in self._phone_lists:
            return self._phone_lists[name]
        sd = self._read_work(name)
        if sd is None:
            sd = (self.project.source_sentence(name) if self.project.is_refurbish
                  else parse_textgrid(self.project.tg_dir / f"{name}.TextGrid", name))
        # 工作文件 / 翻新 csv 的 phones 是 list[(s,e,mark)]，TextGrid 解析的是
        # 带 .marks 的层对象 —— 两种都要能取到音素名（否则搜索直接报错）。
        if sd is None:
            seq = []
        elif hasattr(sd.phones, "marks"):
            seq = [_bare_phone(m) for m in sd.phones.marks]
        else:
            seq = [_bare_phone(p[2]) for p in sd.phones]
        seq = [x for x in seq if x]
        self._phone_lists[name] = seq
        return seq

    def _apply_search(self):
        """把搜索项推给所有面板：命中的音素时段常亮（与列表筛选同一条件）。"""
        items = self._parse_search(
            self.search_edit.text() if hasattr(self, "search_edit") else "")
        for v in (self.view, self.spec_view, self.wave, self.curve):
            v.set_search_pattern(items)

    # ---- 句子列表：导出选择 / 排序 / 添加列 ----
    def _on_sentence_flag_changed(self, item: QTreeWidgetItem, col: int):
        if self._switching or self.project is None or col not in (_ADOPT_COL, _PITCH_COL):
            return
        name = item.data(0, Qt.UserRole)
        excluded = getattr(self.project, _LIST_COLS[col][0])
        checked = item.checkState(col) == Qt.Checked
        if checked == (name not in excluded):   # 改颜色和联动勾选也会触发 itemChanged
            return
        if checked:
            excluded.remove(name)
        else:
            excluded.add(name)
            if col == _ADOPT_COL:
                self.project.pitch_excluded.add(name)
                item.setCheckState(_PITCH_COL, Qt.Unchecked)
        self._progress_dirty = True
        self._schedule_autosave()

    def _diag_metric(self, name: str, key: str):
        """某句在某一列上的数值（缺失 → None）。"""
        m = self._diagnosis.get(name) or {}
        v = m.get(key)
        try:
            return float(v) if v is not None else None
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _format_metric(key: str, v: float) -> str:
        if key == "num_skipped_tokens":
            return f"{int(v)}"
        return f"{v:.4f}"

    def _sort_names(self, names: list[str]) -> list[str]:
        """按当前表头列排序；缺该指标的行恒排最后（与资源管理器一致）。"""
        key = self._sort_key
        if key == "name":
            return sorted(names, reverse=self._sort_desc)
        if key in ("excluded", "pitch_excluded"):
            excluded = getattr(self.project, key)
            return sorted(names, key=lambda n: (n not in excluded, n), reverse=self._sort_desc)
        have = [n for n in names if self._diag_metric(n, key) is not None]
        miss = [n for n in names if self._diag_metric(n, key) is None]
        have.sort(key=lambda n: (self._diag_metric(n, key), n),
                  reverse=self._sort_desc)
        return have + miss

    def _on_header_clicked(self, col: int):
        """点表头：同列切换升/降序，换列则从升序开始（与资源管理器一致）。"""
        key = _LIST_COLS[col][0]
        if key == self._sort_key:
            self._sort_desc = not self._sort_desc
        else:
            self._sort_key = key
            self._sort_desc = False
        self._update_sort_indicator()
        self._reload_sentence_list()

    def _update_sort_indicator(self):
        for i, (key, _t) in enumerate(_LIST_COLS):
            if key == self._sort_key:
                self.list.header().setSortIndicator(
                    i, Qt.DescendingOrder if self._sort_desc else Qt.AscendingOrder)
                return
        self.list.header().setSortIndicator(0, Qt.AscendingOrder)

    def _on_header_menu(self, pos):
        """右键表头：勾选要显示的列（「添加项」，与资源管理器同一操作）。"""
        menu = QMenu(self)
        for i, (key, title) in enumerate(_LIST_COLS):
            if key == "name":            # 名称列固定，不允许隐藏
                continue
            act = menu.addAction(title)
            act.setCheckable(True)
            act.setChecked(not self.list.isColumnHidden(i))
            act.triggered.connect(
                lambda checked, k=key: self._set_column_visible(k, checked))
        menu.exec(self.list.header().viewport().mapToGlobal(pos))

    def _set_column_visible(self, key: str, visible: bool):
        idx = next(i for i, (k, _t) in enumerate(_LIST_COLS) if k == key)
        self.list.setColumnHidden(idx, not visible)
        # 被隐藏的列若正是当前排序列 → 回落到名称排序
        if not visible and self._sort_key == key:
            self._sort_key, self._sort_desc = "name", False
        self._update_sort_indicator()
        self._reload_sentence_list()

    def _diagnosis_tooltip(self, name: str) -> str:
        m = self._diagnosis.get(name)
        if not m:
            return "（无标注质量诊断：TextGrid/statistics/diagnosis.json 缺失该句）"
        return (f"confidence    {m.get('confidence', '-')}\n"
                f"determinacy   {m.get('determinacy', '-')}\n"
                f"monotonicity  {m.get('monotonicity', '-')}\n"
                f"agreement     {m.get('agreement', '-')}\n"
                f"skipped tokens {m.get('num_skipped_tokens', '-')}")

    def _item_text(self, name: str) -> str:
        """名称列文本：已人工编辑过的句前置 ✓ 标记。"""
        edited = self.project is not None and name in self.project.edited
        return f"✓ {name}" if edited else name

    def _list_item_named(self, name: str):
        return self._items_by_name.get(name)

    def _bind_worker(self):
        if self.worker is None:
            self.worker = InferenceWorker(self.project, self)
            self.worker.sig_progress.connect(self._on_infer_progress)
            self.worker.sig_sentence.connect(self._on_sentence_ready)
            self.worker.sig_game.connect(self._on_game_ready)
            self.worker.sig_failed.connect(self._on_infer_failed)
            self.worker.sig_provider.connect(self._on_provider)
            self.worker.sig_idle.connect(self._on_infer_idle)
        elif self.worker.project is not self.project:
            self.worker.set_project(self.project)
        # 打开工程即预建 ONNX 会话（+跑一次哑推理），把首次 3s 的建会话开销
        # 挪到用户看界面的空闲时间，第一句直接按稳态速度跑。
        self.worker.warmup()
        self._bind_mouth_worker()

    def _bind_mouth_worker(self):
        """口型线程（QThread 本体很轻，会话/缓存只在实际 enqueue 后才有开销）。

        真正的懒加载在 `MouthCurveWorker.run()`（权重缺失即退出）；且只有口型面板**可见**
        时主窗口才会 enqueue → 默认关面板不产生任何口型计算。
        """
        if self.mouth_worker is None:
            self.mouth_worker = MouthCurveWorker(self.project, self)
            self.mouth_worker.sig_progress.connect(self._on_mouth_progress)
            self.mouth_worker.sig_curve.connect(self._on_curve_ready)
            self.mouth_worker.sig_failed.connect(self._on_mouth_failed)
            self.mouth_worker.sig_idle.connect(self._on_mouth_idle)
        elif self.mouth_worker.project is not self.project:
            self.mouth_worker.set_project(self.project)

    def _is_ready(self, name: str) -> bool:
        return inference_ready(self.project, name)

    # ================= 句子加载 =================
    def _update_navigation(self):
        row = self.list.indexOfTopLevelItem(self.list.currentItem())
        self.prev_btn.setEnabled(row > 0)
        self.next_btn.setEnabled(0 <= row < self.list.topLevelItemCount() - 1)

    def _step_sentence(self, step: int):
        row = self.list.indexOfTopLevelItem(self.list.currentItem()) + step
        if 0 <= row < self.list.topLevelItemCount():
            item = self.list.topLevelItem(row)
            self.list.setCurrentItem(item)
            self.list.scrollToItem(item)

    def _on_select_sentence(self):
        if self._switching:
            return
        self._update_navigation()
        items = self.list.selectedItems()
        if not items:
            self._pending_load = None
            return
        name = items[0].data(0, Qt.UserRole)
        if name == self._current:
            self._pending_load = None
            return
        if self._dragging():
            self.list.setCurrentItem(self._list_item_named(self._current))
            self.statusBar().showMessage("请先完成拖动", 3000)
            return
        self.tier_bar.finish_inline()
        self._load_sentence(name)

    def _cancel_switch(self):
        if self._pending_load:
            self._pending_load = None
            self.list.setCurrentItem(self._list_item_named(self._current))

    def _load_sentence(self, name: str):
        if self._pending_load and self._pending_load.name == name:
            return
        self.audio.stop()
        self._pending_load = SentenceLoader(self.project, name, self._classifier, self._curve_visible())
        self.statusBar().showMessage(f"正在切换到 {name}…", 3000)
        self._continue_switch()

    def _continue_switch(self, *, discard=False):
        if not self._pending_load or self._load_worker or self._save_worker:
            return
        # 仅停留位置变化可以合并，切句前的标注和复选框必须先写成功。
        if not discard and (self._progress_dirty or self._project_dirty or (self.editor and self.editor.dirty)):
            self._autosave()
            return
        self._load_worker = self._pending_load
        self._load_worker.finished.connect(self._sentence_loaded)
        self._load_worker.start()

    def _sentence_loaded(self):
        job = self._load_worker
        self._load_worker = None
        if job is not self._pending_load:
            self._continue_switch()
            return
        if self._dragging() or self.tier_bar._editing is not None:
            self._cancel_switch()
            return
        name = job.name
        if job.error:
            error = job.error
            if isinstance(error, DamagedFile):
                try:
                    if self._recover(error):
                        self._phone_lists.pop(name, None)
                        self._pending_load = None
                        self._load_sentence(name)
                        return
                except Exception as recovery_error:
                    error = recovery_error
            self._cancel_switch()
            self._log(f"加载失败 {name}: {error}")
            QMessageBox.warning(self, "加载失败", f"{name}: {error}")
            return
        self._pending_load = None
        data = job.data
        self._samples, self._sr = job.samples, job.sr
        self._recording = job.recording
        self.audio.load(job.samples, job.sr)
        self.state.set_duration(len(job.samples) / job.sr)
        self.wave.set_audio(job.samples, job.sr)
        self.view.set_audio(job.samples, job.sr)
        self._set_play_pos(0.0)
        self._current = name
        self.editor = EditModel(data)
        self._initial_game = bool(self.worker and not self.project.is_refurbish
                                  and not data.notes and not data.game_required)
        for v in (self.view, self.spec_view, self.wave, self.curve):
            v.set_model(self.editor)
        self.tier_bar.set_model(self.editor)
        self.view.set_f0(*job.f0)
        self._set_curve(*job.curve)
        self._update_label()
        self._timer.start()
        self.statusBar().showMessage(name, 2000)
        if self.project.last_sentence != name:
            self.project.last_sentence = name
            self._position_dirty = True
            self._schedule_autosave()
        self._request_spectrum()
        for message in job.warnings:
            self._log(message)
        if self.worker and (job.f0[0] is None or self._initial_game):
            self.worker.enqueue([name], front=True, skip_cached=False)
        if self._curve_visible() and self._curve is None:
            self._enqueue_mouth([name], front=True)

    def _request_spectrum(self):
        self.spec = None
        for v in (self.view, self.spec_view):
            v.set_spec(None)
        self._pending_spec = None
        if self._samples is not None and self.app_settings.spec_panel:
            self._pending_spec = SpectrumWorker(self.project, self._current, self.app_settings,
                                                recording=self._recording, samples=self._samples, sr=self._sr)
            if not self._spec_worker:
                self._start_spectrum(self._pending_spec)

    def _start_spectrum(self, job):
        self._spec_worker = job
        job.sig_ready.connect(self._spectrum_ready)
        job.finished.connect(self._spectrum_finished)
        job.start()

    def _spectrum_ready(self, job):
        if job is self._pending_spec:
            self.spec = job.spec
            for v in (self.view, self.spec_view):
                v.set_spec(self.spec)

    def _spectrum_finished(self):
        job = self._spec_worker
        self._spec_worker = None
        if job is not self._pending_spec:
            if self._pending_spec:
                self._start_spectrum(self._pending_spec)
            return
        self._pending_spec = None
        if job.error:
            what = "写入频谱缓存" if self.spec is not None else "加载频谱"
            self.statusBar().showMessage(f"{what}失败：{job.error}", 6000)
            return
        # 仅预读显示顺序中的下一句，不串联预读整个工程。
        if self.app_settings.spec_panel and not self._pending_load:
            row = self.list.indexOfTopLevelItem(self.list.currentItem())
            if 0 <= row < self.list.topLevelItemCount() - 1:
                name = self.list.topLevelItem(row + 1).data(0, Qt.UserRole)
                self._start_spectrum(SpectrumWorker(self.project, name, self.app_settings))

    # ================= 口型（R3MOE）=================
    def _curve_visible(self) -> bool:
        return bool(self.app_settings and self.app_settings.curve_panel)

    def _set_curve(self, curve, fps: float = CURVE_FPS) -> None:
        self._curve = curve
        self.curve.set_curve(curve, fps)

    def _load_curve(self, name: str) -> None:
        """切句：缓存命中直接用；缺缓存且口型面板可见 → 交给后台现算并写缓存。

        面板默认关 → 不打扰（不开面板不算口型）。
        """
        self._set_curve(None)
        if self.project is None or not self._curve_visible():
            return
        try:
            self._set_curve(*read_curve(self.project, name))
        except Exception as e:
            self._log(f"口型缓存损坏 {name}: {e}（将重算）")
        if self._curve is None:
            self._enqueue_mouth([name], front=True)

    def _enqueue_mouth(self, names, front: bool = False) -> int:
        if self.project is None:
            return 0
        if self.mouth_worker is None:
            self._bind_mouth_worker()
        if self.mouth_worker is None:      # 绑定被禁用（异常）→ 静默跳过
            return 0
        n = self.mouth_worker.enqueue(names, front=front)
        if n:
            self.statusBar().showMessage(f"正在计算口型（{n} 句）…")
        return n

    def _on_mouth_progress(self, name: str, done: int, total: int, project=None):
        if project is not None and project is not self.project:
            return
        self.statusBar().showMessage(f"计算口型 {name}（{done}/{total}）")

    def _on_curve_ready(self, name: str, curve, fps: float, context=None):
        if context is not None and (context.project is not self.project or not context.current()):
            return
        if name == self._current:
            self._set_curve(curve, fps)

    def _on_mouth_failed(self, name: str, err: str, context=None):
        if context is not None and context.project is not self.project:
            return
        self._log(f"口型计算失败 {name}: {err}")
        self.statusBar().showMessage(f"口型计算失败：{err}", 6000)

    def _on_mouth_idle(self, project=None):
        if project is not None and project is not self.project:
            return
        self.statusBar().showMessage("口型计算完成", 5000)
        self._log("口型计算完成")

    def _batch_mouth(self):
        """菜单「计算所有文件口型」：后台批量算出全部句的口型并缓存（进度到状态栏）。"""
        if self.project is None or not self._sentences:
            self.statusBar().showMessage("没有打开工程，无法计算口型", 4000)
            return
        if not MOUTH_MODEL.exists():
            QMessageBox.information(
                self, "缺少口型模型",
                "未找到口型模型权重：\n"
                f"{MOUTH_MODEL}\n\n"
                "R3MOE 权重（opec.onnx）需自行从上游项目获取后放到该路径：\n"
                "https://github.com/KakaruHayate/R3MOE\n"
                "（本软件不打包该权重；详见 README「模型放置」一节）")
            return
        n = self._enqueue_mouth(self._sentences)
        self.statusBar().showMessage(
            f"已加入口型计算队列：{n} 句" if n else "所有句的口型缓存都已存在")

    def _read_work(self, name: str) -> SentenceData | None:
        try:
            return read_work(self.project, name)
        except DamagedFile as error:
            if not self._recover(error):
                raise
            self._phone_lists.pop(name, None)
            return read_work(self.project, name)

    def _sentence_data(self, name: str) -> SentenceData:
        return sentence_data(self.project, name, self._classifier, self._read_work(name))

    def _load_f0(self, name: str):
        try:
            self.view.set_f0(*read_f0(self.project, name))
        except Exception as e:
            self._log(f"F0 缓存损坏 {name}: {e}")
            self.view.set_f0(None)

    # ================= 顶部层信息栏 =================
    def _update_label(self):
        self._update_tier_bar()

    def _update_game_lock(self):
        busy = self._initial_game or self._current in self._game_pending
        required = bool(self.editor and self.editor.data.game_required)
        enabled = not (busy or required)
        self.game_btn.setEnabled(bool(self.editor and self.editor.phones and not busy))
        self.game_btn.setText("推理中…" if busy else "重跑 GAME")
        self.game_message.setText("GAME 正在生成音符…" if busy else "ph_num 已更改，请重跑 GAME 后继续编辑音符")
        self.game_message.setVisible(not enabled)
        if not enabled:
            self.state.sel_note = -1
        if self.view.isEnabled() != enabled:
            self.view.setEnabled(enabled)
            self.view.follow_pitch()

    def _update_tier_bar(self):
        if self.view._drag is None:  # 拖动音符时等松手再锁定，避免丢失释放事件
            self._update_game_lock()
        for action in (self.a_tg, self.a_current_ds):
            action.setEnabled(bool(self.project and self.editor and self.editor.phones))
        if self.editor is None:
            for r in self.tier_bar.rows:
                r.items = []
            self.tier_bar.update()
            return
        groups = group_intervals(self.editor.phones, self.editor.data.ph_num)
        for name, items in (("texts", self.editor.texts), ("words", self.editor.words),
                            ("ph_num", groups)):
            self.tier_bar.set_tier(name, [a for a, _b, _m in items],
                                   [b for _a, b, _m in items],
                                   [m for _a, _b, m in items])
        self.tier_bar.set_phones(self.editor.phones)
        self.tier_bar.set_sel_phone(self.state.sel_phone)
        self.tier_bar.update()

    def _on_tier_phone_selected(self, idx: int):
        # 层信息栏负责选中，画布继续处理音素编辑快捷键。
        (self.view if self.view.isVisible() and self.view.isEnabled() else self.spec_view).setFocus()
        for v in (self.view, self.spec_view, self.wave):
            v.update()
        if 0 <= idx < len(self.editor.phones):
            s, e, m = self.editor.phones[idx]
            self.statusBar().showMessage(f"选中音素 [{idx + 1}] {m or '·'} {s:.3f}–{e:.3f}")

    def _on_tier_item_selected(self, tier: str, idx: int):
        """层信息栏里选中 words / texts 条目 → 刷新视图与状态栏
        （Delete / Ctrl+D / Ctrl+R 跟着**最近一次**的选择走）。"""
        if self.editor is None:
            return
        (self.view if self.view.isVisible() and self.view.isEnabled() else self.spec_view).setFocus()
        for v in (self.view, self.spec_view, self.wave):
            v.update()
        if tier == "ph_num":
            count = self.editor.data.ph_num[idx]
            self.statusBar().showMessage(f"ph_num [{idx + 1}] {count} 个音素，拖动新增分组，Ctrl+拖动调整两组，拖至归零删除该组")
            return
        items = self.editor.words if tier == "words" else self.editor.texts
        if 0 <= idx < len(items):
            s, e, m = items[idx]
            kind = "词" if tier == "words" else "短语"
            self.statusBar().showMessage(
                f"选中{kind} [{idx + 1}] {m or '·'} {s:.3f}–{e:.3f}（Ctrl+D 复制 / Ctrl+R 重命名 / Delete 删除）")

    def _on_view_selection(self):
        """画布上选了音素 / 音符 → 刷新层信息栏（words / texts 的选中已在画布按下时作废）。"""
        self._update_tier_bar()

    # ================= 编辑与自动保存 =================
    def _on_edited(self):
        self._cancel_switch()
        self._phone_lists.pop(self._current, None)
        if self.editor is not None and self.project and not self.project.is_refurbish:
            sync_word_marks(self.editor)  # CSV 的 word_seq 是歌词，始终保留原文
        self._update_tier_bar()
        self._refresh_views()
        self._edit_revision += 1
        self._schedule_autosave()

    def _schedule_autosave(self):
        if self.project is None or self._autosave_due:
            return
        now = round(monotonic() * 1000)
        if not self._autosave_timer.isActive():
            self._save_deadline = now + AUTOSAVE_MS + DEBOUNCE_MS
            self._autosave_timer.start(AUTOSAVE_MS)
        elif self._autosave_timer.remainingTime() < DEBOUNCE_MS and now < self._save_deadline:
            # 到点前仍在快速修改，等短暂停顿再取快照，连续编辑最多再等 250 ms。
            self._autosave_timer.start(min(DEBOUNCE_MS, self._save_deadline - now))

    def _dragging(self):
        return any(v._drag is not None for v in
                   (self.tier_bar, self.view, self.spec_view, self.wave, self.curve))

    def _drag_finished(self):
        if self._initial_after_drag is not None:
            result = self._initial_after_drag
            self._initial_after_drag = None
            self._on_sentence_ready(*result)
        if self._save_after_drag:
            self._save_after_drag = False
            self._save_project()
        elif self._autosave_due:
            self._autosave()

    def _reset_save_state(self):
        self._autosave_timer.stop()
        self._autosave_due = False
        self._position_dirty = self._progress_dirty = self._project_dirty = False
        self._save_warning.clear()
        self._save_warning.setToolTip("")

    def _new_save(self, *, background):
        project = self.project
        data = self.editor.data if self.editor and self.editor.dirty else None
        progress = self._progress_dirty or self._position_dirty
        if not (data or progress or self._project_dirty):
            return None
        prefs = (self.app_settings, self.app_layout) if self._project_dirty and self._preferences_available else None
        if background:
            # 不复制源 CSV 行索引。进度集合只含句名，用 set.copy 避免逐条深拷贝。
            project = replace(project, edited=project.edited.copy(), excluded=project.excluded.copy(),
                              pitch_excluded=project.pitch_excluded.copy(),
                              languages=copy.deepcopy(project.languages),
                              global_phonemes=project.global_phonemes.copy(), uv_vocab=project.uv_vocab.copy())
            data, prefs = copy.deepcopy(data), copy.deepcopy(prefs)
        job = _SaveWorker(project, data, self._edit_revision, progress, self._project_dirty, prefs)
        self._progress_dirty = self._position_dirty = False
        return job

    def _autosave(self):
        self._autosave_timer.stop()
        self._autosave_due = self._dragging() or self._save_worker is not None
        if self._autosave_due or self.project is None:
            return
        job = self._new_save(background=True)
        if job:
            self._save_worker = job
            job.finished.connect(self._autosave_finished)
            job.start()

    def _autosave_finished(self):
        job = self.sender()
        if not job or job is not self._save_worker:
            return
        self._finish_autosave(job)
        if self._pending_load and not self._load_worker:
            self._autosave_due = False
            if job.error:
                self._autosave_timer.stop()
                choice = self._save_error_choice(job, leaving=True)
                if choice == QMessageBox.Discard:
                    self._reset_save_state()
                    self._continue_switch(discard=True)
                    return
                if choice != QMessageBox.Retry:
                    self._cancel_switch()
                    self._schedule_autosave()
                    return
            self._continue_switch()
        elif self._autosave_due:
            self._autosave()

    def _finish_autosave(self, job):
        self._save_worker = None
        self._apply_save(job)
        if job.error:
            self._schedule_autosave()

    def _wait_for_autosave(self):
        # 离开、手动写入前串行收尾。已排队的 finished 信号会按任务身份去重。
        job = self._save_worker
        if job:
            job.wait()
            self._finish_autosave(job)
            if self._autosave_due:
                self._autosave_due = False
                self._schedule_autosave()

    def _apply_save(self, job):
        if job.sentence_saved:
            name = job.data.name
            self._phone_lists.pop(name, None)
            self._update_progress(mark_edited={name})
            if job.revision == self._edit_revision:
                self.editor.dirty = False
                self._queue_initial_game(job.data)
        if job.error:
            self._progress_dirty |= job.progress
            self._save_warning.setText("保存失败，正在重试")
            self._save_warning.setToolTip(job.message)
            self.statusBar().showMessage(job.message.replace("\n", "  "))
        else:
            self._project_dirty = False
            if self._save_warning.text():
                self.statusBar().showMessage("重试成功，修改已保存", 4000)
                self._save_warning.clear()
                self._save_warning.setToolTip("")

    def _save_current(self, *, full=False, leaving=False) -> bool:
        """显式操作等当前写入完成，再保存最新提交。仅在离开时允许明确放弃。"""
        if self.project is None:
            return True
        if self._dragging():
            self.statusBar().showMessage("请先完成拖动", 3000)
            return False
        if self._current:
            self._cancel_switch()
        self.tier_bar.finish_inline()
        self._wait_for_autosave()
        self._autosave_timer.stop()
        self._autosave_due = False
        if full:
            self._capture_layout()
            self._project_dirty = True
        while True:
            job = self._new_save(background=False)
            if not job:
                return True
            job.run()
            self._apply_save(job)
            if not job.error:
                return True
            choice = self._save_error_choice(job, leaving=leaving)
            if choice == QMessageBox.Retry:
                continue
            if leaving and choice == QMessageBox.Discard:
                self._reset_save_state()
                return True
            self._schedule_autosave()
            return False

    def _save_error_choice(self, job, *, leaving):
        message = job.message
        if isinstance(job.error, DamagedFile):
            try:
                if self._recover(job.error):
                    return QMessageBox.Retry
            except Exception as recovery_error:
                message += f"\n恢复失败：{recovery_error}"
        buttons = QMessageBox.Retry | QMessageBox.Cancel
        if leaving:
            buttons |= QMessageBox.Discard
            message += "\n\n取消将保留当前编辑并自动重试。放弃将继续离开，未保存的更改可能丢失。"
        return QMessageBox.warning(self, "保存失败", message, buttons, QMessageBox.Cancel)

    def _queue_initial_game(self, data):
        if (self.worker is not None and not self.project.is_refurbish
                and not data.notes and not data.game_required and data.phones):
            self.worker.enqueue([data.name], front=True, skip_cached=False)
            if data.name == self._current:
                self._initial_game = True
                self._update_game_lock()

    def _update_progress(self, *, mark_edited=()):
        """只更新刚写入的行，统计进度时不遍历 Qt 控件。"""
        total = self.list.topLevelItemCount()
        done = 0
        if self.project is not None:
            self.project.edited.update(mark_edited)
            for name in mark_edited:
                it = self._list_item_named(name)
                if it is not None:
                    it.setText(0, self._item_text(name))
                    for c in range(len(_LIST_COLS)):
                        it.setForeground(c, QColor(Qt.gray))
            done = len(self.project.edited.intersection(self._items_by_name))
        pct = (done * 100.0 / total) if total else 0.0
        self.progress_bar.setRange(0, max(1, total))    # 0 句时不进「忙碌」态
        self.progress_bar.setValue(done)
        self.progress_label.setText(f"{done}/{total} · {pct:.0f}%")

    def _refresh_views(self):
        for v in (self.view, self.spec_view, self.wave, self.curve):
            v.update()

    def _undo(self):
        if self.editor and self.editor.undo():
            self._refresh_views()
            self._on_edited()

    def _redo(self):
        if self.editor and self.editor.redo():
            self._refresh_views()
            self._on_edited()

    # ================= 设置/视图 =================
    def _on_cmap_action(self):
        act = self.sender()
        self._set_cmap(act.data())

    def _set_cmap(self, name: str):
        if name not in CMAPS:
            return
        for v in (self.view, self.spec_view):
            v.set_cmap(name)
        for act in self._cmap_group.actions():
            if act.data() == name:
                act.setChecked(True)
        # 配色是**软件级**设置：无工程也记住（换工程不丢）
        if self.app_settings.spectrum_preset != name:
            self.app_settings.spectrum_preset = name
            self._save_preferences()

    def _fit_view(self):
        self.state.fit()
        self._refresh_views()

    def _zoom(self, factor: float):
        for v in (self.view, self.wave):
            self.state.zoom(factor, v.plot_w() / 2, v.plot_w())
        self._refresh_views()

    def _sync_viewport(self):
        """任一面板缩放/平移/改音高行高/拖动边界 → 其余面板同步刷新（消除割裂感）。

        注意：必须重读 phones 数据（不能只 update 重绘），否则拖动过程中
        层信息条会停留在旧边界上 —— 表现为「松手后才同步」。
        """
        self._update_tier_bar()
        drag = self.tier_bar._drag
        if drag and drag["tier"] in ("words", "texts"):
            # 只有缺少有效 ph_num 的旧标注会按词边界生成钢琴窗标签。
            groups = self.editor.data.ph_num
            if drag["tier"] == "words" and (not groups or len(groups) != sum(
                    not n.slur for n in self.editor.notes)):
                self.view.update()
            return
        self._refresh_views()

    def _on_cursor_moved(self, t: float):
        """任一面板的鼠标光标时间变化 → 广播给所有面板，让竖直虚线落在同一竖线上。

        只重绘时间真的变了的面板（发信者自身值未变，不重复重绘）。
        """
        for v in (self.view, self.spec_view, self.wave, self.curve):
            v._apply_cursor_t(t)

    def _reset_panes(self):
        h = max(3, self.panes.height())
        n = self.panes.count()
        if n == 0:                      # 全部面板都关：没有面板可分配高度
            return
        if n >= 4:
            # 四面板（含口型）：按面板角色分权重，波形/口型窄、钢琴卷帘宽
            wmap = {"wave": 0.16, "roll": 0.42, "curve": 0.19, "spec": 0.23}
            vis = _panel_visibility(self.app_settings)
            order = list(self.app_settings.panel_order) if self.app_settings else list(PANE_KEYS)
            self.panes.setSizes([max(1, int(h * wmap[k]))
                                 for k in order if k in wmap and vis[k]])
        elif n == 3:
            # 三面板默认按「波形窄 / 钢琴卷帘宽 / 频谱可拉小」分配
            self.panes.setSizes([int(h * 0.22), int(h * 0.50), int(h * 0.28)])
        elif n == 2:
            # 关掉波形面板时的两面板布局：钢琴卷帘占大头
            self.panes.setSizes([int(h * 0.28), int(h * 0.72)])
        else:
            self.panes.setSizes([h])

    def _on_wave_toggle(self, checked: bool):
        """「音符波形」开关：钢琴卷帘里音符组下方的波形包络（**软件级**设置，换工程不丢）。"""
        self.view.set_wave(checked)
        if self.app_settings.wave_show != bool(checked):
            self.app_settings.wave_show = bool(checked)
            self._save_preferences()
        self.statusBar().showMessage(f"音符波形已{'开启' if checked else '关闭'}", 4000)

    def _on_wave_panel_toggle(self, checked: bool):
        """独立波形面板开关（保留原入口，转调通用实现）。"""
        self._on_panel_visibility("wave", checked)

    def _on_panel_visibility(self, key: str, checked: bool):
        """各面板显隐开关（「显示」菜单与 设置→「面板」页同一份**软件级**设置）。

        只把面板按新顺序重新挂进 / 摘出 QSplitter（不重建 widget），
        故已加载的频谱 / 音符 / 播放头都保留、时间轴也不变。
        """
        was = bool(getattr(self.app_settings, _PANEL_ATTR[key], True))
        setattr(self.app_settings, _PANEL_ATTR[key], bool(checked))   # 无工程也记住
        self._save_preferences()
        self._apply_panes()
        # 刚打开口型面板且当前句还没缓存 → 立即补算当前句
        if key == "curve" and checked and not was and self._current:
            self._load_curve(self._current)
        if key == "spec" and checked and not was and self.spec is None:
            self._request_spectrum()
        self.statusBar().showMessage(
            f"{_PANEL_TITLE[key]}已{'显示' if checked else '隐藏'}", 4000)

    def _sync_panel_actions(self):
        """「显示」菜单勾选态跟着**软件级**设置走（启动即生效，无工程也同步）。"""
        st = self.app_settings
        for k, act in (("wave", self.act_wave_panel), ("roll", self.act_roll_panel),
                       ("curve", self.act_curve_panel), ("spec", self.act_spec_panel)):
            act.setChecked(bool(getattr(st, _PANEL_ATTR[k], True)))
        self.act_curve_fit.setChecked(bool(getattr(st, "curve_autoscale", True)))

    def _on_curve_autoscale(self, checked: bool):
        """「显示 → 口型按峰值自适应高度」：与 设置→「面板」页里那一项是同一份设置。"""
        self.app_settings.curve_autoscale = bool(checked)
        self._save_preferences()
        self.curve.set_autoscale(checked)
        self.statusBar().showMessage(
            "口型纵轴：按当前句峰值自适应高度" if checked
            else "口型纵轴：绝对标尺（0 = 闭嘴 / 1 = 最大张口）", 4000)

    def _apply_curve_options(self):
        """把**软件级**设置里口型面板的显示选项（纵轴自适应）推给口型画布。"""
        st = self.app_settings
        self.curve.set_autoscale(bool(st.curve_autoscale) if st is not None else True)

    def _apply_panes(self):
        """按设置的**上下顺序**重建面板的挂载（默认 波形 → 钢琴卷帘 → 口型 → 频谱）。

        - 顺序来自 ProjectSettings.panel_order（设置 →「面板」页可自由调整，由上到下）；
        - 各面板都有显隐开关（wave_panel / roll_panel / curve_panel / spec_panel，
          「显示」菜单同源），关掉的面板自动从顺序里跳过；全关时面板区为空
          （都要能关，不做强制兜底）；
        - 不重建 widget：只把面板按新顺序挂回 / 摘出 QSplitter（摘除用 setParent(None)），
          所以已加载的 spec / model / f0 / 播放头都保留，时间轴也不变。
        """
        st = self.app_settings                      # 软件级设置（无工程也生效）
        order = list(st.panel_order) if st is not None else list(PANE_KEYS)
        vis = _panel_visibility(st)
        widgets = {"wave": self.wave, "roll": self.roll_panel,
                   "curve": self.curve, "spec": self.spec_view}
        shown = [k for k in order if k in widgets and vis[k]]
        # 先全部摘下，再按新顺序挂回（addWidget 只会追加，顺序不对会导致面板错位）
        for w in widgets.values():
            if w.parent() is self.panes:
                w.setParent(None)
        for k in shown:
            self.panes.addWidget(widgets[k])
        for k, w in widgets.items():
            w.setVisible(k in shown)
        self._reset_panes()
        self._refresh_views()
        self._sync_viewport()

    def _capture_layout(self):
        """记下当前布局（面板长宽 + 钢琴窗行高与纵中心）。

        Write进 **软件级** `self.app_layout`（app_settings.json 的 layout 段）——
        面板参数跟着软件走，换工程不丢；无工程时也记录（下次启动照此恢复）。
        """
        self.app_layout.update({
            "main_sizes": [int(v) for v in self.main_split.sizes()],
            "panes_sizes": [int(v) for v in self.panes.sizes()],
            "panes_count": int(self.panes.count()),
            "piano_row_h": float(self.view.KEY_H),
            "piano_center": float(self.view.pitch_center),
        })

    def _restore_layout(self):
        """恢复软件级记忆的布局；面板数不匹配（本次改了波形面板显隐）→ 退回默认分配。"""
        lay = dict(self.app_layout or {})
        ps = lay.get("panes_sizes")
        if isinstance(ps, (list, tuple)) and len(ps) == self.panes.count():
            self.panes.setSizes([max(1, int(v)) for v in ps])
        else:
            self._reset_panes()
        ms = lay.get("main_sizes")
        if isinstance(ms, (list, tuple)) and len(ms) == self.main_split.count():
            self.main_split.setSizes([max(1, int(v)) for v in ms])
        self.view.set_pitch_view(row_h=lay.get("piano_row_h"),
                                 center=lay.get("piano_center"))

    def _about(self):
        sections = (
            ("定位与播放", (
                ("单击时间区域", "播放头移到点击处并暂停"),
                ("双击波形、口型或频谱", "从点击处播放到视窗右端"),
                ("双击钢琴窗空白或 ph_num", "从点击处播放到视窗右端"),
                ("空格", "从定位点播放或停止"),
                ("右键试听", "在频谱、口型或钢琴窗空白处试听音素"),
                ("上一个 / 下一个", "按左侧列表的显示顺序切句"),
            )),
            ("钢琴卷帘 · 音符编辑", (
                ("选中后 Tab / Shift+Tab", "下一个 / 上一个音符，跳过休止符"),
                ("双击音符（十字光标）", "在点击处切分，后半段设为连音"),
                ("拖动音符 / 左右边界", "调整音高 / 时长"),
                ("↑ / ↓", "升高或降低 1 个半音"),
                ("Shift+↑ / Shift+↓", "升高或降低 10 音分"),
                ("右键音符", "切分、合并、设置连音或无声"),
            )),
            ("词与音素 · 连续输入", (
                ("双击 words 或 phones", "原位编辑并选中原名"),
                ("单击音素名", "点面板顶部或音符下方的音素名，在 phones 行改名"),
                ("Tab / Shift+Tab", "保存并转到同层下一项或上一项"),
                ("Enter / Esc", "确认 / 取消改名，已切开的区间保留"),
                ("Ctrl+单击 / Alt+单击", "点词层虚线或音素，切开并编辑左侧 / 右侧"),
                ("右键 SP 或 AP", "互换，或在点击处切为 SP | AP 或 AP | SP"),
                ("Ctrl+R / Ctrl+D / Delete", "改名 / 复制 / 删除。词和音素也可右键删除"),
            )),
            ("边界与分组 · ph_num", (
                ("拖动 phones 边界", "调整音素时长，对齐的边界跟随"),
                ("拖动 words 边界", "吸附到音素分界，调整相邻词"),
                ("拖动 ph_num 边界", "在新旧边界之间新增一组"),
                ("Ctrl+拖动分组边界", "重新分配相邻两组的音素"),
                ("将分组拖到零", "删除该组，音素并入邻组"),
                ("钢琴窗右下角「重跑 GAME」", "分组变化后，重跑成功即可解锁钢琴窗"),
            )),
            ("视图与常用操作", (
                ("滚轮 / 中键拖动", "左右滚动时间轴 / 平移画布"),
                ("Shift+滚轮", "在钢琴窗上下滚动"),
                ("Ctrl+滚轮", "缩放时间轴"),
                ("Alt+滚轮", "调整波形大小、频谱亮度或钢琴窗行高"),
                ("Z", "显示整句"),
                ("Ctrl+N / Ctrl+O / Ctrl+S", "新建 / 打开 / 保存工程"),
                ("打开 transcriptions.csv", "工程保存在同目录的 refurbish 文件夹"),
                ("自动保存", "有改动时约每 5 秒在后台保存，拖动时等松手"),
                ("Ctrl+Z / Ctrl+Y", "撤销 / 重做，Ctrl+Shift+Z 也可重做"),
            )),
            ("批量替换与导出", (
                ("工具 → 批量替换音素", "用空格分隔连续音素，两边数量须相同"),
                ("替换范围", "可选当前句或整个工程，只有当前句能撤销"),
                ("列表复选框", "取消采用会同时取消用于音高，可单独勾回"),
                ("导出 CSV", "勾选「采用」的句子 → transcriptions-export.csv"),
                ("导出音高训练 CSV", "勾选「用于音高」的句子 → transcriptions-pitch.csv"),
                ("TextGrid / .ds", "导出当前句或批量导出全部句子"),
            )),
        )
        dialog = QDialog(self)
        dialog.setWindowTitle("DS-Labeler 操作与快捷键")
        grid = QGridLayout(dialog)
        grid.setContentsMargins(20, 18, 20, 16)
        grid.setHorizontalSpacing(28)
        grid.setVerticalSpacing(18)
        for i, (title, rows) in enumerate(sections):
            group = QGridLayout()
            group.setHorizontalSpacing(14)
            group.setVerticalSpacing(6)
            group.setColumnMinimumWidth(0, 158)
            group.setColumnStretch(1, 1)
            heading = QLabel(title)
            heading.setStyleSheet(f"color: {th.ACCENT}; font-size: 14px; font-weight: bold;")
            group.addWidget(heading, 0, 0, 1, 2)
            for row, (keys, action) in enumerate(rows, 1):
                group.addWidget(QLabel(keys), row, 0)
                group.addWidget(QLabel(action), row, 1)
            grid.addLayout(group, i // 2, i % 2)
        grid.addWidget(QLabel(f"DS-Labeler  ·  {BUILD}"), 3, 0)
        close = QPushButton("关闭")
        close.clicked.connect(dialog.accept)
        grid.addWidget(close, 3, 1, Qt.AlignRight)
        dialog.exec()
        dialog.deleteLater()

    # ================= 后台推理回调 =================
    def _on_infer_progress(self, name: str, done: int, total: int, project=None):
        if project is not None and project is not self.project:
            return
        self.statusBar().showMessage(f"预处理 {name}（{done}/{total}）")

    def _on_sentence_ready(self, name: str, data: SentenceData, context=None):
        # 注意：预处理完成**不**标记 ✓（那是「人工编辑过」的标记）；进度看状态栏即可
        if name != self._current or (context is not None and context.project is not self.project):
            return
        if self._dragging():
            self._initial_after_drag = (name, data, context)
            return
        if context is not None and not context.current():
            self._on_infer_failed(name, "录音已更换，未应用预处理结果")
            return
        self._initial_game = False
        # 首次 GAME 只补音符，保留层信息栏、画布共用的编辑器及撤销栈。
        if (self.editor and not self.editor.notes and not self.editor.dirty and data.notes
                and not self.editor.data.game_required
                and self.editor.data.to_dict()["phones"] == data.to_dict()["phones"]
                and self.editor.data.ph_num == data.ph_num):
            self.editor.notes = data.notes
            self.editor.data.game_required = data.game_required
            self._refresh_views()
        self._update_game_lock()
        self._load_f0(name)

    def _rerun_game(self):
        if (self.editor is None or not self.editor.phones or self.worker is None
                or self._initial_game or self._current in self._game_pending or self._dragging()):
            return
        self._cancel_switch()
        self.tier_bar.finish_inline()
        self._game_pending.add(self._current)
        self._update_game_lock()
        self.statusBar().showMessage(f"正在按当前边界重跑 GAME：{self.editor.name}")
        try:
            self.worker.rerun_game(self.editor.data)
        except Exception as e:
            self._on_infer_failed(self._current, f"GAME: {e}")

    def _on_game_ready(self, snapshot: SentenceData, notes, context=None):
        if context is not None and context.project is not self.project:
            return
        if snapshot.name not in self._game_pending:
            return
        if context is not None and not context.current():
            self._on_infer_failed(snapshot.name, "GAME: 录音已更换，未应用推理结果")
            return
        self._game_pending.discard(snapshot.name)
        if (self.editor is None or self._current != snapshot.name or self._pending_load or self._dragging()
                or self.editor.data.to_dict() != snapshot.to_dict()):
            self._update_game_lock()
            self.statusBar().showMessage(f"{snapshot.name} 已切换或修改，未应用 GAME 结果", 5000)
            return
        before = self.editor.snapshot()
        self.editor.notes = notes
        self.editor.data.game_required = False
        if self.editor.commit_snapshot("重跑 GAME", before):
            self.state.sel_note = -1
            self._on_edited()
        else:
            self._update_game_lock()
        self.statusBar().showMessage(f"GAME 完成：{snapshot.name}，{len(notes)} 个音符", 5000)

    def _on_infer_failed(self, name: str, err: str, context=None):
        if context is not None and context.project is not self.project:
            return
        self._log(f"推理失败 {name}: {err}")
        if err.startswith("GAME:"):
            self._game_pending.discard(name)
        if name == self._current:      # GAME 失败不影响已算出的 RMVPE 曲线
            self._initial_game = False
            self._update_game_lock()
            self._load_f0(name)
        self.statusBar().showMessage(f"推理失败 {name}: {err}")

    def _on_provider(self, provider: str):
        self.statusBar().showMessage(f"推理设备：{provider}")

    def _on_infer_idle(self, failed: int, project=None):
        if project is not None and project is not self.project:
            return
        msg = "后台预处理完成"
        if failed:
            msg = f"后台预处理结束，{failed} 句推理失败。详情见 {self.project.work_dir / 'run.log'}"
        self.statusBar().showMessage(msg)
        self._log(msg)

    def _batch_infer(self):
        if self.project is None or self.worker is None:
            return
        missing = [s for s in self._sentences if not self._is_ready(s)]
        n = self.worker.enqueue(missing)
        if (n and self._current in missing and self.editor
                and not self.project.is_refurbish and not self.editor.notes
                and not self.editor.data.game_required):
            self._initial_game = True
            self._update_game_lock()
        self.statusBar().showMessage(f"已加入预处理队列：{n} 句")

    def _rerun_current(self):
        """刷新 F0；标准工程还按当前边界重跑 GAME，保留手工标注。"""
        if self.project is None or self.worker is None or not self._current:
            return
        self._cancel_switch()
        name = self._current
        what = "F0" if self.project.is_refurbish else "音符与 F0"
        ret = QMessageBox.question(
            self, "重跑当前句", f"将按当前标注重新生成 {name} 的{what}，继续？")
        if ret != QMessageBox.Yes:
            return
        try:
            if not self._save_current():
                return
            (self.project.f0_dir / f"{name}.npz").unlink(missing_ok=True)
        except Exception as e:
            self._log(f"删除缓存失败 {name}: {e}")
            self.statusBar().showMessage(f"刷新 F0 失败：{e}", 5000)
            return
        initial = (not self.project.is_refurbish and self.editor
                   and not self.editor.notes and not self.editor.data.game_required)
        if initial:
            self._initial_game = True
            self._update_game_lock()
        self.worker.enqueue([name], front=True, skip_cached=False)
        if not self.project.is_refurbish and self.editor and not initial:
            self._rerun_game()

    # ================= 批量替换音素 =================
    def _batch_replace(self):
        if self.project is None or self._dragging():
            return
        self._cancel_switch()
        self.tier_bar.finish_inline()
        dialog = QDialog(self)
        dialog.setWindowTitle("批量替换音素")
        form = QFormLayout(dialog)
        form.addRow(QLabel("连续音素用空格分隔，替换前后的音素数量须相同。"))
        find, target = QLineEdit(), QLineEdit()
        form.addRow("查找", find)
        form.addRow("替换为", target)
        scope = QComboBox()
        if self.editor:
            scope.addItem("当前句", False)
        scope.addItem("整个工程（仅当前句可撤销）", True)
        form.addRow("范围", scope)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        submit = buttons.button(QDialogButtonBox.Ok)
        submit.setText("替换")
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)

        def validate():
            old, new = find.text().split(), target.text().split()
            submit.setEnabled(bool(old) and len(old) == len(new) and old != new)

        find.textChanged.connect(validate)
        target.textChanged.connect(validate)
        validate()
        accepted = dialog.exec() and submit.isEnabled()
        old, new = find.text().split(), target.text().split()
        whole = scope.currentData()
        dialog.deleteLater()
        if not accepted:
            return
        self._wait_for_autosave()
        changed = 0
        saved_names = set()
        try:
            items = self._export_items() if whole else [self.editor.data]
            for data in items:
                marks = [m for _, _, m in data.phones]
                i = n = 0
                while i <= len(marks) - len(old):
                    if marks[i:i + len(old)] != old:
                        i += 1
                        continue
                    marks[i:i + len(old)] = new
                    i += len(old)
                    n += 1
                if not n:
                    continue
                updated = replace(data, phones=[(s, e, m) for (s, e, _), m in zip(data.phones, marks)])
                if not self.project.is_refurbish:
                    sync_word_marks(EditModel(updated))
                self.project.save_sentence(updated)
                changed += n
                self._phone_lists.pop(data.name, None)
                saved_names.add(data.name)
                if self.editor and data is self.editor.data:
                    before = self.editor.snapshot()
                    self.editor.data = updated
                    self.editor.commit_snapshot("批量替换音素", before)
                    self.editor.dirty = False
                    self._update_tier_bar()
                    self._refresh_views()
                self._queue_initial_game(updated)
        except Exception as e:
            QMessageBox.critical(self, "替换已停止", f"已替换 {changed} 处。\n{e}")
            return
        finally:
            if saved_names:
                self._update_progress(mark_edited=saved_names)
                self._progress_dirty = True
                self._save_current()
        if self._progress_dirty:
            return
        self._log(f"批量替换音素 {' '.join(old)} → {' '.join(new)}：共 {changed} 处")
        self.statusBar().showMessage(f"共替换 {changed} 处", 5000)

    # ================= 导出 =================
    def _export_items(self, excluded=()) -> list[SentenceData]:
        if not self._save_current():
            raise ValueError("当前句尚未保存，操作已取消")
        items = []
        for name in self._sentences:
            if name in excluded:
                continue
            data = (self.editor.data if self.editor and name == self.editor.name
                    else self._sentence_data(name))
            if not valid_clip_name(name):
                raise ValueError(f"无效的句名：{name}")
            items.append(data)
        return items

    def _export_current_ds(self):
        if self.project is None or self.editor is None:
            return
        self._cancel_switch()
        data = self.editor.data
        filename, _ = QFileDialog.getSaveFileName(
            self, "导出当前句 .ds 文件", str(self.project.dataset_dir / f"{data.name}.ds"), "DiffSinger (*.ds)")
        if not filename:
            return
        path = pathlib.Path(filename)
        if path.suffix.lower() != ".ds":
            path = pathlib.Path(filename + ".ds")
            if path.exists() and QMessageBox.question(
                    self, "覆盖导出", f"{path} 已存在，将覆盖，继续？") != QMessageBox.Yes:
                return
        try:
            if not self._save_current():
                return
            export_ds(path.parent, [data], self._classifier, f0_dir=self.project.f0_dir,
                      wav_dir=self.project.wav_dir, filename=path.name)
            self._log(f"导出当前句 .ds {data.name} → {path}")
            QMessageBox.information(self, "导出完成", f"已导出当前句到\n{path}")
        except ExportValidationError as e:
            self._show_export_errors(e)
        except Exception as e:
            self._log(f"导出当前句 .ds 失败：{e}")
            QMessageBox.critical(self, "导出失败", str(e))

    def _export_files(self, extension: str):
        if self.project is None or not self._sentences:
            return
        folder = QFileDialog.getExistingDirectory(
            self, f"批量导出 {extension}（每句一个文件）", str(self.project.dataset_dir))
        if not folder:
            return
        out = pathlib.Path(folder)
        try:
            items = self._export_items()
            paths = [out / f"{it.name}.{extension}" for it in items]
            if len(set(paths)) != len(paths) or any(p.is_symlink() for p in paths):
                raise ValueError("输出文件名重复或指向符号链接")
            existing = sum(p.exists() for p in paths)
            if existing and QMessageBox.question(
                    self, "覆盖导出", f"将覆盖 {out} 中已有的 {existing} 个 .{extension} 文件，继续？"
            ) != QMessageBox.Yes:
                return
            if extension == "ds":
                export_ds(out, items, self._classifier, f0_dir=self.project.f0_dir,
                          wav_dir=self.project.wav_dir)
            else:
                for path, data in zip(paths, items):
                    write_edited_textgrid(path, data.phones, data.words, include_texts=False)
            self._log(f"导出 {extension} {len(items)} 句 → {out}")
            QMessageBox.information(self, "导出完成", f"已导出 {len(items)} 个 .{extension} 文件到\n{out}")
        except ExportValidationError as e:
            self._show_export_errors(e)
        except Exception as e:
            self._log(f"导出 {extension} 失败：{e}")
            QMessageBox.critical(self, "导出失败", str(e))

    def _export_csv(self, *, pitch=False):
        if self.project is None:
            return
        excluded = self.project.pitch_excluded if pitch else self.project.excluded
        title = "导出音高训练 CSV" if pitch else "导出 CSV"
        if not any(name not in excluded for name in self._sentences):
            column = "用于音高" if pitch else "采用"
            QMessageBox.information(self, title, f"请先在「{column}」列勾选要导出的句子。")
            return
        filename = "transcriptions-pitch.csv" if pitch else "transcriptions-export.csv"
        path, _ = QFileDialog.getSaveFileName(
            self, title, str(self.project.dataset_dir / filename), "CSV 文件 (*.csv);;所有文件 (*)")
        if not path:
            return
        out = pathlib.Path(path)
        if out.suffix.lower() != ".csv":
            out = pathlib.Path(path + ".csv")
        if out.exists():
            ret = QMessageBox.question(self, "覆盖导出", f"{out} 已存在，将覆盖，继续？")
            if ret != QMessageBox.Yes:
                return
        try:
            items = self._export_items(excluded)
            csv_path = write_csv(out, items, self._classifier)
            self._log(f"{title} {len(items)} 句 → {csv_path}")
            QMessageBox.information(
                self, "导出完成", f"已导出 {len(items)} 句：\n{csv_path}")
        except ExportValidationError as e:
            self._show_export_errors(e)
        except Exception as e:
            self._log(f"{title} 失败：{e}")
            QMessageBox.critical(self, "导出失败", str(e))

    def _show_export_errors(self, error: ExportValidationError):
        detail = [f"● {name}：\n   - " + "\n   - ".join(probs)
                  for name, probs in list(error.problems.items())[:8]]
        count = len(error.problems)
        self._log(f"导出被拒：{count} 句不符合下游规则")
        QMessageBox.critical(self, "导出被拒（数据不合规）",
                             f"{count} 句未通过校验，未写出文件。请先修正再导出。\n\n" + "\n".join(detail))

    # ================= 保存工程（Ctrl+S） =================
    def _save_project(self):
        if self.project is None:
            self.statusBar().showMessage("没有打开工程，无法保存", 4000)
            return False
        if self._dragging():
            self._save_after_drag = True
            self.statusBar().showMessage("将在拖动结束后保存工程")
            return False
        if not self._save_current(full=True):
            return False
        self._log(f"保存工程 {self.project.name}")
        self.statusBar().showMessage(f"已保存工程「{self.project.name}」", 4000)
        return True

    def _export_current_tg(self):
        if self.project is None or self.editor is None:
            return
        self._cancel_switch()
        name = self.editor.name
        filename, _ = QFileDialog.getSaveFileName(
            self, "导出当前句 TextGrid", str(self.project.dataset_dir / f"{name}.TextGrid"),
            "TextGrid (*.TextGrid)")
        if not filename:
            return
        path = pathlib.Path(filename)
        try:
            if not self._save_current():
                return
            write_edited_textgrid(path, self.editor.phones, self.editor.words, self.editor.texts,
                                  include_texts=bool(self.editor.texts))
            self._log(f"写出 TextGrid {name}")
            QMessageBox.information(self, "完成", f"已写出 {path}")
        except Exception as e:
            self._log(f"导出 TextGrid 失败 {name}: {e}")
            QMessageBox.critical(self, "导出失败", str(e))

    # ================= 播放 =================
    def _set_play_pos(self, t: float):
        for v in (self.view, self.spec_view, self.wave, self.curve):
            v.set_play_pos(t)

    def _seek(self, t: float):
        """暂停并记住新起点，空格从这里继续。"""
        if self.audio.playing:
            self.audio.stop()
        self.state.play_start = t
        self._set_play_pos(t)

    def _play_from(self, t: float):
        self.state.play_start = t
        self._play_range(t, self.state.t0 + self.state.span)

    def _play_range(self, t0: float, t1: float):
        self.audio.play_range(t0, t1)
        self._set_play_pos(t0)
        self._timer.start()

    def _toggle_play(self):
        t0, t1 = self.state.t0, self.state.t0 + self.state.span
        start = self.state.play_start
        if self.audio.playing:
            self.audio.stop()
            if start is not None:
                self._set_play_pos(start)
            return
        if start is not None and t0 <= start < t1:
            t0 = start
        self._play_range(t0, t1)

    def _audition_note(self, midi: int):
        """琴键列左键按下 → 开始持续发声（松开才停；算法合成，零采样文件）。"""
        self.audio.start_tone(midi)

    def _refresh_play_pos(self):
        pos = self.audio.current_pos()
        if pos < 0:
            return
        if not self.audio.playing and self.state.play_start is not None:
            pos = self.state.play_start
        self._set_play_pos(pos)

    # ================= 日志 =================
    def _log(self, msg: str):
        if self.project is not None:
            self._log_static(self.project, msg)

    @staticmethod
    def _log_static(project: Project, msg: str):
        try:
            path = project.work_dir / "run.log"
            if not project.dataset_dir.is_dir():
                return
            path.parent.mkdir(parents=True, exist_ok=True)
            ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with open(path, "a", encoding="utf8") as f:
                f.write(f"[{ts}] {msg}\n")
        except Exception:
            pass

    def closeEvent(self, event):
        if self.project is not None:
            if not self._save_current(full=True, leaving=True):
                event.ignore()
                return
        else:
            self._capture_layout()
            self._save_preferences()
        self.audio.stop()
        self.audio.close()              # 释放常驻的试听流
        self._pending_load = self._pending_spec = None
        for job in (self._load_worker, self._spec_worker):
            if job:
                job.wait()
        if self.worker is not None:
            self.worker.stop()
            self.worker.wait(15000)     # 预热/建会话可能正在跑（不可中断）：给足时间再析构 QThread
        if self.mouth_worker is not None:
            self.mouth_worker.stop()
            self.mouth_worker.wait(15000)   # 同上：口型推理不可中断，等它收尾
        super().closeEvent(event)
