# -*- coding: utf-8 -*-
"""
编辑模型 + 编辑操作（纯 Python，无 Qt 依赖，便于离线验证）。

音素编辑：切分 / 复制 / 删除（连续模式语义）；
音符编辑：词级音符、拖音高不动边界、边界移动时端点吸附。

实现分两层：
  - `mut_*`   ：直接改 model 状态、不入撤销栈（供鼠标拖动中实时预览）
  - 公开函数   ：一次点击 = 一条可撤销命令（MutateCommand）
拖动结束由视图用 `SnapshotCommand` 把整段拖动合并成一条撤销记录。
"""
from __future__ import annotations

import copy
from itertools import accumulate

from core.notes import Note
from core.sentence import SentenceData
from core.undo import MutateCommand, SnapshotCommand, UndoStack

EPS = 1e-4
MIN_PHONE_DUR = 0.0116     # 音素最小时长（秒；= 1 帧 @44.1kHz/hop512 = 11.61ms，避免亚帧音素）
MIN_NOTE_DUR = 0.01        # 音符最小时长（秒）
PITCH_MIN, PITCH_MAX = 12.0, 120.0   # MIDI 音高上下限
DEFAULT_PITCH = 60.0                 # 取消无声时的兜底音高（C4；正常情况会借用相邻音符）


class EditModel:
    """当前句的可编辑状态 + 撤销栈。"""

    def __init__(self, data: SentenceData):
        self.data = data
        self.name = data.name
        self.stack = UndoStack()
        self.dirty = False

    # ---- 数据存取 -----------------------------------------------------
    @property
    def phones(self) -> list[tuple[float, float, str]]:
        return self.data.phones

    @phones.setter
    def phones(self, v):
        self.data.phones = v

    @property
    def notes(self) -> list[Note]:
        return self.data.notes

    @notes.setter
    def notes(self, v):
        self.data.notes = v

    @property
    def words(self) -> list[tuple[float, float, str]]:
        return self.data.words

    @words.setter
    def words(self, v):
        self.data.words = v

    @property
    def texts(self) -> list[tuple[float, float, str]]:
        return self.data.texts

    @texts.setter
    def texts(self, v):
        self.data.texts = v

    def snapshot(self):
        # 快照覆盖**全部可编辑层**，这样撤销/重做能整体回滚（含 words/texts 与改名基线）
        return (list(self.data.phones), copy.deepcopy(self.data.notes),
                list(self.data.words), list(self.data.texts),
                copy.deepcopy(self.data.words_ref), list(self.data.ph_num), self.data.game_required)

    def restore(self, snap) -> None:
        self.data.phones = list(snap[0])
        self.data.notes = copy.deepcopy(snap[1])
        self.data.words = list(snap[2])
        self.data.texts = list(snap[3])
        self.data.words_ref = copy.deepcopy(snap[4])
        self.data.ph_num = list(snap[5])
        self.data.game_required = snap[6]

    # ---- 命令 ---------------------------------------------------------
    def run(self, label: str, fn) -> None:
        self.stack.push(MutateCommand(label, fn), self)

    def commit_snapshot(self, label: str, before) -> bool:
        """把「拖动前快照 → 当前状态」登记为一条撤销记录；无变化则不登记。"""
        after = self.snapshot()
        if _same(before, after):
            return False
        self.stack.push(SnapshotCommand(label, before, after), self)
        self.dirty = True
        return True

    def undo(self) -> str | None:
        return self.stack.undo(self)

    def redo(self) -> str | None:
        return self.stack.redo(self)

    # ---- 查询 ---------------------------------------------------------
    def phone_index_at(self, t: float) -> int:
        """t 落在哪个音素的 [start, end] 内；空隙则取最近的前一个。"""
        for i, (s, e, _) in enumerate(self.phones):
            if s - EPS <= t <= e + EPS:
                return i
        idx = -1
        for i, (s, e, _) in enumerate(self.phones):
            if e < t:
                idx = i
        return idx

    def boundary_near(self, t: float, tol: float) -> int | None:
        """容差内最近的边界 index（边界 i 位于 phone i-1 与 i 之间；i∈[1..n]）。"""
        best, best_d = None, tol
        n = len(self.phones)
        for i in range(1, n):
            d = abs(self.phones[i][0] - t)
            if d < best_d:
                best, best_d = i, d
        if n:
            d = abs(self.phones[-1][1] - t)
            if d < best_d:
                best = n
        return best

    def note_index_at(self, t: float, midi: float, tol_t: float = 0.0,
                      tol_midi: float = 0.6, include_rest: bool = False) -> int:
        for i, n in enumerate(self.notes):
            if n.rest and not include_rest:
                continue
            if n.start - tol_t <= t <= n.end + tol_t:
                if n.rest or abs(n.midi - midi) <= tol_midi:
                    return i
        return -1


def _same(a, b) -> bool:
    if a[0] != b[0] or a[2:] != b[2:] or len(a[1]) != len(b[1]):
        return False
    for x, y in zip(a[1], b[1]):
        if (x.start, x.end, x.midi, x.slur, x.rest) != (y.start, y.end, y.midi, y.slur, y.rest):
            return False
    return True


# ======================================================================
# 音素：底层变更（mut_*）
# ======================================================================
def group_intervals(phones, counts, marks=None) -> list[tuple[float, float, str]]:
    """word_num 和 ph_num 分别在同一条音素轴上划分区间。"""
    items = []
    start = 0
    for i, count in enumerate(counts):
        end = start + count
        items.append((phones[start][0], phones[end - 1][1],
                      marks[i] if marks is not None else str(count)))
        start = end
    return items


def seed_csv_groups(data: SentenceData, source: SentenceData) -> None:
    """旧版工作文件只存音素和音符。保持编辑过的时间，用源分组补齐两层。"""
    def mapped(counts):
        if not counts or len(data.phones) == len(source.phones):
            return list(counts)
        if len(counts) > len(data.phones):
            raise ValueError(f"{data.name} 的音素数少于源分组数，无法恢复分组")
        # 旧版曾增删音素时，按时间匹配，每组至少保留一个音素。
        cuts = [0]
        for k, end in enumerate(accumulate(counts[:-1])):
            t = source.phones[end][0]
            last = len(data.phones) - len(counts) + k + 1
            cuts.append(min(range(cuts[-1] + 1, last + 1),
                            key=lambda i: abs(data.phones[i][0] - t)))
        cuts.append(len(data.phones))
        return [b - a for a, b in zip(cuts, cuts[1:])]

    if not data.words and source.words:
        counts = mapped(word_phone_counts(source.phones, source.words))
        data.words = group_intervals(data.phones, counts, [m for _, _, m in source.words])
    if not data.ph_num:
        data.ph_num = mapped(source.ph_num)


def _change_phone_count(md: EditModel, index: int, delta: int) -> None:
    counts = md.data.ph_num
    for k, end in enumerate(accumulate(counts)):
        if index < end:
            counts[k] += delta
            md.data.game_required = True
            if not counts[k]:
                counts.pop(k)
            break


def _note_starts(md: EditModel) -> list[int]:
    return [i for i, n in enumerate(md.notes) if not n.slur]


def _move_block_edge(md: EditModel, group: int, t: float) -> None:
    """移动两组音符的共用边；只有越过连音时才压缩该组的内部边界。"""
    starts = _note_starts(md)
    if len(starts) != len(md.data.ph_num) or not 0 < group < len(starts):
        return
    notes = md.notes
    starts.append(len(notes))
    a, b, c = starts[group - 1:group + 2]
    if t <= notes[a].start or t >= notes[c - 1].end:
        return
    if t <= notes[b - 1].start + MIN_NOTE_DUR or t >= notes[b].end - MIN_NOTE_DUR:
        # 保留组内连音数量及相对时长，避免拖过连音后出现负时长。
        for block, start, end in ((notes[a:b], notes[a].start, t),
                                  (notes[b:c], t, notes[c - 1].end)):
            old = block[0].start
            duration = block[-1].end - old
            if duration > 0:
                for left, right in zip(block, block[1:]):
                    left.end = right.start = start + (left.end - old) / duration * (end - start)
    notes[b - 1].end = notes[b].start = t


def mut_split_phone(md: EditModel, index: int, position: float,
                    name: str | None = None, *, left: bool = False) -> bool:
    s, e, m = md.phones[index]
    if not (s + MIN_PHONE_DUR <= position <= e - MIN_PHONE_DUR):
        return False
    new = name if name is not None else m
    md.phones[index] = (s, position, new if left else m)
    md.phones.insert(index + 1, (position, e, m if left else new))
    _change_phone_count(md, index, 1)
    return True


def mut_duplicate_phone(md: EditModel, index: int) -> bool:
    s, e, _ = md.phones[index]
    return mut_split_phone(md, index, (s + e) / 2)


def mut_remove_phone(md: EditModel, index: int) -> bool:
    """Delete：删除音素；与前一音素连续时延长其 end（连续模式语义）。

    同时**同步音符层**（与 TG 同一套「吸收」逻辑），否则被删音素上的音符会
    悬空 —— 表现为 MIDI 上标签变空白 / 显示成 SP。
    """
    if not (0 <= index < len(md.phones)):
        return False
    rs, re, _ = md.phones[index]
    prev = index - 1
    contig = prev >= 0 and abs(md.phones[prev][1] - rs) < EPS
    absorb_next = (not contig and index + 1 < len(md.phones)
                   and abs(md.phones[index + 1][0] - re) < EPS)
    starts = _note_starts(md)
    if starts and len(starts) == len(md.data.ph_num):
        cuts = [0, *accumulate(md.data.ph_num)]
        k = next(i for i, end in enumerate(cuts[1:]) if index < end)
        if md.data.ph_num[k] == 1:
            starts.append(len(md.notes))
            a, b = starts[k:k + 2]
            if contig and a:
                md.notes[a - 1].end = re
            elif absorb_next and b < len(md.notes):
                md.notes[b].start = rs
            del md.notes[a:b]
        elif contig and index == cuts[k]:
            _move_block_edge(md, k, re)
    else:
        _heal_notes_after_remove(md, rs, re, contig)
    _change_phone_count(md, index, -1)
    md.phones.pop(index)
    if contig:
        s, _e, mk = md.phones[prev]
        md.phones[prev] = (s, re, mk)
    elif absorb_next:
        _, e, mk = md.phones[index]
        md.phones[index] = (rs, e, mk)
    for items in (md.words, md.texts):
        if contig:
            _move_edges(items, rs, re)
        elif absorb_next:
            _move_edges(items, re, rs)
        for k in reversed(range(len(items))):
            s, e, _ = items[k]
            if e <= s + EPS or (abs(s - rs) < EPS and abs(e - re) < EPS):
                if items is md.words and len(md.data.words_ref) == len(items):
                    md.data.words_ref.pop(k)
                items.pop(k)
    return True


def _heal_notes_after_remove(md: EditModel, rs: float, re: float,
                             contig_prev: bool) -> None:
    """删除音素后把音符层按 TG 的「吸收」语义同步好，杜绝孤儿音符 / 空白标签。

    - 前邻连续（TG 把 [rs, re] 并入前邻）且存在终止于 rs 的音符：
      该音符向后扩到 re（吸收），完全落在 [rs, re] 内的音符一并并入（删除）；
    - 其余情况（被删区间成为空隙，或找不到可吸收的前邻音符）：
      完全落在 [rs, re] 内的音符转为休止音符（R），时间轴保持完整。
    """
    notes = md.notes
    if not notes or re <= rs + 1e-6:
        return
    ins = {id(n) for n in notes if n.start >= rs - 1e-3 and n.end <= re + 1e-3}
    if not ins:
        return
    absorbed = False
    if contig_prev:
        for n in notes:
            if id(n) in ins:
                continue
            if abs(n.end - rs) < 1e-3:
                n.end = re
                absorbed = True
                break
    if absorbed:
        md.notes = [n for n in notes if id(n) not in ins]
    else:
        for n in notes:
            if id(n) in ins and not n.rest:
                n.rest, n.midi, n.slur = True, 0.0, False
    md.notes.sort(key=lambda x: (x.start, x.end))


def mut_rename_phone(md: EditModel, index: int, name: str) -> bool:
    if not (0 <= index < len(md.phones)):
        return False
    s, e, _ = md.phones[index]
    md.phones[index] = (s, e, name)
    return True


def mut_set_boundary(md: EditModel, index: int, new_t: float,
                     old_t: float | None = None, end_limit: float | None = None) -> bool:
    """按边界 index（1..n）改 phones 时间；**夹在相邻音素之间不穿越**。

    **向上联动**：words / texts 层里时间与 old_t 对齐的边界一起移到同一新时间
    （取各层可动范围交集后夹取 → 联动后仍严格对齐、不产生零长条目）。
    端点落在此边界上的音符端点吸附。
    """
    p = md.phones
    n = len(p)
    if n == 0 or index <= 0 or index > n:
        return False
    if old_t is None:
        old_t = p[index - 1][1]
    lo, hi = boundary_limits(md, index, end_limit)
    for items in (md.words, md.texts):
        l2, h2 = tier_move_limits(items, old_t)
        lo, hi = max(lo, l2), min(hi, h2)
    if hi < lo:
        hi = lo
    new_t = max(lo, min(hi, new_t))
    if index - 1 < n:
        s, _e, mk = p[index - 1]
        p[index - 1] = (s, new_t, mk)
    if index < n:
        _s, e, mk = p[index]
        p[index] = (new_t, e, mk)
    for items in (md.words, md.texts):
        _move_edges(items, old_t, new_t)
    cuts = list(accumulate(md.data.ph_num[:-1]))
    if index in cuts and len(_note_starts(md)) == len(md.data.ph_num):
        _move_block_edge(md, cuts.index(index) + 1, new_t)
        return True
    for i, nt in enumerate(md.notes):
        if (abs(nt.start - old_t) < 1e-3 and new_t < nt.end
                and (not i or md.notes[i - 1].start < new_t)):
            nt.start = new_t
        if (abs(nt.end - old_t) < 1e-3 and new_t > nt.start
                and (i + 1 == len(md.notes) or new_t < md.notes[i + 1].end)):
            nt.end = new_t
    md.notes.sort(key=lambda x: (x.start, x.end))
    return True


# ======================================================================
# words / texts 层：边操作 + 向上联动（只有 phones→上层、words→texts）
# ======================================================================
def tier_edges_at(items, t: float, eps: float = EPS) -> list[tuple[int, str]]:
    """某层里时间 ≈ t 的所有边 `(条目下标, "start"|"end")`。

    按「条目边」而非「边界号」匹配 → 天然兼容层内空隙（缺失区间），且相邻条目的
    end 与其后条目的 start 会被一并返回（两条边都随动）。
    """
    out: list[tuple[int, str]] = []
    for i, (s, e, _m) in enumerate(items):
        if abs(float(s) - t) < eps:
            out.append((i, "start"))
        if abs(float(e) - t) < eps:
            out.append((i, "end"))
    return out


def _move_edges(items, t: float, new_t: float, eps: float = EPS) -> None:
    """把某层里时间 ≈ t 的边原地移到 new_t（就地改列表元素）。"""
    for idx, side in tier_edges_at(items, t, eps):
        s, e, m = items[idx]
        items[idx] = (new_t, e, m) if side == "start" else (s, new_t, m)


def tier_move_limits(items, t: float, eps: float = EPS) -> tuple[float, float]:
    """把某层里时间 ≈ t 的同组边**一起**移动时的可用范围 [lo, hi]。

    移动的边彼此绑定（相邻 end/start 同时动），约束只来自**不随动**的邻边，
    保证移动后每条目仍有正时长（用 MIN_PHONE_DUR 兜底最小间隔）。
    """
    lo, hi = float("-inf"), float("inf")
    for idx, side in tier_edges_at(items, t, eps):
        s, e, _m = items[idx]
        if side == "start":
            left_end = float(items[idx - 1][1]) if idx > 0 else None
            if left_end is None or abs(left_end - t) >= eps:
                lo = max(lo, left_end + MIN_PHONE_DUR if left_end is not None else float("-inf"))
            hi = min(hi, float(e) - MIN_PHONE_DUR)
        else:
            right_start = float(items[idx + 1][0]) if idx + 1 < len(items) else None
            if right_start is None or abs(right_start - t) >= eps:
                hi = min(hi, right_start - MIN_PHONE_DUR if right_start is not None else float("inf"))
            lo = max(lo, float(s) + MIN_PHONE_DUR)
    return lo, hi


def _split_block_note(md: EditModel, group: int, t: float) -> bool:
    """切分处已有连音就改为组首，否则沿用被切音符的音高和休止状态。"""
    starts = _note_starts(md)
    if len(starts) != len(md.data.ph_num):
        return True  # 尚无音符或旧数据未对齐，保留现有音符，供重跑 GAME
    starts.append(len(md.notes))
    first, end = starts[group:group + 2]
    for i in range(first + 1, end):
        a, b = md.notes[i - 1], md.notes[i]
        if abs(b.start - t) <= 1e-3 and a.start < t < b.end:
            a.end = b.start = t
            b.slur = False
            return True
    for i in range(first, end):
        if mut_split_note(md, i, t):
            md.notes[i + 1].slur = False
            return True
    return False


def _collapse_ph_num(md: EditModel, group: int, edge: int) -> None:
    """删除归零组及其连音，保留音素，区间并入共享此边的邻组。"""
    counts = md.data.ph_num
    edge = max(1, min(edge, len(counts) - 1))  # 从句首或句尾往内拖时只有一个邻组
    starts = _note_starts(md)
    if len(starts) == len(counts):
        starts.append(len(md.notes))
        a, b = starts[group:group + 2]
        if group == edge:
            md.notes[a - 1].end = md.notes[b - 1].end
        else:
            md.notes[b].start = md.notes[a].start
        del md.notes[a:b]
    counts[edge - 1] += counts.pop(edge)


def _drag_ph_num(md: EditModel, old_t: float, new_t: float, *, insert: bool,
                 allow_remove: bool = True) -> float | None:
    counts = md.data.ph_num
    if not counts:
        return None
    cuts = [0, *accumulate(counts)]
    times = [s for s, _, _ in md.phones] + [md.phones[-1][1]]
    for k, cut in enumerate(cuts):
        if abs(times[cut] - old_t) >= EPS:
            continue
        margin = 0 if allow_remove else 1
        lo = cuts[k - 1] + margin if k > 0 else cut
        hi = cuts[k + 1] - margin if k < len(counts) else cut
        idx = min(range(lo, hi + 1), key=lambda i: abs(times[i] - new_t))
        t = times[idx]
        if idx == cut:
            return t
        group = k - 1 if idx < cut else k
        if idx in (cuts[group], cuts[group + 1]):
            if len(counts) == 1:
                return None
            _collapse_ph_num(md, group, k)
        elif insert:
            if not _split_block_note(md, group, t):
                return None
            counts[group:group + 1] = [idx - cuts[group], cuts[group + 1] - idx]
        elif 0 < k < len(counts):
            counts[k - 1:k + 1] = [idx - cuts[k - 1], cuts[k + 1] - idx]
            _move_block_edge(md, k, t)
        else:
            return None
        md.data.game_required = True
        return t
    return None


def mut_insert_ph_num(md: EditModel, old_t: float, new_t: float) -> float | None:
    """普通拖动将拖出的音素划为新组，拖到另一端则删除归零的组。"""
    return _drag_ph_num(md, old_t, new_t, insert=True)


def mut_move_tier_time(md: EditModel, tier: str, old_t: float, new_t: float) -> float | None:
    """拖动层间分界（拖动中的实时预览，不入撤销栈）。

    同一时间上的相邻条目 end/start 一起动 → 该条边界整体平移，层内仍连续。
    - words 层：texts 层里同时间对齐的边一起移动；**不动 phones**。
    - ph_num 层：按音素序号调整两侧计数和对应的音符组边界。
    - texts 层：只动自己。
    可用范围取「本层 + （words 时的）texts 层」的交集后夹取。
    返回实际落点时间（夹取后）；该时间无边界可动时返回 None。
    """
    if tier == "ph_num":
        return _drag_ph_num(md, old_t, new_t, insert=False)
    items = md.words if tier == "words" else md.texts
    if not tier_edges_at(items, old_t):
        return None
    lo, hi = tier_move_limits(items, old_t)
    if tier == "words":
        l2, h2 = tier_move_limits(md.texts, old_t)
        lo, hi = max(lo, l2), min(hi, h2)
        if abs(old_t - items[0][0]) < EPS or abs(old_t - items[-1][1]) < EPS:
            return None
        # 只允许落在音素分界，不能把相邻词压成空词。
        splits = [s for s, _, _ in md.phones[1:] if lo <= s <= hi]
        if not splits:
            return None
        new_t = min(splits, key=lambda s: abs(s - new_t))
    if hi < lo:
        hi = lo
    new_t = max(lo, min(hi, new_t))
    _move_edges(items, old_t, new_t)
    if tier == "words":
        _move_edges(md.texts, old_t, new_t)
    return new_t


def word_split_points(md: EditModel):
    """虚线与实际切词共用分界。没有词层的旧 CSV 从整句开始切。"""
    if not md.words:
        for t, _, _ in md.phones[1:]:
            yield 0, t
        return
    for k, indices in enumerate(word_phone_groups(md.phones, md.words)):
        s, e, _ = md.words[k]
        for i in indices[1:]:
            t = md.phones[i][0]
            if s + EPS < t < e - EPS:
                yield k, t


def word_split_point(md: EditModel, index: int, position: float) -> float | None:
    return min((t for k, t in word_split_points(md) if k == index),
               key=lambda t: abs(t - position), default=None)


def _refresh_words_ref(model: EditModel) -> None:
    # 同步标准工程的基线，避免音素归属变化覆盖刚输入的词名。
    model.data.words_ref = [[model.phones[i][2] for i in group]
                            for group in word_phone_groups(model.phones, model.words)]


def split_word(model: EditModel, index: int, position: float, name: str | None = None, *, left=False) -> bool:
    """在词内最近的音素分界切开，原词名留在另一侧。"""
    t = word_split_point(model, index, position)
    if t is None or (name is not None and not name.strip()):
        return False
    before = model.snapshot()
    if model.words:
        s, e, mark = model.words[index]
    else:
        s, e, mark = model.phones[0][0], model.phones[-1][1], ""
    name = mark if name is None else name.strip()
    model.words[index:index + 1] = [(s, t, name if left else mark), (t, e, mark if left else name)]
    _refresh_words_ref(model)
    if not mark:
        for k in (index, index + 1):
            a, b, label = model.words[k]
            model.words[k] = (a, b, label or " ".join(model.data.words_ref[k]))
    return model.commit_snapshot("切分词", before)


def mut_duplicate_tier_item(md: EditModel, tier: str, index: int) -> bool:
    """Ctrl+D：条目从中点切两半、两块同名（与音素复制同一语义）。**不动下层**。"""
    items = md.words if tier == "words" else md.texts
    if not (0 <= index < len(items)):
        return False
    s, e, m = items[index]
    if e - s < 1e-3:
        return False
    mid = (s + e) / 2.0
    if tier == "words":
        mid = word_split_point(md, index, mid)
        if mid is None:
            return False
    items[index] = (s, mid, m)
    items.insert(index + 1, (mid, e, m))
    if tier == "words":
        ref = md.data.words_ref
        if len(ref) == len(items) - 1:
            # 后半基线留空 → 下次 sync 按它自己的音素集合改名；前半沿用旧基线不变
            ref.insert(index + 1, [])
    return True


def mut_remove_tier_item(md: EditModel, tier: str, index: int) -> bool:
    """Delete：删除条目；与前一相邻条目连续时把区间并入前一条目（同音素删除语义）。

    **不动 phones / 音符**（words/texts 层是可独立编辑的层，不向下联动）。
    """
    items = md.words if tier == "words" else md.texts
    if not (0 <= index < len(items)):
        return False
    rs, re, _m = items[index]
    items.pop(index)
    prev = index - 1
    if 0 <= prev < len(items) and abs(float(items[prev][1]) - rs) < 1e-3:
        s, _e, mk = items[prev]
        items[prev] = (s, re, mk)
    elif tier == "words" and index < len(items) and abs(items[index][0] - re) < EPS:
        _, e, mk = items[index]
        items[index] = (rs, e, mk)
    if tier == "words":
        ref = md.data.words_ref
        if len(ref) == len(items) + 1:
            ref.pop(index)      # 基线同步删一项（并入前邻时前邻音素集变了 → 会按音素集合改名）
    return True


def mut_rename_tier_item(md: EditModel, tier: str, idx: int, name: str) -> bool:
    items = md.words if tier == "words" else md.texts
    if not (0 <= idx < len(items)):
        return False
    s, e, _m = items[idx]
    items[idx] = (s, e, name)
    return True


def duplicate_tier_item(model: EditModel, tier: str, index: int) -> bool:
    """Ctrl+D：words / texts 条目从中点切两半、两块同名（一次点击 = 一条可撤销命令）。"""
    before = model.snapshot()
    if not mut_duplicate_tier_item(model, tier, index):
        return False
    return model.commit_snapshot("复制词" if tier == "words" else "复制短语", before)


def remove_tier_item(model: EditModel, tier: str, index: int) -> bool:
    """Delete：删除 words / texts 条目（与前一连续则并入前一条目）。"""
    items = model.words if tier == "words" else model.texts
    if not (0 <= index < len(items)) or (tier == "words" and len(items) == 1):
        return False
    model.run("删除词" if tier == "words" else "删除短语",
              lambda md: mut_remove_tier_item(md, tier, index))
    return True


def rename_tier_item(model: EditModel, tier: str, idx: int, name: str) -> bool:
    """双击改名（一次点击 = 一条可撤销命令）。"""
    items = model.words if tier == "words" else model.texts
    if not (0 <= idx < len(items)) or items[idx][2] == name:
        return False
    label = "重命名词" if tier == "words" else "重命名短语"
    model.run(label, lambda md: mut_rename_tier_item(md, tier, idx, name))
    return True


# ======================================================================
# word ↔ 音素归属（替代旧的「phones 反推 words/texts」）
# ======================================================================
def _word_of(t: float, ws: list[float], we: list[float]) -> int:
    """时间 t 落在哪个 word：包含判定（边界同值时取**右侧**词）；全不包含则取最近词。"""
    cands = [k for k in range(len(ws)) if ws[k] - EPS <= t <= we[k] + EPS]
    if cands:
        return max(cands, key=lambda k: ws[k])
    return min(range(len(ws)), key=lambda k: min(abs(t - ws[k]), abs(t - we[k])))


def word_phone_groups(phones, words) -> list[list[int]]:
    """音素归给**其起点所落**的 word 的音素下标组（所有下游的唯一归属口径）。"""
    groups: list[list[int]] = [[] for _ in words]
    if not phones or not words:
        return groups
    ws = [float(w[0]) for w in words]
    we = [float(w[1]) for w in words]
    for i, (s, _e, _m) in enumerate(phones):
        groups[_word_of(float(s), ws, we)].append(i)
    return groups


def word_phone_counts(phones, words) -> list[int] | None:
    """每 word 音素数（供导出 ph_num 的多音节系统）；无 words 层 → None。

    空词（音素数为 0）被剔除，保证 Σ == 音素数（导出硬校验 E1）。
    """
    if not words:
        return None
    return [c for c in (len(g) for g in word_phone_groups(phones, words)) if c > 0]


def sync_word_marks(md: EditModel) -> bool:
    """word 名自动更新：某 word 下的音素**原名列表**与基线不同 → 改写为空格连接并更新基线；
    相同则**保持原样**（源 words 标记不被吞掉）。返回是否有改动。
    """
    words = md.words
    if not words:
        return False
    groups = word_phone_groups(md.phones, words)
    ref = list(md.data.words_ref)
    if len(ref) != len(words):
        ref = [list(ref[k]) if k < len(ref) else [] for k in range(len(words))]
    changed = False
    out = list(words)
    for k in range(len(words)):
        names = [md.phones[i][2] for i in groups[k]]
        if names != list(ref[k]):
            s, e, _m = out[k]
            out[k] = (s, e, " ".join(names))
            ref[k] = names
            changed = True
    md.data.words = out
    md.data.words_ref = ref
    return changed


def _ph_disp(classifier, ph: str) -> str:
    """音符标签里音素的显示名 = **本体**（`zh/x` → `x`、`en/ow` → `ow`），不带语言前缀。

    words 层名字不受影响（那边照旧写音素原名集合）。
    """
    return brief_phone(classifier, ph) if classifier is not None else (ph.partition("/")[2] or ph)


def note_word_labels(md: EditModel, classifier=None) -> list[str]:
    """有 words 层时的音符标签：非休止非连音音符 → 其**起点所在 word** 下音素的合集
    （如 `w uo vf`）。合规 TG 下一个 word 只对应一个非连音音符；若出现第 2、3…个 → 留空。
    休止 → `R`，连音 → `-`。音素只显示本体，**不带语言前缀**（`en/d en/ow en/n` → `d ow n`）。
    """
    words = md.words
    groups = word_phone_groups(md.phones, words)
    ws = [float(w[0]) for w in words]
    we = [float(w[1]) for w in words]
    shown: set[int] = set()
    out: list[str] = []
    for nt in md.notes:
        if nt.rest:
            out.append("R")
        elif nt.slur:
            out.append("-")
        elif not words:
            out.append("")
        else:
            k = _word_of(float(nt.start), ws, we)
            if k in shown:
                out.append("")
            else:
                shown.add(k)
                out.append(" ".join(_ph_disp(classifier, md.phones[i][2]) for i in groups[k]))
    return out


def note_labels(md: EditModel, classifier) -> list[str]:
    """音符组看 ph_num，与歌词的 word_num 独立。"""
    if md.data.ph_num and len(_note_starts(md)) == len(md.data.ph_num):
        phones = iter(md.phones)
        counts = iter(md.data.ph_num)
        labels = []
        for note in md.notes:
            if note.slur:
                labels.append("R" if note.rest else "-")
            else:
                names = [_ph_disp(classifier, next(phones)[2]) for _ in range(next(counts))]
                labels.append("R" if note.rest else " ".join(names))
        return labels
    if md.data.words:
        return note_word_labels(md, classifier)
    return note_cv_labels(md, classifier)


def boundary_limits(md: EditModel, index: int,
                    end_limit: float | None = None) -> tuple[float, float]:
    """边界 index（1..n）的可移动范围 [lo, hi]：夹在相邻音素内部、互不穿越。"""
    p = md.phones
    n = len(p)
    lo = p[index - 1][0] + MIN_PHONE_DUR
    if index < n:
        hi = p[index][1] - MIN_PHONE_DUR
    else:
        hi = end_limit if end_limit is not None else float("inf")
    if hi < lo:
        hi = lo
    return lo, hi


def clamp_boundary(md: EditModel, index: int, t: float,
                   end_limit: float | None = None) -> float:
    lo, hi = boundary_limits(md, index, end_limit)
    return max(lo, min(hi, t))


# ---- 音素：公开命令 ------------------------------------------------------
def split_phone(model: EditModel, index: int, position: float,
                name: str | None = None, *, left: bool = False) -> bool:
    """在点击处切分并为指定一侧命名，另半保留原名。"""
    if not (0 <= index < len(model.phones)):
        return False
    if name is not None and (not name or any(c.isspace() for c in name)):
        return False
    s, e, _ = model.phones[index]
    if not (s + MIN_PHONE_DUR <= position <= e - MIN_PHONE_DUR):
        return False
    model.run("切分音素", lambda md: mut_split_phone(md, index, position, name, left=left))
    return True


def duplicate_phone(model: EditModel, index: int) -> bool:
    """Ctrl+D：中点切开、两半同名（连续模式语义）。"""
    if not (0 <= index < len(model.phones)):
        return False
    if model.phones[index][1] - model.phones[index][0] < 2 * MIN_PHONE_DUR:
        return False
    model.run("复制音素", lambda md: mut_duplicate_phone(md, index))
    return True


def remove_phone(model: EditModel, index: int) -> bool:
    """Delete：删除音素；与前一音素连续时延长其 end（连续模式语义）。"""
    if not (0 <= index < len(model.phones)):
        return False
    model.run("删除音素", lambda md: mut_remove_phone(md, index))
    return True


def rename_phone(model: EditModel, index: int, name: str) -> bool:
    if not (0 <= index < len(model.phones)) or model.phones[index][2] == name:
        return False
    model.run("重命名音素", lambda md: mut_rename_phone(md, index, name))
    return True


def _replace_pause_word(model: EditModel, index: int, pauses) -> None:
    """SP/AP 单独成词。和歌词共用一个词时，保留剩余音素和原歌词。"""
    if not model.words:
        model.words = list(model.phones)
    groups = word_phone_groups(model.phones, model.words)
    k = next(i for i, group in enumerate(groups) if index in group)
    start, end, mark = model.words[k]
    names = [model.phones[i][2] for i in groups[k]]
    offset = groups[k].index(index)
    if mark in ("SP", "AP", " ".join(names), "_".join(names)):
        mark = ""
    words = list(pauses)
    if offset:
        words.insert(0, (start, pauses[0][0], mark or " ".join(names[:offset])))
        mark = ""  # 词中间的停顿把歌词切成两段，原文只保留一次。
    if offset + 1 < len(names):
        words.append((pauses[-1][1], end, mark or " ".join(names[offset + 1:])))
    model.words[k:k + 1] = words


def edit_pause(model: EditModel, index: int, left: str, right: str | None = None,
               *, position: float | None = None) -> bool:
    """互换 SP/AP，或在点击处同时切分音素、词和音符组。"""
    if not 0 <= index < len(model.phones):
        return False
    start, end, old = model.phones[index]
    if old not in ("SP", "AP") or left not in ("SP", "AP"):
        return False
    if right is None:
        if left == old:
            return False
        pauses = [(start, end, left)]
    else:
        if ({left, right} != {"SP", "AP"} or position is None or
                not start + MIN_PHONE_DUR <= position <= end - MIN_PHONE_DUR):
            return False
        pauses = [(start, position, left), (position, end, right)]

    before = model.snapshot()
    counts = model.data.ph_num
    if not counts:
        counts[:] = word_phone_counts(model.phones, model.words) or [1] * len(model.phones)
        model.data.game_required = True
    if right is not None:
        # SP/AP 可与后续辅音同组，只在点击处新增分界。
        cuts = [0, *accumulate(counts)]
        k = next(i for i, stop in enumerate(cuts[1:]) if index < stop)
        if not _split_block_note(model, k, position):
            model.restore(before)
            return False
        counts[k:k + 1] = [index + 1 - cuts[k], cuts[k + 1] - index]
        model.data.game_required = True
    _replace_pause_word(model, index, pauses)
    model.phones[index:index + 1] = pauses
    _refresh_words_ref(model)
    return model.commit_snapshot("切分 SP/AP" if right else "互换 SP/AP", before)


# ======================================================================
# 音符：底层变更（mut_*）
# ======================================================================
def mut_split_note(md: EditModel, index: int, position: float,
                   midis=(None, None)) -> bool:
    if not (0 <= index < len(md.notes)):
        return False
    n0 = md.notes[index]
    if not (n0.start + 1e-3 < position < n0.end - 1e-3):
        return False
    old_end, old_midi, rest = n0.end, n0.midi, n0.rest
    left_midi, right_midi = midis if midis else (None, None)
    # 两半各自用判定值对齐（切分后一次性）；没判定出的一侧保持原音高
    if not rest:
        if left_midi is not None:
            n0.midi = _clamp_pitch(round(float(left_midi), 2))
        if right_midi is not None:
            old_midi = _clamp_pitch(round(float(right_midi), 2))
    n0.end = position
    md.notes.insert(index + 1, Note(position, old_end, old_midi, slur=True, rest=rest))
    return True


def mut_set_note_pitch(md: EditModel, index: int, midi: float) -> bool:
    """自由拖动改音高：**不限固定半音**，保留到 1 音分（音分级微调）。"""
    if not (0 <= index < len(md.notes)) or md.notes[index].rest:
        return False
    md.notes[index].midi = _clamp_pitch(round(float(midi), 2))
    return True


def mut_nudge_note_pitch(md: EditModel, index: int, cents: float) -> bool:
    if not (0 <= index < len(md.notes)) or md.notes[index].rest:
        return False
    md.notes[index].midi = _clamp_pitch(round(md.notes[index].midi + cents / 100.0, 2))
    return True


def _clamp_pitch(m: float) -> float:
    return max(PITCH_MIN, min(PITCH_MAX, m))


def nearest_phone_boundary(md: EditModel, t: float, tol: float) -> float | None:
    """容差内最近音素边界（供音符端点吸附跟随，约 20ms）。"""
    best, best_d = None, tol
    for (s, e, _m) in md.phones:
        for b in (s, e):
            d = abs(b - t)
            if d < best_d:
                best, best_d = b, d
    return best


def mut_move_note_edge(md: EditModel, index: int, which: str, t: float,
                       snap_tol: float = 0.02, phone_end_limit: float | None = None) -> bool:
    """拖动音符左/右边界：与相邻音符共享的边界一并移动 → **总时长不变**
    （守住 sum_note_dur == sum_ph_dur）；落点靠近音素边界则吸附（容差 snap_tol）。
    """
    notes = md.notes
    if not (0 <= index < len(notes)):
        return False
    if which == "start" and index == 0:
        return False          # 首音符左端固定，保证总时长
    if which == "end" and index == len(notes) - 1:
        return False          # 末音符右端固定
    edge = index if which == "start" else index + 1
    starts = _note_starts(md)
    if edge in starts and len(starts) == len(md.data.ph_num):
        k = starts.index(edge)
        cut = sum(md.data.ph_num[:k])
        # 仅在 ph_num 行允许拖到零，调整音符时不删除相邻音符。
        return _drag_ph_num(md, md.phones[cut][0], t, insert=False, allow_remove=False) is not None
    nt = notes[index]

    if which == "start":
        lo = notes[index - 1].start + MIN_NOTE_DUR
        hi = nt.end - MIN_NOTE_DUR
    else:
        lo = nt.start + MIN_NOTE_DUR
        hi = (notes[index + 1].end - MIN_NOTE_DUR) if index + 1 < len(notes) else _song_end(md, phone_end_limit)

    if hi < lo:  # 很短的连音组容不下两侧最小时长时，保留现有分界。
        return False
    snap = nearest_phone_boundary(md, t, snap_tol)
    if snap is not None and lo <= snap <= hi:
        t = snap
    t = max(lo, min(hi, t))
    if which == "start":
        nt.start = t
        notes[index - 1].end = t
    else:
        nt.end = t
        if index + 1 < len(notes):
            notes[index + 1].start = t
    md.notes.sort(key=lambda x: (x.start, x.end))
    return True


def _song_end(md: EditModel, phone_end_limit: float | None) -> float:
    if phone_end_limit is not None:
        return phone_end_limit
    if md.phones:
        return md.phones[-1][1]
    return float("inf")


def note_phone_labels(md: EditModel) -> list[str]:
    """音符块上显示的标签（音符上显示音素，切分多出的音符显示 -）。

    - 休止音符 → `R`
    - 切分产生的后半（slur）→ `-`（合成编辑器惯例）
    - 其余 → 该音符时间区间覆盖到的音素名（空格连接）
    """
    out: list[str] = []
    for nt in md.notes:
        if nt.rest:
            out.append("R")
            continue
        if nt.slur:
            out.append("-")
            continue
        names = [m or "∅" for (s, e, m) in md.phones
                 if e > nt.start + 1e-4 and s < nt.end - 1e-4]
        out.append(" ".join(names))
    return out


def brief_phone(classifier, ph: str) -> str:
    """音素显示名 = 本体（`zh/x` → `x`），与钢琴窗的显示宽度匹配。"""
    return classifier.split_phoneme(ph)[1] or ph


def note_label_indices(md: EditModel, classifier) -> list:
    """每个音符标签**对应的音素下标组**（休止音符 → `"R"`、连音音符 → `"-"`）。

    `note_cv_labels` 只是把这些下标转成音素名而已。算法按**元音核心**把音素序列划分给
    音节音符（**音素序列的一个划分**，因此天然不重复、不遗漏）：
      1. 先找每个**音节音符**（非休止 / 非连音）的**元音核心** = 与音符重叠时长最大的
         那个元音（不能取「区间里第一个元音」，相邻音节会因边界近似对齐而混进来）；
      2. 起音 `lo`：元音前紧邻的那个音素若是辅音/流音 → 借过来（只取前面的
         一个辅音），否则从元音本身开始；
      3. 结束 `hi`：到**下一个音节音符的起音前一个**音素为止 —— 于是「其他辅音」自然
         留在上一个音符、韵尾也留在本音符（「有其它辅音时留在上一个音符」
         「后面是无声音符时，结尾的辅音仍显示进当前音符」，两者都是本划分的特例）；
         末尾音符一直取到最后一个音素，但**结尾的无声音素（SP/AP…）不写进标签**。

    演进教训（别再退回去）：
    ① 曾把「前导辅音」限制成必须也在本音符区间内 → 声母 end 恰等于音符 start 时被判掉，
       中文一起坏（边界只是**近似**对齐）；
    ② 曾把「元音之后、与音符重叠的音素」**无条件**追加为韵尾 → 下一个音节的声母同时
       出现在前一个音符的韵尾和它自己音符的起音上，同一个辅音显示两次；
    ③ 元音核心曾取「区间里**第一个**元音」→ 相邻音节的元音因边界近似对齐而落进本音符
       区间，被当成"本音符的元音"：于是前一个辅音在本音符又显示一次，而本音节的音素
       全被 `shown` 吞掉（英文「有的两次、有的被吞」、中文「辅音显示两次」的真因）；
    ④ 曾按「音符时间区间」直接取覆盖音素（`note_phone_labels` 那种）→ 边界一错开，
       同一个音素会落进两个音符的区间，而真正的音素又被漏掉。
    流音**一直**是当辅音处理的（`classify` 返回 `liquid`，判定处 `("consonant","liquid")`
    并列），它不是病因。
    """
    ph = md.phones
    n = len(ph)

    def cat(i: int) -> str:
        return classifier.classify(ph[i][2])

    def overlap(i: int, nt) -> float:
        return max(0.0, min(ph[i][1], nt.end) - max(ph[i][0], nt.start))

    # ① 收集音节音符：(音符下标, 元音核心, 起音下标)
    syl: list[tuple[int, int | None, int]] = []
    for j, nt in enumerate(md.notes):
        if nt.rest or nt.slur:
            continue
        idx = [i for i in range(n)
               if ph[i][1] > nt.start + 1e-4 and ph[i][0] < nt.end - 1e-4]
        v = None
        if idx:
            cand = [i for i in idx if cat(i) == "vowel"] \
                or [i for i in idx if cat(i) == "global"]
            if cand:
                v = max(cand, key=lambda i: (overlap(i, nt), -i))
        if v is not None:
            lo = v - 1 if (v > 0 and cat(v - 1) in ("consonant", "liquid")) else v
        else:                                   # 纯辅音 / 纯静音音符：从它覆盖的首个音素起
            lo = idx[0] if idx else 0
        syl.append((j, v, lo))

    # ② 起音强制单调递增（相邻音节绝不抢同一个音素）
    prev = -1
    for m, (j, v, lo) in enumerate(syl):
        syl[m] = (j, v, max(lo, prev + 1, 0))
        prev = syl[m][2]

    # ③ 划分：本音节起音 → 下一音节起音的前一个音素
    groups: list[list[int]] = []
    for m, (_j, _v, lo) in enumerate(syl):
        hi = (syl[m + 1][2] - 1) if m + 1 < len(syl) else (n - 1)
        if hi < lo:
            hi = lo
        while hi > lo and cat(hi) == "global":
            hi -= 1
        groups.append(list(range(lo, min(hi, n - 1) + 1)) if n else [])

    out: list = []
    k = 0
    for nt in md.notes:
        if nt.rest:
            out.append("R")
        elif nt.slur:
            out.append("-")
        else:
            out.append(groups[k] if k < len(groups) else [])
            k += 1
    return out


def note_cv_labels(md: EditModel, classifier) -> list[str]:
    """音符块标签：`起音辅音 + 元音 + 本音符其余音素`（如 `x a` / `d ow n`）。

    按 `note_label_indices` 的**元音核心划分**显示，所以**同一个音素只显示一次**、
    也不会被吞掉。休止音符 → `R`；切分后半（slur）→ `-`；音素名只取本体（`zh/x` → `x`）。
    """
    return [" ".join(brief_phone(classifier, md.phones[i][2]) for i in g)
            if not isinstance(g, str) else g
            for g in note_label_indices(md, classifier)]


def mut_toggle_slur(md: EditModel, index: int) -> bool:
    if not (0 <= index < len(md.notes)) or md.notes[index].rest:
        return False
    return mut_set_note_slur(md, index, not md.notes[index].slur)


def _merge_note_groups(md: EditModel, index: int) -> None:
    starts = _note_starts(md)
    counts = md.data.ph_num
    if index in starts[1:] and len(starts) == len(counts):
        k = starts.index(index)
        counts[k - 1] += counts.pop(k)
        md.data.game_required = True


def mut_set_note_slur(md: EditModel, index: int, value: bool) -> bool:
    if not (0 <= index < len(md.notes)) or md.notes[index].rest or (index == 0 and value):
        return False
    if md.notes[index].slur == bool(value):
        return False
    starts = _note_starts(md)
    counts = md.data.ph_num
    if value:
        _merge_note_groups(md, index)
    elif starts and len(starts) == len(counts) and index > starts[0]:
        k = sum(i < index for i in starts) - 1
        lo = sum(counts[:k])
        hi = lo + counts[k]
        if hi - lo < 2:
            return False  # 先切分音素，避免产生空组
        cut = min(range(lo + 1, hi), key=lambda i: abs(md.phones[i][0] - md.notes[index].start))
        counts[k:k + 1] = [cut - lo, hi - cut]
        md.data.game_required = True
        md.notes[index].slur = False
        _move_block_edge(md, k + 1, md.phones[cut][0])
        return True
    md.notes[index].slur = bool(value)
    return True


def mut_set_note_rest(md: EditModel, index: int, value: bool) -> bool:
    """设为 / 取消无声。

    取消无声时，休止音符的 midi 只是**占位**（GAME 与 csv 的 rest 一律写 0.0，
    低于 PITCH_MIN → 不属于可用音高）：借用时间上相邻的非休止音符音高，
    全是休止时用 DEFAULT_PITCH，否则音符会落在琴键区外看不见。
    """
    if not (0 <= index < len(md.notes)):
        return False
    n = md.notes[index]
    if n.rest == bool(value):
        return False
    if value and n.slur:
        mut_set_note_slur(md, index, False)
    n.rest = bool(value)
    if n.rest:
        n.midi = 0.0
    elif n.midi < PITCH_MIN:
        prev = next((md.notes[j] for j in range(index - 1, -1, -1)
                     if not md.notes[j].rest), None)
        nxt = next((md.notes[j] for j in range(index + 1, len(md.notes))
                    if not md.notes[j].rest), None)
        ref = prev or nxt
        n.midi = float(ref.midi) if ref is not None else DEFAULT_PITCH
    return True


def mut_merge_notes(md: EditModel, index: int) -> bool:
    if not (0 <= index < len(md.notes) - 1):
        return False
    a, b = md.notes[index], md.notes[index + 1]
    if abs(a.end - b.start) > 1e-3:
        return False
    _merge_note_groups(md, index + 1)
    a.end = b.end
    del md.notes[index + 1]
    return True


def mut_delete_note(md: EditModel, index: int) -> bool:
    if not (0 <= index < len(md.notes)):
        return False
    if md.data.ph_num and len(md.notes) > 1:
        if index == 0 or (index + 1 < len(md.notes) and md.notes[index + 1].slur):
            _merge_note_groups(md, index + 1)
            md.notes[index + 1].start = md.notes[index].start
            md.notes[index + 1].slur = md.notes[index].slur
        else:
            return mut_merge_notes(md, index - 1)
    del md.notes[index]
    return True


# ---- 音符：公开命令 ------------------------------------------------------
def split_note(model: EditModel, index: int, position: float,
               midis=(None, None)) -> bool:
    """双击音符块：在点击时间切分，后半标记为连音(slur)。

    `midis` 是切分点前后两半的传统音高判定结果（`core.pitch`），形如
    (前半, 后半)；给了就写回对应音符，None 的一侧保持原音高。
    判定失败传 (None, None) → 两半都沿用原音高。
    """
    if not (0 <= index < len(model.notes)):
        return False
    n0 = model.notes[index]
    if not (n0.start + 1e-3 < position < n0.end - 1e-3):
        return False
    model.run("切分音符", lambda md: mut_split_note(md, index, position, midis))
    return True


def set_note_pitch(model: EditModel, index: int, midi: float) -> bool:
    if not (0 <= index < len(model.notes)):
        return False
    nt = model.notes[index]
    if nt.rest or abs(round(float(midi), 2) - nt.midi) < 1e-3:
        return False
    model.run("修改音高", lambda md: mut_set_note_pitch(md, index, midi))
    return True


def nudge_note_pitch(model: EditModel, index: int, cents: float) -> bool:
    """方向键微调：±100 音分 = 半音，±10 音分 = 音分级微调。"""
    if not (0 <= index < len(model.notes)) or model.notes[index].rest:
        return False
    model.run(f"微调音高 {cents:+.0f}音分",
              lambda md: mut_nudge_note_pitch(md, index, cents))
    return True


def toggle_slur(model: EditModel, index: int) -> bool:
    """切换连音标记：slur=True 表示与前一个音符连唱（同一词内）。"""
    if not (0 <= index < len(model.notes)) or model.notes[index].rest:
        return False
    return set_note_slur(model, index, not model.notes[index].slur)


def set_note_slur(model: EditModel, index: int, value: bool) -> bool:
    """右键菜单「设为连音 / 取消连音」：按**目标状态**设置（比 toggle 更明确）。"""
    before = model.snapshot()
    if not mut_set_note_slur(model, index, value):
        return False
    return model.commit_snapshot("设为连音" if value else "取消连音", before)


def set_note_rest(model: EditModel, index: int, value: bool) -> bool:
    """右键菜单「设为无声 / 取消无声」。"""
    if not (0 <= index < len(model.notes)):
        return False
    if model.notes[index].rest == bool(value):
        return False
    model.run("设为无声" if value else "取消无声",
              lambda md: mut_set_note_rest(md, index, value))
    return True


def merge_notes(model: EditModel, index: int) -> bool:
    """合并连音：把相邻（前 end == 后 start）的两个音符合并。"""
    if not (0 <= index < len(model.notes) - 1):
        return False
    a, b = model.notes[index], model.notes[index + 1]
    if abs(a.end - b.start) > 1e-3:
        return False
    model.run("合并连音", lambda md: mut_merge_notes(md, index))
    return True


def delete_note(model: EditModel, index: int) -> bool:
    if not (0 <= index < len(model.notes)):
        return False
    model.run("删除音符", lambda md: mut_delete_note(md, index))
    return True
