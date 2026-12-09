"""Model tab: generated DTMC, the fault tree of one skill, and the exported PRISM code."""

from __future__ import annotations

import re
from pathlib import Path

from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QSyntaxHighlighter, QTextCharFormat
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from . import theme
from .widgets import PlotPanel, pretty_component, sci


class PrismHighlighter(QSyntaxHighlighter):
    """Syntax highlighting for the PRISM language and property files."""

    KEYWORDS = r"\b(dtmc|ctmc|mdp|module|endmodule|label|rewards|endrewards|init|true|false|const|formula)\b"

    def __init__(self, document) -> None:
        super().__init__(document)
        self.refresh()

    def refresh(self) -> None:
        t = theme.current()

        def fmt(color: str, bold: bool = False, italic: bool = False) -> QTextCharFormat:
            f = QTextCharFormat()
            f.setForeground(QColor(color))
            if bold:
                f.setFontWeight(QFont.Weight.Bold)
            f.setFontItalic(italic)
            return f

        self.rules = [
            (re.compile(self.KEYWORDS), fmt(t.accent, bold=True)),
            (re.compile(r"\b[PR]\{?\"?\w*\"?\}?=\?|\bF\b|\bU\b"), fmt(t.warning, bold=True)),
            (re.compile(r"\b\d+(\.\d+)?([eE][-+]?\d+)?\b"), fmt(t.danger)),
            (re.compile(r"\"[^\"]*\""), fmt(t.success)),
            (re.compile(r"//.*$"), fmt(t.muted, italic=True)),
        ]
        self.rehighlight()

    def highlightBlock(self, text: str) -> None:  # noqa: N802
        for pattern, style in self.rules:
            for match in pattern.finditer(text):
                self.setFormat(match.start(), match.end() - match.start(), style)


class ModelView(QWidget):
    """Shows the generated hybrid model of one run."""

    FILES = (("Single execution (model.pm)", "model.pm"),
             ("Repeated operation (model_repeated_runs.pm)", "model_repeated_runs.pm"),
             ("Properties, single execution (model.pctl)", "model.pctl"),
             ("Properties, repeated operation (model_repeated_runs.pctl)", "model_repeated_runs.pctl"))

    def __init__(self) -> None:
        super().__init__()
        self._reliability: dict | None = None
        self._directory: Path | None = None
        self.chain = PlotPanel(figsize=(6.0, 3.0))
        self.tree = PlotPanel(figsize=(6.0, 3.0))
        self.skill_box = QComboBox()
        self.skill_box.currentTextChanged.connect(self._draw_tree)
        tree_widget = QWidget()
        tree_layout = QVBoxLayout(tree_widget)
        tree_layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.addWidget(QLabel("Fault tree of skill"))
        row.addWidget(self.skill_box, 1)
        tree_layout.addLayout(row)
        tree_layout.addWidget(self.tree, 1)
        left = QSplitter(Qt.Orientation.Vertical)
        left.addWidget(self.chain)
        left.addWidget(tree_widget)
        left.setSizes((420, 380))

        self.file_box = QComboBox()
        for label, _ in self.FILES:
            self.file_box.addItem(label)
        self.file_box.currentIndexChanged.connect(self._show_file)
        self.code = QPlainTextEdit()
        self.code.setReadOnly(True)
        self.code.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.highlighter = PrismHighlighter(self.code.document())
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        file_row = QHBoxLayout()
        file_row.addWidget(QLabel("PRISM export"))
        file_row.addWidget(self.file_box, 1)
        right_layout.addLayout(file_row)
        right_layout.addWidget(self.code, 1)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(left)
        split.addWidget(right)
        split.setSizes((640, 460))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(split)

    # ------------------------------------------------------------------ loading
    def load(self, directory: Path, reliability: dict) -> None:
        self._directory = Path(directory)
        self._reliability = reliability
        names = {f"skill_{int(r['skill_id'])}": str(r["skill"]) for r in reliability["skill_probabilities"]}
        self._names = names
        self.skill_box.blockSignals(True)
        self.skill_box.clear()
        self.skill_box.addItems(list(reliability.get("fault_trees", {}).keys()))
        self.skill_box.blockSignals(False)
        self.redraw()
        self._show_file()

    def redraw(self) -> None:
        self.highlighter.refresh()
        if self._reliability is None:
            return
        self._draw_chain()
        self._draw_tree(self.skill_box.currentText())

    def _show_file(self) -> None:
        if self._directory is None:
            self.code.setPlainText("Run an analysis to see the exported PRISM model.")
            return
        path = self._directory / "reliability" / self.FILES[self.file_box.currentIndex()][1]
        self.code.setPlainText(path.read_text() if path.is_file() else f"{path.name} was not written for this run.")

    # ------------------------------------------------------------------ drawing
    def _draw_chain(self) -> None:
        t = theme.current()
        r = self._reliability
        dtmc = r["dtmc"]
        skills = [s for s in dtmc["states"] if s.startswith("skill_")]
        skills.sort(key=lambda s: int(s.split("_")[1]))
        durations = r.get("repeated_run_mttf", {}).get("state_time_seconds", {})
        x = {"start": 0.0, **{s: float(i + 1) for i, s in enumerate(skills)}, "done": float(len(skills) + 1)}
        y = {k: 0.0 for k in x}
        for s in skills:
            x[f"{s}_failure"], y[f"{s}_failure"] = x[s], -1.35
        ax = self.chain.axes()
        ax.set_axis_off()
        ax.set_aspect("equal")
        radius = 0.3

        def node(key: str, label: str, edge: str, fill: str, text: str) -> None:
            ax.add_patch(Circle((x[key], y[key]), radius, facecolor=fill, edgecolor=edge, linewidth=1.4, zorder=3))
            ax.text(x[key], y[key], label, ha="center", va="center", fontsize=8, color=text, zorder=4)

        def arrow(a: str, b: str, color: str, label: str = "") -> None:
            ax.add_patch(FancyArrowPatch((x[a], y[a]), (x[b], y[b]), arrowstyle="-|>", mutation_scale=11,
                                         color=color, linewidth=1.1, shrinkA=radius * 72 / 2.2,
                                         shrinkB=radius * 72 / 2.2, zorder=2))
            if label:
                ax.text((x[a] + x[b]) / 2, y[a] + 0.07, label, ha="center", va="bottom", fontsize=7, color=color)

        levels: list[tuple[float, float]] = []

        def bracket(a: str, b: str, color: str, label: str) -> None:
            lo, hi = sorted((x[a], x[b]))
            level = 0.75
            while any(not (hi < l0 or lo > l1) and abs(level - lv) < 0.2 for l0, l1, lv in
                      [(l0, l1, lv) for (l0, l1), lv in zip([(p[0], p[1]) for p in levels], [p[2] for p in levels])]):
                level += 0.3
            levels.append((lo, hi, level))
            xa, xb = x[a] + (0.12 if x[b] > x[a] else -0.12), x[b] + (-0.12 if x[b] > x[a] else 0.12)
            ax.plot([xa, xa, xb], [radius, level, level], color=color, lw=1.0, zorder=1)
            ax.add_patch(FancyArrowPatch((xb, level), (xb, radius * 0.9), arrowstyle="-|>", mutation_scale=10,
                                         color=color, linewidth=1.0, zorder=2))
            ax.text((xa + xb) / 2, level + 0.04, label, ha="center", va="bottom", fontsize=7, color=color)

        node("start", "start", t.muted, t.surface, t.text)
        node("done", "done", t.muted, t.surface, t.text)
        for s in skills:
            node(s, self._names.get(s, s).lower(), t.accent, t.accent_soft, t.text)
            node(f"{s}_failure", "F", t.danger, t.surface, t.danger)
            if s in durations:
                ax.text(x[s], y[s] - radius - 0.06, f"{durations[s]:.2f} s", ha="center", va="top",
                        fontsize=7, color=t.accent, bbox=dict(boxstyle="round,pad=0.15", fc=t.surface, ec="none"))
        for source, targets in dtmc["transitions"].items():
            for target, p in targets.items():
                if target not in x or source not in x:
                    continue
                if target.endswith("_failure"):
                    ax.text(x[source] + 0.06, -0.68, sci(p, 2), ha="left", va="center", fontsize=6.5,
                            color=t.danger)
                    arrow(source, target, t.danger)
                elif x[target] == x[source] + 1:
                    arrow(source, target, t.text, label="" if p > 0.999 else f"{p:.2f}")
                else:
                    bracket(source, target, t.muted, f"{p:.2f}")
        ax.set_xlim(-0.6, len(skills) + 1.6)
        top = max([lv for *_, lv in levels], default=0.6) + 0.35
        ax.set_ylim(-1.9, top)
        ax.set_title(f"Generated DTMC  ·  P_F = {sci(dtmc['failure_probability'])} per execution  ·  "
                     f"MTTF = {r['repeated_run_mttf']['hours']:,.0f} h", fontsize=9)
        self.chain.canvas.draw_idle()

    def _draw_tree(self, skill: str) -> None:
        if self._reliability is None or not skill:
            return
        t = theme.current()
        tree = self._reliability["fault_trees"][skill]
        gates, basic = tree["gates"], tree["basic_events"]
        top = tree["top_event"]
        children = gates[top]["children"]
        ax = self.tree.axes()
        ax.set_axis_off()
        n = len(children)
        step = 0.62
        ys = [(n - 1 - i) * step for i in range(n)]
        mid = (ys[0] + ys[-1]) / 2

        def box(cx, cy, text, edge, fill, w=2.1, h=0.46, size=7, ha="center"):
            ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                        facecolor=fill, edgecolor=edge, linewidth=1.0, zorder=3))
            ax.text(cx, cy, text, ha="center", va="center", fontsize=size, color=t.text, zorder=4)

        probability = next((r["bdd_probability"] for r in self._reliability["skill_probabilities"]
                            if str(r["skill"]) == skill), None)
        box(0.0, mid, f"Hardware failure\nduring {skill.lower()}\n{sci(probability) if probability else ''}",
            t.danger, t.surface, w=1.9, h=1.0, size=7.5)
        ax.plot([0.95, 1.55], [mid, mid], color=t.muted, lw=0.9)
        ax.text(1.75, mid, gates[top]["operator"], ha="center", va="center", fontsize=8, fontweight="bold",
                color=t.accent, bbox=dict(boxstyle="round,pad=0.3", facecolor=t.accent_soft, edgecolor=t.accent),
                zorder=4)
        ax.plot([2.25, 2.25], [ys[-1], ys[0]], color=t.muted, lw=0.9, zorder=1)
        ax.plot([1.95, 2.25], [mid, mid], color=t.muted, lw=0.9, zorder=1)
        for child, cy in zip(children, ys):
            ax.plot([2.25, 2.55], [cy, cy], color=t.muted, lw=0.8, zorder=1)
            if child in gates:  # redundant group
                sub = gates[child]["children"]
                label = pretty_component(sub[0].rsplit("_", 1)[0]) if sub else child
                box(3.6, cy, f"{label}: {gates[child]['operator']} of {len(sub)}", t.accent, t.accent_soft)
                for j, leaf in enumerate(sub):
                    lx = 5.05 + j * 0.85
                    ax.plot([4.65 if j == 0 else lx - 0.85 + 0.38, lx - 0.38], [cy, cy], color=t.muted, lw=0.8)
                    ax.text(lx, cy, sci(basic[leaf], 1), ha="center", va="center", fontsize=6.5, color=t.muted,
                            bbox=dict(boxstyle="round,pad=0.2", fc=t.surface, ec=t.border))
            else:
                box(3.6, cy, f"{pretty_component(child)}   {sci(basic[child], 2)}", t.border, t.surface2)
        ax.set_xlim(-1.05, 6.6)
        ax.set_ylim(-0.5, ys[0] + 0.5)
        ax.set_title(f"Fault tree of {skill.lower()}: basic-event probabilities per occurrence", fontsize=9)
        self.tree.canvas.draw_idle()
