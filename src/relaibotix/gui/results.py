"""Qt result dashboard backed by publication output files."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from . import theme
from .model_view import ModelView
from .widgets import DataFrameModel, DataTable, KpiCard, PlotPanel, pretty_component, pretty_unit, sci

__all__ = ["DataFrameModel", "DataTable", "PlotPanel", "ResultsView", "_GRID"]
_GRID = "#e7eaef"  # kept for older imports; plots use the active theme


class ResultsView(QTabWidget):
    """Interactive plots and sortable tables for one completed run."""

    def __init__(self) -> None:
        super().__init__()
        self._output: Path | None = None
        self._segments = pd.DataFrame()

        # ---------------------------------------------------------------- overview
        overview = QWidget()
        layout = QVBoxLayout(overview)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)
        self.summary = QLabel("Validate an input or run an analysis to begin.")
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.summary)
        kpis = QGridLayout()
        kpis.setSpacing(10)
        self.kpi_pf = KpiCard("Failure probability per execution, P_F")
        self.kpi_mttf = KpiCard("MTTF in repeated operation")
        self.kpi_runs = KpiCard("Analyzed executions")
        self.kpi_time = KpiCard("Mean duration per execution")
        for i, card in enumerate((self.kpi_pf, self.kpi_mttf, self.kpi_runs, self.kpi_time)):
            kpis.addWidget(card, 0, i)
        layout.addLayout(kpis)
        self.badges = QHBoxLayout()
        self.badges.setSpacing(8)
        layout.addLayout(self.badges)
        self.contribution = PlotPanel(toolbar=False, figsize=(4.5, 2.8))
        self.mini_spider = PlotPanel(toolbar=False, figsize=(4.0, 2.8))
        plots = QSplitter(Qt.Orientation.Horizontal)
        plots.addWidget(self.contribution)
        plots.addWidget(self.mini_spider)
        plots.setSizes((560, 440))
        layout.addWidget(plots, 1)
        self._overview_widgets_visible(False)

        # ---------------------------------------------------------------- behavior
        self.joint_travel = PlotPanel()
        self.skill_duration = PlotPanel()
        behavior = QSplitter(Qt.Orientation.Horizontal)
        behavior.addWidget(self.joint_travel)
        behavior.addWidget(self.skill_duration)
        behavior.setSizes((500, 500))
        self.velocity_exposure = PlotPanel()
        self.effort_exposure = PlotPanel()
        exposure = QSplitter(Qt.Orientation.Horizontal)
        exposure.addWidget(self.velocity_exposure)
        exposure.addWidget(self.effort_exposure)
        exposure.setSizes((500, 500))
        self.episode_box = QComboBox()
        self.episode_box.currentTextChanged.connect(self._timeline)
        self.timeline = PlotPanel()
        timeline = QWidget()
        timeline_layout = QVBoxLayout(timeline)
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Recorded execution"))
        controls.addWidget(self.episode_box, 1)
        timeline_layout.addLayout(controls)
        timeline_layout.addWidget(self.timeline, 1)
        behavior_tabs = QTabWidget()
        behavior_tabs.addTab(behavior, "Summary")
        behavior_tabs.addTab(exposure, "Velocity and effort")
        behavior_tabs.addTab(timeline, "Skill timeline")

        # ---------------------------------------------------------------- reliability
        self.skill_failure = PlotPanel()
        self.sensitivity = PlotPanel()
        self.model = ModelView()
        self.tables = QTabWidget()
        self.skill_table = DataTable()
        self.joint_table = DataTable()
        self.skill_reliability_table = DataTable()
        self.component_table = DataTable()
        self.sensitivity_table = DataTable()
        self.tables.addTab(self.skill_table, "Skills")
        self.tables.addTab(self.joint_table, "Components")
        self.tables.addTab(self.skill_reliability_table, "Skill reliability")
        self.tables.addTab(self.component_table, "Reliability details")
        self.tables.addTab(self.sensitivity_table, "Sensitivity")
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)

        self.addTab(overview, "Overview")
        self.addTab(behavior_tabs, "Behavior")
        self.addTab(self.model, "Model")
        self.addTab(self.skill_failure, "Reliability")
        self.addTab(self.sensitivity, "Sensitivity")
        self.addTab(self.tables, "Tables")
        self.addTab(self.log, "Details")

    # ---------------------------------------------------------------------- loading
    def load_results(self, output_directory: str | Path) -> None:
        output = Path(output_directory)
        behavior = json.loads((output / "behavior" / "behavior.json").read_text())
        reliability = json.loads((output / "reliability" / "reliability.json").read_text())
        path = output / "reliability" / "sensitivity.csv"
        sensitivity = pd.read_csv(path) if path.is_file() else pd.DataFrame()
        self._data = dict(
            output=output, reliability=reliability, sensitivity=sensitivity,
            segments=pd.DataFrame(behavior["segments"]), joints=pd.DataFrame(behavior["joint_summary"]),
            skills=pd.DataFrame(behavior["skill_summary"]),
            components=pd.DataFrame(reliability["component_failures"]),
            skill_failure=pd.DataFrame(reliability["skill_probabilities"]),
        )
        self._output = output
        d = self._data
        self.skill_table.set_frame(d["skills"])
        self.joint_table.set_frame(d["joints"])
        self.skill_reliability_table.set_frame(d["skill_failure"])
        self.component_table.set_frame(d["components"])
        self.sensitivity_table.set_frame(sensitivity)
        self._load_timeline(d["segments"])
        self.model.load(output, reliability)
        self.redraw()

    def redraw(self) -> None:
        """Draw every plot with the active theme (called after loading and after a theme change)."""

        if self._output is None:
            for panel in (self.contribution, self.mini_spider, self.joint_travel, self.skill_duration,
                          self.velocity_exposure, self.effort_exposure, self.timeline, self.skill_failure,
                          self.sensitivity):
                panel.message("Run an analysis to generate this plot.")
            self.model.redraw()
            return
        d = self._data
        units = self._distance_units(d["components"])
        self._overview(d["output"], d["segments"], d["reliability"], d["sensitivity"])
        self._joint_travel(d["joints"], units)
        self._skill_duration(d["skills"])
        self._exposure(d["joints"], "velocity")
        self._exposure(d["joints"], "effort")
        self._timeline(self.episode_box.currentText())
        self._skill_failure(d["skill_failure"])
        self._spider(self.sensitivity, d["sensitivity"], full=True)
        self.model.redraw()

    # ---------------------------------------------------------------------- overview
    def _overview_widgets_visible(self, visible: bool) -> None:
        for widget in (self.kpi_pf, self.kpi_mttf, self.kpi_runs, self.kpi_time, self.contribution,
                       self.mini_spider):
            widget.setVisible(visible)

    def _overview(self, output: Path, segments: pd.DataFrame, reliability: dict, sensitivity: pd.DataFrame) -> None:
        t = theme.current()
        runs = segments["episode_key"].astype(str).nunique()
        mean_time = float(segments["duration"].sum()) / runs
        failure = float(reliability["dtmc"]["failure_probability"])
        mttf = float(reliability["repeated_run_mttf"]["hours"])
        self._overview_widgets_visible(True)
        self.summary.setText(f"<span style='font-size:15px; font-weight:700'>Analysis complete</span>"
                             f"&nbsp;&nbsp;<span style='color:{t.muted}'>{output}</span>")
        self.kpi_pf.set(sci(failure, 2), f"hazard rate {sci(failure / mean_time, 2)} per second")
        self.kpi_mttf.set(f"{mttf:,.0f} h", f"{mttf / 24 / 365:.2f} years of continuous operation")
        self.kpi_runs.set(f"{runs}", f"{int(segments.shape[0])} skill occurrences")
        self.kpi_time.set(f"{mean_time:.2f} s", "until the end of the last skill")
        while self.badges.count():
            item = self.badges.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        for solver in ("prism", "storm"):
            path = output / "reliability" / f"{solver}.json"
            if path.is_file():
                payload = json.loads(path.read_text())
                mode = "exact" if payload.get("exact") else "approximate"
                badge = QLabel(f"✓ {solver.upper() if solver == 'prism' else 'Storm'} {payload.get('version') or ''} ({mode})")
                badge.setObjectName("badgeOk")
                self.badges.addWidget(badge)
        if self.badges.count() == 0:
            badge = QLabel("Internal solver (enable PRISM or Storm to verify)")
            badge.setObjectName("badge")
            self.badges.addWidget(badge)
        if not sensitivity.empty:
            top = ", ".join(pretty_component(c, short=False) for c in sensitivity.head(3)["component"])
            badge = QLabel(f"Most influential: {top}")
            badge.setObjectName("badge")
            self.badges.addWidget(badge)
        self.badges.addStretch()
        # skill contributions to P_F
        absorption = reliability["dtmc"]["absorption_probabilities"]
        names = {f"skill_{int(r['skill_id'])}": str(r["skill"]) for r in reliability["skill_probabilities"]}
        shares = {names.get(k.removesuffix("_failure"), k): v / failure for k, v in absorption.items()
                  if k.endswith("_failure") and failure > 0}
        ax = self.contribution.axes()
        labels = list(shares)[::-1]
        values = [shares[k] * 100 for k in labels]
        ax.barh(labels, values, color=t.accent, height=0.6)
        for i, v in enumerate(values):
            ax.text(v + 0.8, i, f"{v:.1f} %", va="center", fontsize=8, color=t.muted)
        ax.set_xlabel("Share of P_F (%)")
        ax.set_title("Contribution of each skill")
        ax.grid(axis="x", color=t.grid)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(values) * 1.18 if values else 1)
        self.contribution.canvas.draw_idle()
        self._spider(self.mini_spider, sensitivity, full=False)

    # ---------------------------------------------------------------------- behavior
    @staticmethod
    def _distance_units(component_failures: pd.DataFrame) -> dict[str, str]:
        if component_failures.empty or "distance_unit" not in component_failures:
            return {}
        result: dict[str, str] = {}
        for row in component_failures[["component", "distance_unit"]].itertuples(index=False):
            if pd.notna(row.distance_unit) and str(row.distance_unit).strip():
                result[str(row.component)] = str(row.distance_unit)
        return result

    def _joint_travel(self, joints: pd.DataFrame, distance_units: dict[str, str]) -> None:
        t = theme.current()
        if joints.empty or not distance_units:
            self.joint_travel.message("No joint-distance data are available.")
            return
        values = joints.groupby("joint", as_index=False)["total_traveled_distance"].sum()
        values["unit"] = values["joint"].astype(str).map(distance_units)
        values = values.dropna(subset=["unit"])
        units = sorted(values["unit"].unique())
        self.joint_travel.restyle()
        self.joint_travel.figure.clear()
        for index, unit in enumerate(units, start=1):
            axes = self.joint_travel.figure.add_subplot(1, len(units), index)
            subset = values[values["unit"] == unit].sort_values("total_traveled_distance")
            axes.barh([pretty_component(j) for j in subset["joint"]], subset["total_traveled_distance"],
                      color=t.series[0], height=0.6)
            axes.set_title("Traveled distance per component")
            axes.set_xlabel(f"Total over all executions ({pretty_unit(unit)})")
            axes.grid(axis="x", color=t.grid)
            axes.set_axisbelow(True)
        self.joint_travel.canvas.draw_idle()

    def _skill_duration(self, skills: pd.DataFrame) -> None:
        t = theme.current()
        if skills.empty:
            self.skill_duration.message("No skill-duration data are available.")
            return
        values = skills.sort_values("skill_id")
        axes = self.skill_duration.axes()
        mean = values["total_duration"] / values["n_segments"].clip(lower=1)
        colors = [t.skills[(int(i) - 1) % len(t.skills)] for i in values["skill_id"]]
        axes.bar(values["skill"].astype(str), mean, color=colors, edgecolor=t.border, width=0.6)
        for i, (m, n) in enumerate(zip(mean, values["n_segments"])):
            axes.text(i, m, f"{m:.2f} s\n{int(n)}×", ha="center", va="bottom", fontsize=7.5, color=t.muted)
        axes.set_title("Mean duration per skill occurrence")
        axes.set_ylabel("Duration (s)")
        axes.set_ylim(0, float(mean.max()) * 1.25)
        self.skill_duration.canvas.draw_idle()

    def _exposure(self, joints: pd.DataFrame, kind: str) -> None:
        t = theme.current()
        panel = self.velocity_exposure if kind == "velocity" else self.effort_exposure
        columns = [f"{kind}_time_low", f"{kind}_time_medium", f"{kind}_time_high"]
        if joints.empty or not set(columns).issubset(joints.columns):
            panel.message(f"No {kind} exposure data are available.")
            return
        values = joints.groupby("joint", as_index=False)[columns].sum()
        values["total"] = values[columns].sum(axis=1)
        values = values[values["total"] > 0.0].sort_values("total")
        if values.empty:
            panel.message(f"No measured {kind} exposure is available for this robot configuration.")
            return
        axes = panel.axes()
        left = pd.Series(0.0, index=values.index)
        for column, label, color in zip(columns, ("Low", "Medium", "High"), (t.success, t.warning, t.danger)):
            axes.barh([pretty_component(j) for j in values["joint"]], values[column], left=left, label=label,
                      color=color, height=0.6)
            left = left + values[column]
        axes.set_title(f"Time in {kind} bands")
        axes.set_xlabel("Cumulative time (s)")
        axes.grid(axis="x", color=t.grid)
        axes.grid(axis="y", visible=False)
        axes.legend(loc="lower right")
        panel.canvas.draw_idle()

    def _load_timeline(self, segments: pd.DataFrame) -> None:
        self._segments = segments.copy()
        self.episode_box.blockSignals(True)
        self.episode_box.clear()
        if not segments.empty:
            self.episode_box.addItems(segments["episode_key"].astype(str).drop_duplicates().tolist())
        self.episode_box.blockSignals(False)

    def _timeline(self, episode_key: str) -> None:
        t = theme.current()
        if self._segments.empty or not episode_key:
            self.timeline.message("No timeline is available.")
            return
        values = self._segments[self._segments["episode_key"].astype(str) == str(episode_key)].sort_values(
            "segment_index")
        start = float(values["start_time"].min())
        axes = self.timeline.axes()
        legend: dict[str, str] = {}
        total = float(values["duration"].sum())
        for row in values.itertuples(index=False):
            left = float(row.start_time) - start
            duration = max(float(row.duration), 1e-9)
            color = t.skills[(int(row.skill_id) - 1) % len(t.skills)]
            axes.broken_barh([(left, duration)], (0, 8), facecolors=color, edgecolors=t.surface, linewidth=1.5)
            legend.setdefault(str(row.skill), color)
            if duration >= max(total * 0.04, 0.2):
                axes.text(left + duration / 2.0, 4, str(row.skill), ha="center", va="center", fontsize=8,
                          color=t.text, clip_on=True)
        axes.set_ylim(0, 8)
        axes.set_yticks([])
        axes.set_xlabel("Time from the start of the execution (s)")
        axes.set_title(f"Skill sequence of {episode_key}")
        axes.grid(axis="x", color=t.grid)
        axes.grid(axis="y", visible=False)
        axes.legend(handles=[Patch(facecolor=c, label=n) for n, c in legend.items()], loc="upper center",
                    bbox_to_anchor=(0.5, -0.18), ncol=min(6, len(legend)))
        self.timeline.canvas.draw_idle()

    # ---------------------------------------------------------------------- reliability
    def _skill_failure(self, values: pd.DataFrame) -> None:
        t = theme.current()
        if values.empty:
            self.skill_failure.message("No per-skill reliability data are available.")
            return
        values = values.sort_values("skill_id")
        axes = self.skill_failure.axes()
        colors = [t.skills[(int(i) - 1) % len(t.skills)] for i in values["skill_id"]]
        axes.bar(values["skill"].astype(str), values["bdd_probability"], color=colors, edgecolor=t.danger,
                 linewidth=1.0, width=0.6)
        for i, p in enumerate(values["bdd_probability"]):
            axes.text(i, p, sci(p), ha="center", va="bottom", fontsize=7.5, color=t.muted)
        axes.set_title("Failure probability per skill occurrence, f_k (fault tree, BDD)")
        axes.set_ylabel("Probability")
        axes.set_ylim(0, float(values["bdd_probability"].max()) * 1.2)
        self.skill_failure.canvas.draw_idle()

    def _spider(self, panel: PlotPanel, values: pd.DataFrame, *, full: bool) -> None:
        t = theme.current()
        if values.empty:
            panel.message("Sensitivity analysis was not requested for this run.")
            return
        values = values[values["system_probability_ratio"] > 1.02]  # drop components without influence
        order = sorted(values["component"], key=lambda c: (not str(c).startswith("joint_"), str(c)))
        values = values.set_index("component").loc[order]
        labels = [pretty_component(c, short=True) for c in values.index]
        ratios = values["system_probability_ratio"].astype(float).tolist()
        angles = np.linspace(0.0, 2.0 * np.pi, len(labels), endpoint=False).tolist()
        axes = panel.axes(projection="polar")
        axes.set_theta_offset(np.pi / 2)
        axes.set_theta_direction(-1)
        axes.plot(angles + angles[:1], ratios + ratios[:1], color=t.accent, linewidth=2)
        axes.fill(angles + angles[:1], ratios + ratios[:1], color=t.accent, alpha=0.18)
        axes.scatter(angles, ratios, color=t.accent, s=14, zorder=3)
        axes.set_xticks(angles, labels)
        top = max(ratios) * 1.08
        axes.set_ylim(1.0, top)
        ticks = [v for v in np.arange(1.5, top, 0.5)]
        axes.set_yticks(ticks, [f"{v:.1f}" for v in ticks], color=t.muted, fontsize=7)
        axes.set_rlabel_position(360 / len(labels) / 2)
        axes.grid(color=t.grid)
        axes.spines["polar"].set_color(t.border)
        factor = float(values["requested_factor"].iloc[0]) if "requested_factor" in values else 10
        title = (f"P_F after a ×{factor:g} increase of one component, divided by P_F" if full
                 else "Component sensitivity")
        axes.set_title(title, pad=16)
        panel.canvas.draw_idle()
