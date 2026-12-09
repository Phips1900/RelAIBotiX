"""Native RelAIBotiX analysis window."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import os
from pathlib import Path
import sys
import traceback

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QUrl, Signal, Slot
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSizePolicy,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from . import theme
from .batch import BatchPage
from .results import ResultsView


class _SignalWriter(io.TextIOBase):
    def __init__(self, signal: Signal) -> None:
        super().__init__()
        self.signal = signal

    def write(self, text: str) -> int:
        if text.strip():
            self.signal.emit(text.rstrip())
        return len(text)


class _WorkerSignals(QObject):
    log = Signal(str)
    finished = Signal(int)
    failed = Signal(str)


class _CommandWorker(QRunnable):
    """Run the shared CLI orchestration in a background Qt thread."""

    def __init__(self, arguments: list[str]) -> None:
        super().__init__()
        self.arguments = arguments
        self.signals = _WorkerSignals()

    @Slot()
    def run(self) -> None:
        from relaibotix.cli import main

        writer = _SignalWriter(self.signals.log)
        try:
            with redirect_stdout(writer), redirect_stderr(writer):
                exit_code = main(self.arguments)
        except BaseException as error:
            detail = "".join(traceback.format_exception_only(type(error), error)).strip()
            self.signals.failed.emit(detail)
            return
        self.signals.finished.emit(exit_code)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("RelAIBotiX")
        self.resize(1320, 900)
        self.thread_pool = QThreadPool.globalInstance()
        self._active_worker: _CommandWorker | None = None
        self._busy_buttons: list[QPushButton] = []
        self._build_ui()
        self._load_robot_configs()
        self._load_detectors()

    def _build_ui(self) -> None:
        central = QWidget()
        central.setObjectName("root")
        root = QVBoxLayout(central)
        root.setContentsMargins(24, 18, 24, 18)
        root.setSpacing(10)

        title = QLabel("RelAIBotiX")
        title.setObjectName("title")
        subtitle = QLabel("Hardware reliability models from recorded robot executions, for any controller")
        subtitle.setObjectName("subtitle")
        titles = QVBoxLayout()
        titles.setSpacing(0)
        titles.addWidget(title)
        titles.addWidget(subtitle)
        header = QHBoxLayout()
        header.addLayout(titles)
        header.addStretch()
        header.addWidget(QLabel("Theme"))
        self.theme_box = QComboBox()
        self.theme_box.addItems(list(theme.THEMES))
        self.theme_box.setCurrentText(theme.current().name)
        self.theme_box.currentTextChanged.connect(self._theme_changed)
        header.addWidget(self.theme_box)
        header.addSpacing(8)
        self.setup_toggle = QPushButton("Hide setup")
        self.setup_toggle.setCheckable(True)
        self.setup_toggle.setChecked(True)
        self.setup_toggle.toggled.connect(self._toggle_setup)
        header.addWidget(self.setup_toggle)
        root.addLayout(header)

        single_page = QWidget()
        single = QVBoxLayout(single_page)
        single.setContentsMargins(10, 10, 10, 10)
        single.setSpacing(10)

        self.setup_container = QWidget()
        setup = QVBoxLayout(self.setup_container)
        setup.setContentsMargins(0, 0, 0, 0)
        setup.setSpacing(8)
        setup.addWidget(self._input_group())
        columns = QHBoxLayout()
        columns.setSpacing(10)
        columns.addWidget(self._skill_group(), 1)
        columns.addWidget(self._analysis_group(), 1)
        setup.addLayout(columns)

        self.advanced_toggle = QToolButton()
        self.advanced_toggle.setText("▸ Advanced settings")
        self.advanced_toggle.setCheckable(True)
        self.advanced_toggle.toggled.connect(self._toggle_advanced)
        self.advanced_group = self._advanced_group()
        self.advanced_group.setVisible(False)

        actions = QHBoxLayout()
        actions.addWidget(self.advanced_toggle)
        actions.addStretch()
        self.validate_button = QPushButton("Validate input")
        self.run_button = QPushButton("Run complete analysis")
        self.run_button.setObjectName("primary")
        self.run_button.setDefault(True)
        self.validate_button.clicked.connect(self._validate)
        self.run_button.clicked.connect(self._run_analysis)
        self._busy_buttons = [self.validate_button, self.run_button, self.import_button]
        actions.addWidget(self.validate_button)
        actions.addWidget(self.run_button)
        setup.addLayout(actions)
        setup.addWidget(self.advanced_group)

        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.progress.setMaximumHeight(8)
        setup.addWidget(self.progress)
        # the setup keeps its natural height; the results view takes the remaining space
        self.setup_container.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        single.addWidget(self.setup_container)

        self.results = ResultsView()
        self.results.setMinimumHeight(260)
        self.summary = self.results.summary
        self.log = self.results.log
        single.addWidget(self.results, 1)

        footer = QHBoxLayout()
        footer.addStretch()
        open_output = QPushButton("Open output folder")
        open_output.clicked.connect(self._open_output)
        footer.addWidget(open_output)
        single.addLayout(footer)

        self.batch_page = BatchPage()
        self.batch_page.run_requested.connect(self._start_batch_worker)
        self.workspace = QTabWidget()
        self.workspace.addTab(single_page, "Single analysis")
        self.workspace.addTab(self.batch_page, "Experiment batch")
        self.workspace.currentChanged.connect(self._workspace_changed)
        root.addWidget(self.workspace, 1)
        self.setCentralWidget(central)

    def _theme_changed(self, name: str) -> None:
        theme.apply_theme(name)
        self.results.redraw()
        self.batch_page.redraw()

    def _workspace_changed(self, index: int) -> None:
        self.setup_toggle.setVisible(index == 0)

    def _toggle_setup(self, visible: bool) -> None:
        self.setup_container.setVisible(visible)
        self.setup_toggle.setText("Hide setup" if visible else "Show setup")

    def _toggle_advanced(self, visible: bool) -> None:
        self.advanced_group.setVisible(visible)
        self.advanced_toggle.setText(("▾" if visible else "▸") + " Advanced settings")

    @staticmethod
    def _path_row(edit: QLineEdit, slot, button_attr: QPushButton | None = None) -> tuple[QHBoxLayout, QPushButton]:
        row = QHBoxLayout()
        row.addWidget(edit, 1)
        button = button_attr or QPushButton("Browse…")
        button.setMaximumWidth(90)
        button.clicked.connect(slot)
        row.addWidget(button)
        return row, button

    def _input_group(self) -> QGroupBox:
        group = QGroupBox("1  Input")
        form = QFormLayout(group)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        self.input_path = QLineEdit()
        self.input_path.setPlaceholderText("Recording in RelAIBotiX HDF5 format")
        row, _ = self._path_row(self.input_path, self._browse_input)
        self.import_button = QPushButton("Import ROS bag…")
        self.import_button.setToolTip("Convert ROS 1 or ROS 2 bags with a topic mapping into an HDF5 input")
        self.import_button.clicked.connect(self._import_rosbag)
        row.addWidget(self.import_button)
        form.addRow("Recording", row)

        self.config_box = QComboBox()
        self.config_box.setEditable(True)
        config_row = QHBoxLayout()
        config_row.addWidget(self.config_box, 1)
        browse_config = QPushButton("Browse…")
        browse_config.setMaximumWidth(90)
        browse_config.clicked.connect(self._browse_config)
        config_row.addWidget(browse_config)
        form.addRow("Robot", config_row)

        self.output_path = QLineEdit(str(Path.cwd() / "artifacts" / "gui_run"))
        row, _ = self._path_row(self.output_path, self._browse_output)
        form.addRow("Output folder", row)
        return group

    def _skill_group(self) -> QGroupBox:
        group = QGroupBox("2  Skill labels")
        layout = QVBoxLayout(group)
        self.labels_detector = QRadioButton("Detect with a pretrained skill detector")
        self.labels_recording = QRadioButton("Use the labels stored in the recording")
        self.labels_detector.setChecked(True)
        hint = QLabel("For example, labels published by a programmed or language-driven controller.")
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        self.detector_box = QComboBox()
        self.detector_box.currentIndexChanged.connect(self._detector_changed)
        self.labels_recording.toggled.connect(self._labels_changed)
        layout.addWidget(self.labels_detector)
        layout.addWidget(self.detector_box)
        layout.addSpacing(4)
        layout.addWidget(self.labels_recording)
        layout.addWidget(hint)
        layout.addStretch()
        return group

    def _analysis_group(self) -> QGroupBox:
        group = QGroupBox("3  Reliability analysis")
        form = QFormLayout(group)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        self.exposure_model = QComboBox()
        self.exposure_model.addItem("Operating time + torque + motion", "additive_normalized")
        self.exposure_model.addItem("Low / medium / high bands", "bands")
        self.exposure_model.addItem("Continuous interpolation", "continuous")
        self.exposure_model.addItem("Normalized velocity × effort × distance", "normalized_product")
        self.exposure_model.addItem("Torque-weighted traveled distance", "torque_distance")
        form.addRow("Exposure", self.exposure_model)
        self.sensitivity = QCheckBox("Component sensitivity, factor")
        self.sensitivity.setChecked(True)
        self.sensitivity_factor = QDoubleSpinBox()
        self.sensitivity_factor.setRange(1.01, 1000.0)
        self.sensitivity_factor.setValue(10.0)
        row = QHBoxLayout()
        row.addWidget(self.sensitivity)
        row.addWidget(self.sensitivity_factor)
        row.addStretch()
        form.addRow("Sensitivity", row)
        self.prism = QCheckBox("PRISM")
        self.storm = QCheckBox("Storm")
        solver_row = QHBoxLayout()
        solver_row.addWidget(self.prism)
        solver_row.addWidget(self.storm)
        solver_row.addStretch()
        form.addRow("Verify (exact)", solver_row)
        return group

    def _advanced_group(self) -> QGroupBox:
        group = QGroupBox("Advanced settings")
        form = QFormLayout(group)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        self.checkpoint_root = QLineEdit(os.environ.get("RELAIBOTIX_CHECKPOINT_ROOT", "artifacts/checkpoints"))
        row, self.checkpoint_root_button = self._path_row(self.checkpoint_root, self._browse_checkpoint_root)
        form.addRow("Checkpoint folder", row)
        self.checkpoint_path = QLineEdit()
        row, self.checkpoint_button = self._path_row(self.checkpoint_path, self._browse_checkpoint)
        form.addRow("Custom checkpoint", row)
        self.modality_box = QComboBox()
        self.modality_box.addItems(("auto", "timeseries", "camera", "hybrid"))
        self.modality_box.currentTextChanged.connect(self._modality_changed)
        self.device_box = QComboBox()
        self.device_box.addItems(("auto", "cpu", "cuda", "mps"))
        row = QHBoxLayout()
        row.addWidget(QLabel("Modality"))
        row.addWidget(self.modality_box)
        row.addSpacing(16)
        row.addWidget(QLabel("Device"))
        row.addWidget(self.device_box)
        row.addStretch()
        form.addRow("Inference", row)
        self.video_path = QLineEdit()
        row, self.video_button = self._path_row(self.video_path, self._browse_video)
        form.addRow("Aligned video folder", row)
        self.prism_path = QLineEdit("prism")
        self.storm_path = QLineEdit("storm")
        row = QHBoxLayout()
        row.addWidget(QLabel("PRISM"))
        row.addWidget(self.prism_path, 1)
        row.addSpacing(16)
        row.addWidget(QLabel("Storm"))
        row.addWidget(self.storm_path, 1)
        form.addRow("Executables", row)
        self._modality_changed()
        return group

    def _load_robot_configs(self) -> None:
        roots = (
            Path(__file__).resolve().parents[3] / "configs" / "robots",
            Path(sys.prefix) / "share" / "relaibotix" / "configs" / "robots",
        )
        seen: set[Path] = set()
        for root in roots:
            for path in sorted(root.glob("*.json")):
                resolved = path.resolve()
                if resolved not in seen:
                    self.config_box.addItem(path.stem.replace("_", " ").title(), str(resolved))
                    seen.add(resolved)

    def _load_detectors(self) -> None:
        self.detector_box.addItem("Automatically select", None)
        try:
            from relaibotix.skilldetector import load_registry

            for detector in load_registry().detectors.values():
                task = f", {detector.task}" if detector.task else ""
                label = (
                    f"{detector.detector_id} — {detector.case_study}{task}, "
                    f"{detector.modality}"
                )
                self.detector_box.addItem(label, detector.detector_id)
        except Exception:
            pass
        self.detector_box.addItem("Custom checkpoint", "__custom__")
        self._detector_changed()

    def _detector_changed(self) -> None:
        custom = (
            self.detector_box.isEnabled()
            and self.detector_box.currentData() == "__custom__"
        )
        self.checkpoint_path.setEnabled(custom)
        self.checkpoint_button.setEnabled(custom)
        self.checkpoint_root.setEnabled(self.detector_box.isEnabled() and not custom)
        self.checkpoint_root_button.setEnabled(self.detector_box.isEnabled() and not custom)

    def _modality_changed(self) -> None:
        needs_video = (
            self.modality_box.isEnabled()
            and self.modality_box.currentText() in {"camera", "hybrid"}
        )
        self.video_path.setEnabled(needs_video)
        self.video_button.setEnabled(needs_video)

    def _labels_changed(self) -> None:
        enabled = not self.labels_recording.isChecked()
        self.detector_box.setEnabled(enabled)
        self.modality_box.setEnabled(enabled)
        self.device_box.setEnabled(enabled)
        self._detector_changed()
        self._modality_changed()

    def _selected_config(self) -> str:
        typed = self.config_box.currentText().strip()
        if Path(typed).is_file():
            return typed
        data = self.config_box.currentData()
        return str(data) if data else typed

    def _require_paths(self, *, output: bool = False) -> bool:
        missing = []
        if not Path(self.input_path.text()).is_file():
            missing.append("an existing HDF5 file")
        if not Path(self._selected_config()).is_file():
            missing.append("an existing robot configuration")
        if output and not self.output_path.text().strip():
            missing.append("an output folder")
        if missing:
            QMessageBox.warning(self, "Missing input", "Please select " + " and ".join(missing) + ".")
            return False
        return True

    def _validate(self) -> None:
        if not self._require_paths():
            return
        self._start_worker([
            "h5", "validate", self.input_path.text(), "--config", self._selected_config()
        ], validation=True)

    def _run_analysis(self) -> None:
        if not self._require_paths(output=True):
            return
        arguments = [
            "run", self.input_path.text(), "--config", self._selected_config(),
            "--output", self.output_path.text(), "--modality", self.modality_box.currentText(),
            "--device", self.device_box.currentText(),
            "--exposure-model", str(self.exposure_model.currentData()),
        ]
        legacy = self.labels_recording.isChecked()
        detector = self.detector_box.currentData()
        if legacy:
            from relaibotix.data import inspect_h5

            if not inspect_h5(self.input_path.text()).skill_labels:
                QMessageBox.warning(
                    self,
                    "No stored labels",
                    "This recording contains no skill labels. Choose a skill detector instead.",
                )
                return
            arguments.append("--labels-from-recording")
        elif detector == "__custom__":
            checkpoint = self.checkpoint_path.text().strip()
            if not Path(checkpoint).is_file():
                QMessageBox.warning(self, "Missing checkpoint", "Please select an existing checkpoint file.")
                return
            arguments.extend(("--checkpoint", checkpoint))
        else:
            try:
                from relaibotix.skilldetector import (
                    load_registry,
                    resolve_checkpoint,
                    select_detector,
                )

                selected = select_detector(
                    load_registry(),
                    self.input_path.text(),
                    detector_id=str(detector) if detector else None,
                    modality=None if self.modality_box.currentText() == "auto" else self.modality_box.currentText(),
                )
                resolve_checkpoint(selected, self.checkpoint_root.text())
                arguments.extend((
                    "--detector", selected.detector_id,
                    "--checkpoint-root", self.checkpoint_root.text(),
                ))
            except Exception as error:
                QMessageBox.warning(
                    self,
                    "No compatible detector",
                    f"{error}\n\nIf the recording already contains skill labels, for example published "
                    "by the controller, choose \"Use the labels stored in the recording\".",
                )
                return
        if self.sensitivity.isChecked():
            arguments.extend(("--sensitivity", str(self.sensitivity_factor.value())))
        if self.prism.isChecked():
            arguments.extend(("--prism", "--prism-executable", self.prism_path.text()))
        if self.storm.isChecked():
            arguments.extend(("--storm", "--storm-executable", self.storm_path.text()))
        if self.video_path.isEnabled():
            video = self.video_path.text().strip()
            if not Path(video).is_dir():
                QMessageBox.warning(self, "Missing video", "Please select the aligned video folder.")
                return
            arguments.extend(("--lerobot-root", video))
        self._start_worker(arguments, validation=False)

    def _start_worker(self, arguments: list[str], *, validation: bool) -> None:
        self.log.clear()
        self.summary.setText("Validation in progress…" if validation else "Analysis in progress…")
        self.results.setCurrentWidget(self.log)
        self.progress.setRange(0, 0)
        for button in self._busy_buttons:
            button.setEnabled(False)
        self.batch_page.run_button.setEnabled(False)
        worker = _CommandWorker(arguments)
        worker.signals.log.connect(self.log.appendPlainText)
        worker.signals.failed.connect(self._failed)
        worker.signals.finished.connect(
            self._validation_finished if validation else self._analysis_finished
        )
        self._active_worker = worker
        self.thread_pool.start(worker)

    def _finish_busy(self) -> None:
        self.progress.setRange(0, 1)
        self.progress.setValue(1)
        for button in self._busy_buttons:
            button.setEnabled(True)
        self.batch_page.run_button.setEnabled(True)
        self._active_worker = None

    def _start_batch_worker(self, arguments: list[str]) -> None:
        if self._active_worker is not None:
            self.batch_page.set_running(False)
            QMessageBox.warning(self, "Analysis running", "Wait for the current operation to finish.")
            return
        for button in self._busy_buttons:
            button.setEnabled(False)
        worker = _CommandWorker(arguments)
        worker.signals.log.connect(self.batch_page.append_log)
        worker.signals.failed.connect(self._batch_failed)
        worker.signals.finished.connect(self._batch_finished)
        self._active_worker = worker
        self.thread_pool.start(worker)

    def _batch_finished(self, exit_code: int) -> None:
        for button in self._busy_buttons:
            button.setEnabled(True)
        self._active_worker = None
        self.batch_page.finished(exit_code)

    def _batch_failed(self, detail: str) -> None:
        for button in self._busy_buttons:
            button.setEnabled(True)
        self._active_worker = None
        self.batch_page.failed(detail)

    def _validation_finished(self, exit_code: int) -> None:
        self._finish_busy()
        if exit_code == 0:
            self.summary.setText("<h3>HDF5 validation passed</h3><p>The file is compatible with the selected robot configuration. Review warnings in Details.</p>")
        else:
            self.summary.setText("<h3>HDF5 validation failed</h3><p>Review the reported errors in Details.</p>")
        self.results.setCurrentIndex(0)

    def _analysis_finished(self, exit_code: int) -> None:
        self._finish_busy()
        if exit_code != 0:
            self.summary.setText("<h3>Analysis did not complete</h3><p>Review Details for the cause.</p>")
            self.results.setCurrentIndex(0)
            return
        try:
            self.results.load_results(self.output_path.text())
        except Exception as error:
            self.summary.setText(
                "<h3>Analysis complete</h3><p>Results were written, but the dashboard "
                f"could not be loaded: {error}</p>"
            )
        self.setup_toggle.setChecked(False)
        self.results.setCurrentIndex(0)

    def _failed(self, detail: str) -> None:
        self._finish_busy()
        self.log.appendPlainText(detail)
        self.summary.setText("<h3>Operation failed</h3><p>Review Details for the cause.</p>")
        self.results.setCurrentWidget(self.log)

    def _import_rosbag(self) -> None:
        bags, _ = QFileDialog.getOpenFileNames(
            self, "Select ROS bags (ROS 1 .bag, or any file inside a ROS 2 bag folder)", "",
            "ROS bags (*.bag *.mcap *.db3);;All files (*)")
        if not bags:
            return
        sources: list[str] = []
        for bag in bags:  # a ROS 2 bag is a folder: use the folder of its .db3/.mcap file
            path = Path(bag)
            source = str(path.parent if path.suffix in {".db3", ".mcap"} else path)
            if source not in sources:
                sources.append(source)
        mapping_dir = Path(__file__).resolve().parents[3] / "configs" / "ros"
        mapping, _ = QFileDialog.getOpenFileName(
            self, "Select the topic and phase mapping", str(mapping_dir), "JSON files (*.json)")
        if not mapping:
            return
        default = str(Path(sources[0]).with_suffix(".h5"))
        output, _ = QFileDialog.getSaveFileName(self, "Save converted recording", default, "HDF5 files (*.h5)")
        if not output:
            return
        self._import_output = output
        self.log.clear()
        self.summary.setText(f"Converting {len(sources)} bag(s)…")
        self.progress.setRange(0, 0)
        for button in self._busy_buttons:
            button.setEnabled(False)
        worker = _CommandWorker(["h5", "from-rosbag", mapping, output, *sources, "--overwrite"])
        worker.signals.log.connect(self.log.appendPlainText)
        worker.signals.failed.connect(self._failed)
        worker.signals.finished.connect(self._import_finished)
        self._active_worker = worker
        self.thread_pool.start(worker)

    def _import_finished(self, exit_code: int) -> None:
        self._finish_busy()
        if exit_code == 0:
            self.input_path.setText(self._import_output)
            self.labels_recording.setChecked(True)
            self.summary.setText(
                "<h3>ROS bags converted</h3><p>The recording now holds the skill labels published by the "
                "controller; they will be used for the analysis.</p>")
        else:
            self.summary.setText("<h3>Conversion failed</h3><p>Review Details for the cause.</p>")
        self.results.setCurrentIndex(0)

    def _browse_input(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select HDF5 file", "", "HDF5 files (*.h5 *.hdf5)")
        if path:
            self.input_path.setText(path)

    def _browse_config(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select robot configuration", "", "JSON files (*.json)")
        if path:
            self.config_box.setEditText(path)

    def _browse_checkpoint(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select detector checkpoint")
        if path:
            self.checkpoint_path.setText(path)

    def _browse_checkpoint_root(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Select checkpoint folder")
        if path:
            self.checkpoint_root.setText(path)

    def _browse_video(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Select aligned video folder")
        if path:
            self.video_path.setText(path)

    def _browse_output(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Select output folder")
        if path:
            self.output_path.setText(path)

    def _open_output(self) -> None:
        path = Path(self.output_path.text())
        if path.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.resolve())))
        else:
            QMessageBox.information(self, "Output folder", "The output folder does not exist yet.")
