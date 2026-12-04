import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QLabel, QMessageBox, QPushButton, QSpinBox, QVBoxLayout,
    QWidget)

from gui.backend import run_experiment


class ExperimentThread(QThread):
    """Runs all repetitions outside the GUI thread."""
    task_done = pyqtSignal(dict)
    progress = pyqtSignal(float)
    run_done = pyqtSignal(int, dict)
    failed = pyqtSignal(str)

    def __init__(self, config, X=None):
        super().__init__()
        self.config = config
        self.X = X
        self.stop_requested = False

    def run(self):
        try:
            for i in range(self.config["repetitions"]):
                if self.stop_requested:
                    break
                out = run_experiment(
                    self.config, X=self.X,
                    on_task=self.task_done.emit,
                    on_progress=self.progress.emit,
                    should_stop=lambda: self.stop_requested)
                out["config"] = self.config
                self.run_done.emit(i + 1, out)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


def _spin(minimum, maximum, value):
    box = QSpinBox()
    box.setRange(minimum, maximum)
    box.setValue(value)
    return box


def _combo(items):
    box = QComboBox()
    for text, data in items:
        box.addItem(text, data)
    return box


class ConfigureRun(QWidget):
    started = pyqtSignal(dict)            # config
    run_done = pyqtSignal(int, dict)      # run number, result
    task_done = pyqtSignal(dict)
    progress = pyqtSignal(float)
    finished = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.thread = None
        self.loaded_X = None

        self.problem = _combo([("K-Means", "kmeans"),
                               ("Monte Carlo", "montecarlo")])

        # K-Means parameters
        self.dataset_size = _spin(100, 1_000_000, 100_000)
        self.k = _spin(1, 100, 3)
        self.data_label = QLabel("Synthetic data")
        load_btn = QPushButton("Load CSV")
        load_btn.clicked.connect(self.load_csv)
        synth_btn = QPushButton("Use synthetic")
        synth_btn.clicked.connect(self.use_synthetic)
        data_row = QHBoxLayout()
        data_row.addWidget(self.data_label)
        data_row.addWidget(load_btn)
        data_row.addWidget(synth_btn)

        self.kmeans_box = QGroupBox("K-Means")
        form = QFormLayout(self.kmeans_box)
        form.addRow("Data", data_row)
        form.addRow("Dataset size", self.dataset_size)
        form.addRow("K", self.k)

        # Monte Carlo parameters
        self.n_simulations = _spin(1_000, 10_000_000, 1_000_000)
        self.n_assets = _spin(3, 50, 3)
        self.confidence = QDoubleSpinBox()
        self.confidence.setDecimals(3)
        self.confidence.setRange(0.5, 0.999)
        self.confidence.setSingleStep(0.01)
        self.confidence.setValue(0.95)

        self.mc_box = QGroupBox("Monte Carlo")
        form = QFormLayout(self.mc_box)
        form.addRow("Simulations", self.n_simulations)
        form.addRow("Assets", self.n_assets)
        form.addRow("Confidence level", self.confidence)

        # Execution parameters
        self.mode = _combo([("Sequential", "sequential"),
                            ("Multi-core", "multiprocessing"),
                            ("Distributed (Dask)", "distributed")])
        self.n_workers = _spin(1, 32, 4)
        self.chunk_size = _spin(100, 1_000_000, 10_000)
        self.scheduling = _combo([("Dynamic", "dynamic"),
                                  ("Static", "static")])
        self.repetitions = _spin(1, 20, 3)
        self.seed = _spin(0, 1_000_000, 42)

        exec_box = QGroupBox("Execution")
        form = QFormLayout(exec_box)
        form.addRow("Mode", self.mode)
        form.addRow("Workers", self.n_workers)
        form.addRow("Chunk size", self.chunk_size)
        form.addRow("Scheduling", self.scheduling)
        form.addRow("Repetitions", self.repetitions)
        form.addRow("Random seed", self.seed)

        self.start_btn = QPushButton("Start")
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        self.start_btn.clicked.connect(self.start)
        self.stop_btn.clicked.connect(self.stop)
        buttons = QHBoxLayout()
        buttons.addWidget(self.start_btn)
        buttons.addWidget(self.stop_btn)

        self.status = QLabel("Ready")
        self.status.setWordWrap(True)

        layout = QVBoxLayout(self)
        for widget in (self.problem, self.kmeans_box, self.mc_box, exec_box):
            layout.addWidget(widget)
        layout.addLayout(buttons)
        layout.addWidget(self.status)
        layout.addStretch()

        self.problem.currentIndexChanged.connect(self.update_fields)
        self.mode.currentIndexChanged.connect(self.update_fields)
        self.update_fields()

    # ---------------------------------------------------------- inputs
    def update_fields(self):
        problem = self.problem.currentData()
        mode = self.mode.currentData()
        self.kmeans_box.setVisible(problem == "kmeans")
        self.mc_box.setVisible(problem == "montecarlo")
        self.n_workers.setEnabled(mode != "sequential")
        # K-Means on Dask does not support scheduling yet
        self.scheduling.setEnabled(
            mode == "multiprocessing"
            or (mode == "distributed" and problem == "montecarlo"))

    def load_csv(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load dataset", "", "CSV files (*.csv)")
        if not path:
            return
        try:
            with open(path, encoding="utf-8-sig") as f:
                first = f.readline()
            try:
                [float(v) for v in first.split(",")]
                header_rows = 0
            except ValueError:
                header_rows = 1
            X = np.loadtxt(path, delimiter=",", skiprows=header_rows,
                           ndmin=2, encoding="utf-8-sig")
            if len(X) == 0 or not np.isfinite(X).all():
                raise ValueError("The file is empty or has invalid values")
        except Exception as exc:
            QMessageBox.warning(self, "Could not load file", str(exc))
            return
        self.loaded_X = X
        self.data_label.setText(f"{len(X):,} points, {X.shape[1]} features")
        self.dataset_size.setEnabled(False)

    def use_synthetic(self):
        self.loaded_X = None
        self.data_label.setText("Synthetic data")
        self.dataset_size.setEnabled(True)

    def get_config(self):
        size = (len(self.loaded_X) if self.loaded_X is not None
                else self.dataset_size.value())
        return {
            "problem": self.problem.currentData(),
            "execution_mode": self.mode.currentData(),
            "n_workers": (1 if self.mode.currentData() == "sequential"
                          else self.n_workers.value()),
            "chunk_size": self.chunk_size.value(),
            "scheduling_type": self.scheduling.currentData(),
            "repetitions": self.repetitions.value(),
            "random_seed": self.seed.value(),
            "dataset_size": size,
            "k": self.k.value(),
            "n_simulations": self.n_simulations.value(),
            "n_assets": self.n_assets.value(),
            "confidence_level": self.confidence.value(),
        }

    # ---------------------------------------------------------- running
    def is_running(self):
        return self.thread is not None and self.thread.isRunning()

    def start(self):
        config = self.get_config()
        if config["problem"] == "kmeans" and config["k"] > config["dataset_size"]:
            QMessageBox.warning(self, "Invalid input",
                                "K cannot be larger than the dataset size.")
            return

        X = self.loaded_X if config["problem"] == "kmeans" else None
        self.thread = ExperimentThread(config, X)
        self.thread.task_done.connect(self.task_done)
        self.thread.progress.connect(self.progress)
        self.thread.run_done.connect(self.on_run_done)
        self.thread.failed.connect(self.on_failed)
        self.thread.finished.connect(self.on_finished)

        self.had_error = False
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.status.setText("Running...")
        self.started.emit(config)
        self.thread.start()

    def stop(self):
        self.thread.stop_requested = True
        self.stop_btn.setEnabled(False)
        self.status.setText("Stopping at the next safe point...")

    def on_run_done(self, number, result):
        self.status.setText(
            f"Run {number} done in {result['execution_time']:.2f} s")
        self.run_done.emit(number, result)

    def on_failed(self, message):
        self.had_error = True
        self.status.setText(f"Failed: {message}")

    def on_finished(self):
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        if self.thread.stop_requested:
            self.status.setText("Stopped")
        elif not self.had_error:
            self.status.setText("Finished. " + self.status.text())
        self.finished.emit()