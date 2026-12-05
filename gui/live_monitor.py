import queue
import threading
import time

import psutil
from PyQt6.QtCore import QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QPlainTextEdit,
    QProgressBar, QPushButton, QSpinBox, QVBoxLayout, QWidget)

from fault_tolerance.fault_tolerance import kmeans_scenario, montecarlo_scenario
from monitoring.monitoring import Monitor


class LiveMonitor(QWidget):
    fault_running = pyqtSignal(bool)

    def __init__(self):
        super().__init__()
        self.monitor = None          # Monitor of the current experiment
        self.fault_thread = None
        self.messages = queue.Queue()
        self.repetitions = 1
        self.runs_done = 0
        self.fraction = 0.0

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1000)

        status_box = QGroupBox("Status")
        form = QFormLayout(status_box)
        self.labels = {}
        for key, title in (("mode", "Current mode"),
                           ("workers", "Active workers"),
                           ("completed", "Completed tasks"),
                           ("failed", "Failed / retried tasks"),
                           ("cpu", "CPU usage"),
                           ("ram", "System RAM"),
                           ("run_ram", "App RAM (peak)"),
                           ("elapsed", "Elapsed time")):
            self.labels[key] = QLabel("-")
            form.addRow(title, self.labels[key])

        self.fault_problem = QComboBox()
        self.fault_problem.addItem("Monte Carlo", montecarlo_scenario)
        self.fault_problem.addItem("K-Means", kmeans_scenario)
        self.fault_workers = QSpinBox()
        self.fault_workers.setRange(2, 16)
        self.fault_workers.setValue(4)
        self.fault_btn = QPushButton("Run failure scenario")
        self.fault_btn.clicked.connect(self.start_fault)

        fault_box = QGroupBox("Fault tolerance (Dask)")
        row = QHBoxLayout(fault_box)
        row.addWidget(self.fault_problem)
        row.addWidget(QLabel("Workers"))
        row.addWidget(self.fault_workers)
        row.addWidget(self.fault_btn)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)

        layout = QVBoxLayout(self)
        layout.addWidget(self.progress_bar)
        layout.addWidget(status_box)
        layout.addWidget(fault_box)
        layout.addWidget(QLabel("Events"))
        layout.addWidget(self.log)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(500)

    # ---------------------------------------------------- experiments
    def start_monitor(self, mode, workers):
        self.runs_done = 0
        self.fraction = 0.0
        self.progress_bar.setValue(0)
        self.labels["mode"].setText(mode)
        self.monitor = Monitor(workers, mode=mode, interval=0.5).start()

    def stop_monitor(self):
        if self.monitor is None:
            return
        self.show_snapshot(self.monitor.stop())
        self.monitor = None

    def on_started(self, config):
        self.repetitions = config["repetitions"]
        self.start_monitor(
            f"{config['problem']} / {config['execution_mode']}",
            config["n_workers"])
        self.fault_btn.setEnabled(False)
        self.log.appendPlainText("Experiment started")

    def on_task(self, record):
        if self.monitor is not None:
            self.monitor.on_task(record)

    def on_progress(self, percent):
        self.fraction = percent / 100

    def on_run_done(self, number, result):
        self.runs_done = number
        self.fraction = 0.0
        word = "stopped after" if result["stopped"] else "done in"
        self.log.appendPlainText(
            f"Run {number} {word} {result['execution_time']:.2f} s")

    def on_finished(self):
        self.progress_bar.setValue(
            int(self.runs_done / self.repetitions * 1000))
        self.stop_monitor()
        self.fault_btn.setEnabled(True)
        self.log.appendPlainText(
            f"Experiment ended ({self.runs_done}/{self.repetitions} runs)")

    # ------------------------------------------------- fault scenario
    def is_busy(self):
        return self.fault_thread is not None

    def start_fault(self):
        scenario = self.fault_problem.currentData()
        workers = self.fault_workers.value()
        self.start_monitor(
            f"Fault tolerance: {self.fault_problem.currentText()}", workers)
        self.progress_bar.setRange(0, 0)    # busy indicator
        self.fault_btn.setEnabled(False)
        self.fault_running.emit(True)
        self.log.appendPlainText("Failure scenario started")

        def work():
            # no GUI calls here, only put messages in the queue
            try:
                out = scenario(
                    n_workers=workers,
                    on_event=lambda ev: self.messages.put(("event", ev)))
                self.messages.put(("done", out))
            except Exception as exc:
                self.messages.put(("error", f"{type(exc).__name__}: {exc}"))

        self.fault_thread = threading.Thread(target=work)
        self.fault_thread.start()

    def read_messages(self):
        while not self.messages.empty():
            kind, data = self.messages.get()
            if kind == "event":
                self.show_event(data)
                continue
            if kind == "done":
                for record in data["records"]:
                    self.monitor.on_task(record)
                self.log.appendPlainText(
                    f"Result correct: {data['correct']} | "
                    f"Recovered: {data['recovered']} | "
                    f"Rescheduled on workers: {data['rescheduled_on']}")
            else:
                self.log.appendPlainText(f"Scenario failed: {data}")
            self.end_fault(success=kind == "done")

    def show_event(self, ev):
        self.monitor.on_event(ev)
        stamp = time.strftime("%H:%M:%S", time.localtime(ev["timestamp"]))
        self.log.appendPlainText(
            f"[{stamp}] {ev['event_type']} | worker {ev['worker_id']} | "
            f"{ev['recovery_status']} | "
            f"tasks: {', '.join(ev['affected_tasks'])}")

    def end_fault(self, success):
        self.fault_thread = None
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setValue(1000 if success else 0)
        self.stop_monitor()
        self.fault_btn.setEnabled(True)
        self.fault_running.emit(False)

    # -------------------------------------------------------- refresh
    def show_snapshot(self, snap):
        values = {
            "workers": str(snap["active_workers"]),
            "completed": str(snap["completed_tasks"]),
            "failed": str(snap["failed_tasks"]),
            "cpu": f"{snap['cpu_percent']:.0f} %",
            "ram": f"{snap['ram_percent']:.0f} % "
                   f"({snap['ram_used_mb'] / 1024:.1f} GB)",
            "run_ram": f"{snap['run_ram_mb']:.0f} MB "
                       f"({snap['peak_ram_mb']:.0f} MB)",
            "elapsed": f"{snap['elapsed_time']:.1f} s",
        }
        for key, text in values.items():
            self.labels[key].setText(text)

    def refresh(self):
        self.read_messages()
        if self.monitor is None:
            # idle: only the machine usage changes
            self.labels["cpu"].setText(f"{psutil.cpu_percent():.0f} %")
            ram = psutil.virtual_memory()
            self.labels["ram"].setText(
                f"{ram.percent:.0f} % ({ram.used / 1024**3:.1f} GB)")
            return
        self.show_snapshot(self.monitor.snapshot())
        if self.fault_thread is None:
            done = (self.runs_done + self.fraction) / self.repetitions
            self.progress_bar.setValue(int(min(done, 1.0) * 1000))