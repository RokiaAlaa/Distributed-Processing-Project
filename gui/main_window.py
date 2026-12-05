from PyQt6.QtWidgets import QMainWindow, QMessageBox, QTabWidget
from gui.results import Results

from gui.configure_run import ConfigureRun
from gui.live_monitor import LiveMonitor


def _placeholder(text):
    label = QLabel(text)
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    return label


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Distributed Processing")
        self.resize(1000, 700)

        self.configure = ConfigureRun()
        self.monitor = LiveMonitor()
        self.results = Results()

        self.tabs = QTabWidget()
        self.tabs.addTab(self.configure, "Configure && Run")
        self.tabs.addTab(self.monitor, "Live Monitor")
        self.tabs.addTab(self.results, "Results")        
        self.setCentralWidget(self.tabs)

        self.configure.started.connect(self.monitor.on_started)
        self.configure.task_done.connect(self.monitor.on_task)
        self.configure.progress.connect(self.monitor.on_progress)
        self.configure.run_done.connect(self.monitor.on_run_done)
        self.configure.finished.connect(self.monitor.on_finished)
        # no experiment while the failure scenario is running
        self.monitor.fault_running.connect(
            self.configure.start_btn.setDisabled)

        self.configure.run_done.connect(self.results.add_result)
    def closeEvent(self, event):
        if self.configure.is_running() or self.monitor.is_busy():
            QMessageBox.information(
                self, "Experiment running",
                "Stop the experiment or wait for it to finish.")
            event.ignore()
        else:
            event.accept()