from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_qtagg import (FigureCanvasQTAgg,
                                               NavigationToolbar2QT)
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QComboBox, QHBoxLayout, QLabel, QPushButton,
                             QTabWidget, QVBoxLayout, QWidget)

from visualization.charts import (plot_chunk_size_effect, plot_execution_time,
                                  plot_speedup_efficiency,
                                  plot_worker_timeline)

CSV_DIR = Path(__file__).resolve().parents[1] / "results" / "csv"

# problem name -> (results file, summary file), written by experiments.py
FILES = {
    "K-Means": ("kmeans_dataset_size_results.csv",
                "kmeans_dataset_size_summary.csv"),
    "Monte Carlo": ("montecarlo_results.csv", "montecarlo_summary.csv"),
}


class ChartsView(QWidget):
    def __init__(self):
        super().__init__()
        self.problem = QComboBox()
        self.problem.addItems(FILES)
        self.problem.currentTextChanged.connect(self.load_experiments)
        reload_btn = QPushButton("Reload")
        reload_btn.clicked.connect(self.load_experiments)

        top = QHBoxLayout()
        top.addWidget(QLabel("Experiment charts for"))
        top.addWidget(self.problem)
        top.addWidget(reload_btn)
        top.addStretch()

        self.tabs = QTabWidget()
        self.pages = {}
        for name in ("Execution time", "Speedup and efficiency",
                     "Chunk size effect", "Worker timeline"):
            page = QWidget()
            QVBoxLayout(page)
            self.pages[name] = page
            self.tabs.addTab(page, name)

        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.tabs)
        self.setMinimumHeight(320)

        self.show_message("Worker timeline", "Select a run in the history")
        self.load_experiments()

    def clear(self, name):
        layout = self.pages[name].layout()
        while layout.count():
            layout.takeAt(0).widget().deleteLater()
        return layout

    def show_message(self, name, text):
        label = QLabel(text)
        label.setWordWrap(True)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.clear(name).addWidget(label)

    def show_chart(self, name, make_figure):
        try:
            fig = make_figure()
        except Exception as exc:
            self.show_message(name, f"No chart: {exc}")
            return
        plt.close(fig)      # the GUI owns the figure, not pyplot
        fig.set_layout_engine("tight")   # re-fit labels on every resize
        canvas = FigureCanvasQTAgg(fig)
        layout = self.clear(name)
        layout.addWidget(NavigationToolbar2QT(canvas, self.pages[name]))
        layout.addWidget(canvas)

    def load_experiments(self):
        problem = self.problem.currentText()
        results, summary = FILES[problem]
        for name, plot, filename in (
                ("Execution time", plot_execution_time, results),
                ("Speedup and efficiency", plot_speedup_efficiency, summary),
                ("Chunk size effect", plot_chunk_size_effect,
                 "chunk_size_results.csv")):
            self.show_chart(
                name, lambda: plot(pd.read_csv(CSV_DIR / filename), problem))

    def show_run(self, result):
        """Worker timeline of one run from the history."""
        problem = ("K-Means" if result["problem"] == "kmeans"
                   else "Monte Carlo")
        self.problem.setCurrentText(problem)
        if not result["records"]:
            self.show_message("Worker timeline", "This run has no records")
            return
        # plot_worker_timeline only keeps mode "multiprocessing",
        # so label the records that way and put the real mode in the title
        records = [{**r, "problem": problem, "mode": "multiprocessing"}
                   for r in result["records"]]

        def make():
            fig = plot_worker_timeline(records, problem)
            fig.axes[0].set_title(
                f"{problem} - Worker Timeline ({result['mode']})")
            return fig

        self.show_chart("Worker timeline", make)