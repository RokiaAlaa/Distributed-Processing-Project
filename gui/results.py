import csv
from datetime import datetime

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView, QFileDialog, QHeaderView, QLabel, QMessageBox,
    QPlainTextEdit, QPushButton, QSplitter, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget)

from gui.charts_view import ChartsView

COLUMNS = ["time", "problem", "mode", "workers", "chunk_size", "scheduling",
           "size", "k", "seed", "run", "execution_time", "status", "result"]


def summary_text(result):
    s = result["summary"]
    if s is None:
        return "Stopped before completion, no result."
    if result["problem"] == "kmeans":
        return (f"Iterations: {s['iterations']}\n"
                f"Inertia (SSE): {s['inertia']:,.2f}\n"
                f"Final centers:\n{s['centers']}")
    return (f"Simulations: {s['n_simulations']:,}\n"
            f"Mean return: {s['mean_return']:.6f}\n"
            f"Loss probability: {s['loss_probability']:.4%}\n"
            f"VaR ({s['confidence_level']:.1%}): {s['var']:.6f}\n"
            f"Worst 1% mean loss: {s['worst_case_mean']:.6f}")

class Results(QWidget):
    def __init__(self):
        super().__init__()
        self.results = []     # full results, records are needed for charts

        self.charts = ChartsView()

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents)
        self.table.itemSelectionChanged.connect(self.show_selected)

        self.summary = QPlainTextEdit()
        self.summary.setReadOnly(True)
        self.summary.setPlaceholderText("Select a run to see its result")

        export_btn = QPushButton("Export CSV")
        export_btn.clicked.connect(self.export_csv)

        top = QSplitter(Qt.Orientation.Horizontal)
        top.addWidget(self.charts)
        top.addWidget(self.summary)
        top.setSizes([750, 250])

        history = QWidget()
        history_layout = QVBoxLayout(history)
        history_layout.setContentsMargins(0, 0, 0, 0)
        history_layout.addWidget(QLabel("History"))
        history_layout.addWidget(self.table)
        history_layout.addWidget(export_btn)
        history.setMinimumHeight(220)

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(top)
        splitter.addWidget(history)
        splitter.setSizes([500, 280])

        layout = QVBoxLayout(self)
        layout.addWidget(splitter)

    def add_result(self, number, result):
        cfg = result["config"]
        kmeans = result["problem"] == "kmeans"
        s = result["summary"]
        mode = result["mode"]
        # scheduling does not apply to every mode
        scheduled = mode != "sequential"

        row = {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "problem": result["problem"],
            "mode": mode,
            "workers": cfg["n_workers"],
            "chunk_size": cfg["chunk_size"],
            "scheduling": cfg["scheduling_type"] if scheduled else "",
            "size": cfg["dataset_size"] if kmeans else cfg["n_simulations"],
            "k": cfg["k"] if kmeans else "",
            "seed": cfg["random_seed"],
            "run": number,
            "execution_time": f"{result['execution_time']:.4f}",
            "status": "stopped" if result["stopped"] else "completed",
            "result": ("" if s is None
                       else f"inertia={s['inertia']:.2f}" if kmeans
                       else f"var={s['var']:.6f}"),
        }

        self.results.append({"row": row, "full": result})
        index = self.table.rowCount()
        self.table.insertRow(index)
        for col, name in enumerate(COLUMNS):
            self.table.setItem(index, col, QTableWidgetItem(str(row[name])))
        self.table.selectRow(index)

    def show_selected(self):
        index = self.table.currentRow()
        if 0 <= index < len(self.results):
            self.summary.setPlainText(
                summary_text(self.results[index]["full"]))
            self.charts.show_run(self.results[index]["full"])

    def export_csv(self):
        if not self.results:
            QMessageBox.information(self, "Export", "No results yet.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export CSV", "history.csv", "CSV files (*.csv)")
        if not path:
            return
        try:
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=COLUMNS)
                writer.writeheader()
                writer.writerows(item["row"] for item in self.results)
        except OSError as exc:
            QMessageBox.warning(self, "Export failed", str(exc))