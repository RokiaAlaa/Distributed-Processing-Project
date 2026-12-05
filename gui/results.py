import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView, QFileDialog, QHeaderView, QLabel, QMessageBox,
    QPlainTextEdit, QPushButton, QSplitter, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget)

from gui.charts_view import ChartsView

COLUMNS = ["time", "problem", "mode", "workers", "chunk_size", "scheduling",
           "size", "k", "seed", "run", "execution_time", "status", "result"]

HISTORY_FILE = (Path(__file__).resolve().parents[1]
                / "results" / "gui_history.jsonl")


def summary_text(result):
    s = result["summary"]
    if s is None:
        return "Stopped before completion, no result."
    if result["problem"] == "kmeans":
        return (f"Iterations: {s['iterations']}\n"
                f"Inertia (SSE): {s['inertia']:,.2f}\n"
                f"Final centers:\n{np.array(s['centers'])}")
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

        self.load_history()

    # ---------------------------------------------------------- history
    def append_row(self, item):
        self.results.append(item)
        index = self.table.rowCount()
        self.table.insertRow(index)
        for col, name in enumerate(COLUMNS):
            self.table.setItem(
                index, col, QTableWidgetItem(str(item["row"][name])))

    def save_item(self, item):
        try:
            HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
            # default= turns numpy arrays and numbers into plain values
            line = json.dumps(item, default=lambda value: value.tolist())
            with open(HISTORY_FILE, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except (OSError, TypeError, AttributeError) as exc:
            QMessageBox.warning(self, "History not saved", str(exc))

    def load_history(self):
        if not HISTORY_FILE.exists():
            return
        with open(HISTORY_FILE, encoding="utf-8") as f:
            for line in f:
                try:
                    self.append_row(json.loads(line))
                except (ValueError, KeyError):
                    continue      # skip a damaged line
        self.table.scrollToBottom()

    def add_result(self, number, result):
        cfg = result["config"]
        kmeans = result["problem"] == "kmeans"
        s = result["summary"]
        mode = result["mode"]

        row = {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "problem": result["problem"],
            "mode": mode,
            "workers": cfg["n_workers"],
            "chunk_size": cfg["chunk_size"],
            "scheduling": ("" if mode == "sequential"
                           else cfg["scheduling_type"]),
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

        item = {"row": row, "full": result}
        self.append_row(item)
        self.save_item(item)
        self.table.selectRow(self.table.rowCount() - 1)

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