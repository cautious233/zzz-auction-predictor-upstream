import time

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QMessageBox
from qfluentwidgets import PrimaryPushButton

from .launcher import launch_from_manager, running_panel, stop_assistant


class RunButton(PrimaryPushButton):
    def __init__(self, ctx, parent, compact=False):
        super().__init__(parent)
        self.ctx = ctx
        self.compact = compact
        self.panel = None
        self.pending = None
        self.deadline = 0
        self.clicked.connect(self.toggle)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(400)
        self.refresh()

    def refresh(self):
        self.panel = running_panel(self.ctx)
        running = self.panel is not None
        if self.pending is not None and running != self.pending and time.monotonic() < self.deadline:
            self.setText("正在启动…" if self.pending else "正在停止…")
            self.setEnabled(False)
            return
        self.pending = None
        self.setEnabled(True)
        if self.compact:
            self.setText("停止" if running else "启动")
        else:
            self.setText("停止估价" if running else "启动估价助手")

    def toggle(self):
        if self.pending is not None:
            return
        try:
            if self.panel:
                stop_assistant(self.ctx, self.panel)
            else:
                launch_from_manager(self.ctx)
            self.pending = self.panel is None
            self.deadline = time.monotonic() + 8
        except OSError as exc:
            QMessageBox.warning(self, "拍卖估价助手", str(exc))
        self.refresh()
