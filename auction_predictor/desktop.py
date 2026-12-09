import ctypes
import html
import json
import os
import sqlite3
import sys
import time
from ctypes import wintypes
from pathlib import Path

import cv2
import numpy as np
import win32gui
from PySide6 import QtCore as C
from PySide6 import QtGui as G
from PySide6 import QtWidgets as W

from .estimate import load_model
from .reader import Reader
from .session import Session


def price(n):
    return f"{n / 10000:,.2f} 万"


def game_image():
    handles = []

    titles = {"绝区零", "絕區零", "Zenless Zone Zero"}

    def collect(hwnd, _):
        if (
            win32gui.IsWindowVisible(hwnd)
            and not win32gui.IsIconic(hwnd)
            and win32gui.GetWindowText(hwnd).strip() in titles
        ):
            handles.append(hwnd)
        return True

    win32gui.EnumWindows(collect, None)
    if not handles:
        return None
    hwnd = handles[0]
    x, y = win32gui.ClientToScreen(hwnd, (0, 0))
    _, _, w, h = win32gui.GetClientRect(hwnd)
    # Grab the game client in physical desktop coordinates, including secondary monitors.
    from PIL import ImageGrab

    if w < 100 or h < 100:
        return None
    rgb = np.asarray(ImageGrab.grab(bbox=(x, y, x + w, y + h), all_screens=True))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


class Worker(C.QObject):
    done = C.Signal(object)

    def __init__(self, folder):
        super().__init__()
        self.folder = folder
        self.session = Session(load_model())
        self.venue = "新贵场"
        self.history = folder / "场次样本.sqlite"
        self.reader = None
        self.signature = None

    def venue_model(self, venue):
        if venue == "新贵场":
            return load_model()
        with sqlite3.connect(self.history) as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS samples(venue TEXT, lo INTEGER, hi INTEGER, value INTEGER, cost INTEGER, PRIMARY KEY(venue,lo,hi,value,cost))"
            )
            samples = db.execute(
                "SELECT lo,hi,value FROM samples WHERE venue=? ORDER BY rowid DESC LIMIT 100",
                (venue,),
            ).fetchall()
        if len(samples) < 5:
            return None
        return {"fractions": [(v - lo) / (hi - lo) for lo, hi, v in samples]}

    @C.Slot(bool, str)
    def scan(self, archive, venue):
        try:
            if venue != self.venue:
                self.session = Session(self.venue_model(venue))
                self.venue = venue
                self.signature = None
            pic = game_image()
            if pic is None:
                self.done.emit({"status": "等待绝区零游戏窗口"})
                return
            if self.reader is None:
                self.reader = Reader()
            capture = time.time()
            start = time.perf_counter()
            f = self.reader.read(pic)
            parsed = time.perf_counter()
            if (
                self.venue != "新贵场"
                and f.result
                and self.session.last_result != f.result
                and self.session.round_no == 5
                and self.session.bounds
            ):
                lo, hi = self.session.bounds
                value, cost = f.result
                if 0 < lo < hi and value > 0:
                    with sqlite3.connect(self.history) as db:
                        db.execute(
                            "INSERT OR IGNORE INTO samples VALUES(?,?,?,?,?)",
                            (venue, lo, hi, value, cost),
                        )
                    self.session.model = self.venue_model(venue)
            self.session.ingest(f)
            state = self.session.snapshot()
            signature = (f.scene, repr(f.raw), repr(state))
            event = None
            if signature != self.signature and f.scene in (
                "board",
                "drawer",
                "settlement",
            ):
                event = dict(
                    captured=capture,
                    venue=venue,
                    scene=f.scene,
                    ocr=f.raw,
                    read_ms=round((parsed - start) * 1000, 1),
                    estimate_ms=round((time.perf_counter() - parsed) * 1000, 1),
                    **state,
                )
                if archive:
                    shots = self.folder / "frames"
                    shots.mkdir(exist_ok=True)
                    path = shots / (str(time.time_ns()) + ".jpg")
                    ok, encoded = cv2.imencode(
                        ".jpg", pic, [cv2.IMWRITE_JPEG_QUALITY, 86]
                    )
                    if ok:
                        path.write_bytes(encoded.tobytes())
                        event["image"] = str(path.relative_to(self.folder))
            self.signature = signature
            status = {
                "board": "盘面",
                "drawer": "已有线索",
                "settlement": "结算",
                "idle": "等待拍卖画面",
                "unsupported_aspect": "当前仅支持 16:9 游戏窗口",
            }[f.scene]
            self.done.emit({"status": status, "state": state, "event": event})
        except Exception as err:  # noqa: BLE001 - every worker request must release the UI's busy flag
            self.done.emit({"status": "捕获失败 · " + str(err)})

    @C.Slot()
    def reset(self):
        self.session.clear()
        self.signature = None
        if self.reader:
            self.reader.cache.clear()


class Bars(W.QWidget):
    def __init__(self):
        super().__init__()
        self.values = []
        self.setFixedHeight(28)

    def paintEvent(self, _):
        if not self.values:
            return
        p = G.QPainter(self)
        step = self.width() / len(self.values)
        peak = max(1, max(self.values))
        for i, n in enumerate(self.values):
            h = (self.height() - 1) * n / peak
            p.fillRect(
                C.QRectF(i * step, self.height() - h, max(1, step - 2), h),
                G.QColor("#73caad"),
            )


class Hud(W.QWidget):
    def __init__(self):
        super().__init__(
            None,
            C.Qt.WindowType.Tool
            | C.Qt.WindowType.WindowStaysOnTopHint
            | C.Qt.WindowType.FramelessWindowHint
            | C.Qt.WindowType.WindowDoesNotAcceptFocus,
        )
        self.passthrough = True
        self.setWindowFlag(C.Qt.WindowType.WindowTransparentForInput, True)
        self.setStyleSheet(
            "background:#182329;color:#f2f5f6; font: 13px 'Microsoft YaHei UI'"
        )
        self.setWindowOpacity(0.86)
        box = W.QVBoxLayout(self)
        self.label = W.QLabel("等待拍卖画面")
        self.chart = Bars()
        box.addWidget(self.label)
        box.addWidget(self.chart)
        self.move(16, 80)
        self.setFixedWidth(290)

    def showEvent(self, event):
        super().showEvent(event)
        ctypes.windll.user32.SetWindowDisplayAffinity(
            wintypes.HWND(int(self.winId())), 0x11
        )

    def mousePressEvent(self, event):
        if event.button() == C.Qt.MouseButton.LeftButton and self.windowHandle():
            self.windowHandle().startSystemMove()


class Hotkeys(C.QAbstractNativeEventFilter):
    def __init__(self, handler):
        super().__init__()
        self.handler = handler
        self.ids = [
            i
            for i, k in enumerate((0x4F, 0x48, 0x26, 0x28), start=101)
            if ctypes.windll.user32.RegisterHotKey(None, i, 0x4003, k)
        ]

    def nativeEventFilter(self, typ, msg):
        if bytes(typ) in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
            m = wintypes.MSG.from_address(int(msg))
            if m.message == 0x312 and m.wParam in self.ids:
                self.handler(m.wParam)
                return True, 0
        return False, 0


class Panel(W.QWidget):
    scan = C.Signal(bool, str)
    reset_session = C.Signal()

    def __init__(self, folder):
        super().__init__()
        self.folder = folder
        self.busy = False
        self.discard_pending = False
        self.setWindowTitle("一条龙 · 拍卖估价")
        self.resize(530, 380)
        self.hud = Hud()
        self.hud.show()
        layout = W.QVBoxLayout(self)
        self.status = W.QLabel("正在启动")
        self.venue = W.QComboBox()
        self.venue.addItems(["新贵场", "大众场", "富豪场"])
        self.venue.currentTextChanged.connect(self.new_game)
        layout.addWidget(self.venue)
        self.details = W.QPlainTextEdit(readOnly=True)
        self.record = W.QCheckBox("文字变化时保存游戏客户区截图")
        layout.addWidget(self.status)
        layout.addWidget(self.details)
        layout.addWidget(self.record)
        buttons = W.QHBoxLayout()
        layout.addLayout(buttons)
        self.capture = W.QCheckBox("捕获")
        self.capture.setChecked(True)
        buttons.addWidget(self.capture)
        reset = W.QPushButton("开始新局")
        reset.clicked.connect(self.new_game)
        buttons.addWidget(reset)
        hud = W.QPushButton("显示/隐藏 HUD")
        hud.clicked.connect(lambda: self.hotkey(102))
        buttons.addWidget(hud)
        page = W.QPushButton("网页详情")
        page.clicked.connect(
            lambda: G.QDesktopServices.openUrl(
                C.QUrl.fromLocalFile(str(folder / "本局.html"))
            )
        )
        buttons.addWidget(page)
        self.thread = C.QThread(self)
        self.worker = Worker(folder)
        self.worker.moveToThread(self.thread)
        self.thread.finished.connect(self.worker.deleteLater)
        self.scan.connect(self.worker.scan)
        self.reset_session.connect(self.worker.reset)
        self.worker.done.connect(self.update_view)
        self.thread.start()
        self.timer = C.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(500)
        self.keys = Hotkeys(self.hotkey)
        W.QApplication.instance().installNativeEventFilter(self.keys)
        helptext = W.QLabel(
            "Ctrl+Alt+O 穿透   H 显隐   ↑↓ 透明度"
            if len(self.keys.ids) == 4
            else "部分全局快捷键已被占用，可用面板按钮显示 HUD"
        )
        layout.addWidget(helptext)
        affinity = ctypes.windll.user32.SetWindowDisplayAffinity
        affinity(wintypes.HWND(int(self.winId())), 0x11)
        self.write_page("等待拍卖画面")

    def new_game(self):
        self.discard_pending = self.busy
        self.reset_session.emit()
        self.hud.label.setText("等待新盘面")
        self.hud.chart.values = []
        self.hud.chart.update()
        self.details.clear()
        self.write_page("等待新盘面")

    def tick(self):
        if self.capture.isChecked() and not self.busy:
            self.busy = True
            self.scan.emit(self.record.isChecked(), self.venue.currentText())

    def hotkey(self, key):
        if key == 101:
            self.hud.passthrough = not self.hud.passthrough
            self.hud.setWindowFlag(
                C.Qt.WindowType.WindowTransparentForInput, self.hud.passthrough
            )
            self.hud.show()
        elif key == 102:
            self.hud.setVisible(not self.hud.isVisible())
        else:
            alpha = self.hud.windowOpacity() + (0.08 if key == 103 else -0.08)
            self.hud.setWindowOpacity(min(1, max(0.22, alpha)))

    def write_page(self, detail):
        path = self.folder / "本局.html"
        temp = path.with_suffix(".tmp")
        temp.write_text(
            '<!doctype html><html lang="zh"><meta charset="utf-8"><meta http-equiv="refresh" content="3">'
            "<title>本局估价和线索</title><style>body{font:18px/1.7 system-ui;max-width:56em;margin:3em auto}"
            "pre{white-space:pre-wrap;font:inherit}</style><h1>本局估价和线索</h1><pre>"
            + html.escape(detail)
            + "</pre></html>",
            encoding="utf8",
        )
        os.replace(temp, path)

    def update_view(self, msg):
        self.busy = False
        if self.discard_pending:
            self.discard_pending = False
            return
        self.status.setText(self.venue.currentText() + "  ·  " + msg["status"])
        st = msg.get("state")
        if not st:
            return
        quote = st["quote"]
        clues = st["clues"]
        parts = []
        if quote:
            parts.extend(
                [
                    "建议 " + price(quote["bid"]) + "   期望 " + price(quote["mean"]),
                    "核心 " + price(quote["low"]) + " – " + price(quote["high"]),
                    "模型 2% 上限 " + price(quote["upper"]),
                ]
            )
        else:
            parts.append(
                "等待可信参考估值"
                if self.venue.currentText() == "新贵场"
                else "等待终盘和本场次至少 5 个本机结算样本"
            )
        parts.append(f"已读 {len(clues)} 条线索")
        self.hud.label.setText("\n".join(parts))
        self.hud.chart.values = quote["bins"] if quote else []
        self.hud.chart.update()
        if st["bounds"]:
            parts.append("参考估值 " + " – ".join(map(price, st["bounds"])))
        if st["result"]:
            parts.append(
                "结算箱值 "
                + price(st["result"][0])
                + "   获拍者花费 "
                + price(st["result"][1])
            )
        parts.extend(c["文本"] for c in clues)
        if quote and quote["tail"]:
            for label, (lo, hi) in quote["tail"].items():
                parts.append(f"{label}情景 · {price(lo)} – {price(hi)}")
        for clue, candidates in st["rank_candidates"].items():
            if candidates:
                positions = "、".join(
                    f"第{y + 1}行第{x + 1}列" for y, x, _, _, _ in candidates
                )
                parts.append(f"{clue} · 盘面变化候选 {positions}")
        for area, v in st["size_evidence"].items():
            parts.append(
                f"{area} 格藏品至少 {v['至少有']} 件，已识别矩形 {v['识别到的矩形']} 个"
            )
        detail = "\n".join(parts)
        if self.details.toPlainText() != detail:
            self.details.setPlainText(detail)
        if event := msg.get("event"):
            self.hud.repaint()
            event["hud_update_ms"] = round(1000 * (time.time() - event["captured"]), 1)
            with (self.folder / "events.jsonl").open("a", encoding="utf8") as log:
                log.write(json.dumps(event, ensure_ascii=False) + "\n")
            self.write_page(detail)

    def closeEvent(self, event):
        self.timer.stop()
        W.QApplication.instance().removeNativeEventFilter(self.keys)
        for key in self.keys.ids:
            ctypes.windll.user32.UnregisterHotKey(None, key)
        self.thread.quit()
        self.thread.wait()
        self.hud.close()
        super().closeEvent(event)


def main():
    app = W.QApplication(sys.argv[:1])
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    lock = C.QLockFile(str(folder / "companion.lock"))
    if not lock.tryLock(0):
        return
    panel = Panel(folder)
    panel.show()
    app.exec()


if __name__ == "__main__":
    main()
