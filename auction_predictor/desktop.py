import ctypes
import html
import os
import sys
import time
from ctypes import wintypes
from pathlib import Path

import cv2
import numpy as np
import win32gui
from one_dragon.base.controller.pc_game_window import PcGameWindow
from one_dragon.base.controller.pc_screenshot.print_window_screencapper import PrintWindowScreencapper
from one_dragon.base.geometry.rectangle import Rect
from PySide6 import QtCore as C
from PySide6 import QtGui as G
from PySide6 import QtWidgets as W

from .board_overlay import BoardOverlay
from .cell_extent import cell_caption
from .const import SKILLS
from .preferences import open_preferences, VENUES
from .estimate import venue_estimator
from .journal import RoundJournal
from .reader import Reader
from .session import Session
from .samples import GameSamples


def price(n):
    return f"{n / 10000:,.2f} 万"


def game_image(capper):
    for title in ("绝区零", "絕區零", "Zenless Zone Zero"):
        hwnd = win32gui.FindWindow(None, title)
        if not hwnd or not win32gui.IsWindowVisible(hwnd) or win32gui.IsIconic(hwnd):
            continue
        rect = Rect(*win32gui.GetClientRect(hwnd))
        if rect.width < 100 or rect.height < 100:
            continue
        capper.game_win.update_win_title(title)
        if capper.game_win.get_hwnd() != hwnd:
            capper.game_win.refresh_win()
        rgb = capper.capture(rect)
        if rgb is None or rgb[::16, ::16].max() == 0:
            if win32gui.GetForegroundWindow() != hwnd:
                raise RuntimeError("游戏窗口未返回画面，请切回游戏")
            from PIL import ImageGrab

            x, y = win32gui.ClientToScreen(hwnd, (0, 0))
            rgb = np.asarray(ImageGrab.grab((x, y, x + rect.width, y + rect.height), all_screens=True))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return None


class Worker(C.QObject):
    done = C.Signal(object)

    def __init__(self, folder):
        super().__init__()
        self.folder = folder
        self.session = Session(venue_estimator(None))
        self.venue = None
        self.detected_venue = None
        self.detected_role = None
        self.in_lobby = False
        self.history = GameSamples(folder / "场次样本.sqlite")
        self.reader = None
        self.capper = PrintWindowScreencapper(PcGameWindow(), 1920, 1080)
        self.signature = None

    def venue_model(self, venue):
        values = self.history.confirmed_values(venue) if venue and venue != "新贵场" else ()
        return venue_estimator(venue, values)

    @C.Slot(str)
    def scan(self, venue):
        try:
            pic = game_image(self.capper)
            if pic is None:
                self.done.emit({"status": "等待绝区零游戏窗口"})
                return
            if self.reader is None:
                self.reader = Reader()
            capture = time.time()
            start = time.perf_counter()
            f = self.reader.read(pic)
            parsed = time.perf_counter()
            history_venue = self.detected_venue if venue == "自动识别场次" else venue
            self.history.observe(f, history_venue, self.session.bounds, time.monotonic())
            if f.scene == "lobby":
                if not self.in_lobby:
                    self.session.clear()
                    self.session.model = self.venue_model(self.venue)
                self.detected_venue = f.venue or self.detected_venue
                self.detected_role = next((role for role, (skill, _) in SKILLS.items()
                                           if skill == f.skill), None)
                self.in_lobby = True
            elif f.scene in ("board", "drawer", "settlement"):
                self.in_lobby = False
            if venue == "自动识别场次":
                venue = self.detected_venue
            if venue != self.venue:
                self.session = Session(self.venue_model(venue))
                self.venue = venue
                self.signature = None
            self.session.ingest(f)
            state = self.session.snapshot()
            if f.scene == "settlement":
                state["result_status"] = "读数已稳定" if self.history.stable else "待核对"
            signature = (f.scene, repr(f.raw), repr(state))
            event = None
            if signature != self.signature and f.scene in (
                "board",
                "drawer",
                "settlement",
                "catalog",
                "detail",
                "lobby",
            ):
                event = dict(
                    captured=capture,
                    sample_id=self.history.game,
                    venue=venue,
                    detected_role=self.detected_role,
                    scene=f.scene,
                    ocr=f.raw,
                    read_ms=round((parsed - start) * 1000, 1),
                    estimate_ms=round((time.perf_counter() - parsed) * 1000, 1),
                    **state,
                )
            self.signature = signature
            status = {
                "board": "盘面",
                "drawer": "已有线索",
                "settlement": "结算",
                "catalog": "图鉴 · 暂停估价",
                "detail": "正在核对藏品候选价格",
                "idle": "等待拍卖画面",
                "lobby": "选择场次",
                "unsupported_aspect": "当前仅支持 16:9 游戏窗口",
            }[f.scene]
            self.done.emit({"status": status, "state": state, "event": event,
                            "board_visible": f.scene == "board" and bool(f.colors and state.get("cell_extent")),
                            "venue": venue, "role": self.detected_role})
        except Exception as err:  # noqa: BLE001 - every worker request must release the UI's busy flag
            self.done.emit({"status": "捕获失败 · " + str(err)})

    @C.Slot()
    def reset(self):
        self.history.finish()
        self.session.clear()
        self.signature = None
        if self.reader:
            self.reader.cache.clear()


class Bars(W.QWidget):
    def __init__(self):
        super().__init__()
        self.values = []
        self.edges = []
        self.core = None
        self.setFixedHeight(94)

    def paintEvent(self, _):
        if not self.values or not self.edges or not sum(self.values):
            return
        p = G.QPainter(self)
        font = self.font()
        font.setPixelSize(11)
        p.setFont(font)
        p.setPen(G.QColor("#cad4dc"))
        p.drawText(0, 12, "箱值分布（万）")
        p.fillRect(90, 3, 9, 9, G.QColor("#648ba7"))
        p.drawText(103, 12, "核心 50%")
        left, top, bottom = 34, 24, 58
        width = self.width() - left - 2
        step = width / len(self.values)
        peak = max(1, max(self.values))
        peak_index = self.values.index(peak)
        low, high = self.edges[0], self.edges[-1]
        boundaries = []
        if self.core and high > low:
            boundaries = [left + width * max(0, min(1, (v - low) / (high - low))) for v in self.core]
            p.fillRect(C.QRectF(boundaries[0], top, boundaries[1] - boundaries[0], bottom - top),
                       G.QColor("#364d60"))
        p.drawText(0, top + 5, f"{100 * peak / sum(self.values):.1f}%")
        p.drawText(0, bottom, "0%")
        p.setPen(G.QColor("#49515f"))
        for y in (top, bottom):
            p.drawLine(left, y, left + width, y)
        for i, n in enumerate(self.values):
            h = (bottom - top) * n / peak
            p.fillRect(
                C.QRectF(left + i * step, bottom - h, max(1, step - 2), h),
                G.QColor("#ffcd69" if i == peak_index else "#73caad"),
            )
        p.setPen(G.QPen(G.QColor("#9ec7e4"), 1, C.Qt.PenStyle.DashLine))
        for x in boundaries:
            p.drawLine(C.QPointF(x, top), C.QPointF(x, bottom))
        p.setPen(G.QColor("#cad4dc"))
        for value, fraction in ((low, 0), ((low + high) / 2, .5), (high, 1)):
            label = f"{value / 10000:.1f}"
            length = p.fontMetrics().horizontalAdvance(label)
            x = left + fraction * (width - length)
            p.drawText(round(x), 74, label)
        lo, hi = (v / 10000 for v in self.edges[peak_index:peak_index + 2])
        p.setPen(G.QColor("#ffcd69"))
        p.drawText(0, 91, f"最高柱  {lo:.1f}–{hi:.1f} 万   ·   {100 * peak / sum(self.values):.1f}%")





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
        self.setWindowTitle("拍卖估价 · 悬浮窗")
        self.setWindowFlag(C.Qt.WindowType.WindowTransparentForInput, True)
        self.setAttribute(C.Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setStyleSheet("""
            QFrame#card {background: #171b23; border: 1px solid #665434; border-radius: 9px;}
            QLabel {background: transparent; color: #d6dce5; font: 12px 'Microsoft YaHei UI';}
            QLabel#venue {background: #393123; color: #ffcf72; font-weight: bold; padding: 2px 6px; border-radius: 4px;}
            QLabel#bid {color: #ffcd69; font: bold 22px 'Microsoft YaHei UI';}
            QLabel#muted {color: #b0bac9; font-size: 11px;}
            QLabel#skill {color: #a8d5d0;}
        """)
        self.setWindowOpacity(0.95)
        box = W.QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSizeConstraint(W.QLayout.SizeConstraint.SetFixedSize)
        card = W.QFrame()
        card.setObjectName("card")
        card.setFixedWidth(286)
        box.addWidget(card)
        body = W.QVBoxLayout(card)
        body.setContentsMargins(12, 8, 12, 9)
        body.setSpacing(3)
        head = W.QHBoxLayout()
        self.venue = W.QLabel("场次待识别")
        self.venue.setObjectName("venue")
        self.phase = W.QLabel("等待拍卖画面")
        self.phase.setObjectName("muted")
        head.addWidget(self.venue)
        head.addStretch()
        head.addWidget(self.phase)
        body.addLayout(head)
        self.skill = W.QLabel()
        self.skill.setObjectName("skill")
        self.skill.setWordWrap(True)
        body.addWidget(self.skill)
        self.effect = W.QLabel()
        self.effect.setObjectName("muted")
        self.effect.setWordWrap(True)
        body.addWidget(self.effect)
        self.caption = W.QLabel("建议报价")
        self.caption.setObjectName("muted")
        body.addWidget(self.caption)
        self.bid = W.QLabel()
        self.bid.setObjectName("bid")
        body.addWidget(self.bid)
        self.label = W.QLabel()
        self.label.setWordWrap(True)
        body.addWidget(self.label)
        self.cell_label = W.QLabel()
        self.cell_label.setObjectName("skill")
        self.cell_label.setWordWrap(True)
        body.addWidget(self.cell_label)
        self.chart = Bars()
        body.addWidget(self.chart)
        self.manual_position = False
        self.set_role("")
        self.set_quote(None, 0)

    def set_role(self, role):
        entry = SKILLS.get(role)
        self.skill.setText(f"{role}  ·  {entry[0]}" if entry else "角色技能  ·  待识别")
        self.effect.setText(entry[1] if entry else "")
        self.effect.setVisible(bool(entry))

    def set_quote(self, quote, count):
        self.bid.setVisible(bool(quote))
        self.caption.setVisible(bool(quote))
        self.chart.setVisible(bool(quote))
        self.chart.values = quote["bins"] if quote else []
        self.chart.edges = quote["bin_edges"] if quote else []
        self.chart.core = (quote["low"], quote["high"]) if quote else None
        self.chart.update()
        if quote:
            self.bid.setText(price(quote["bid"]))
            self.label.setText(
                f"期望　<b style='font-size:20px'>{price(quote['mean'])}</b><br>"
                f"核心　<b style='font-size:18px'>{price(quote['low'])} – {price(quote['high'])}</b><br>"
                f"{quote.get('basis') or '模型'} · 2% 上限　{price(quote['upper'])}　 ·　已读 {count} 条"
            )
        else:
            self.label.setText(f"等待估价   ·   已读 {count} 条线索")

    def anchor(self):
        if self.manual_position:
            return
        for title in ("绝区零", "絕區零", "Zenless Zone Zero"):
            hwnd = win32gui.FindWindow(None, title)
            if hwnd and not win32gui.IsIconic(hwnd):
                _, _, w, _ = win32gui.GetClientRect(hwnd)
                right, top = win32gui.ClientToScreen(hwnd, (w, 0))
                hud = int(self.winId())
                left, y, end, _ = win32gui.GetWindowRect(hud)
                x = right - (end - left) - 16
                if (x, top + 16) != (left, y):
                    win32gui.SetWindowPos(hud, 0, x, top + 16, 0, 0, 0x15)
                return
        rect = self.screen().availableGeometry()
        self.move(rect.right() - self.width() - 15, rect.top() + 16)

    def showEvent(self, event):
        super().showEvent(event)
        self.raise_()

    def mousePressEvent(self, event):
        if event.button() == C.Qt.MouseButton.LeftButton and self.windowHandle():
            self.manual_position = self.windowHandle().startSystemMove()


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
    scan = C.Signal(str)
    reset_session = C.Signal()

    def __init__(self, folder):
        super().__init__()
        self.folder = folder
        self.journal = RoundJournal(folder)
        self.busy = False
        self.discard_pending = False
        self.setWindowTitle("一条龙 · 拍卖估价")
        self.resize(530, 380)
        self.board_overlay = BoardOverlay()
        self.board_visible = False
        self.hud = Hud()
        self.hud.show()
        layout = W.QVBoxLayout(self)
        self.status = W.QLabel("正在启动")
        self.venue = W.QComboBox()
        self.venue.addItems(VENUES)
        self.venue.currentTextChanged.connect(self.new_game)
        layout.addWidget(self.venue)
        self.role = W.QComboBox()
        self.auto_role = None
        self.role.addItem("自动识别角色技能")
        for name, (skill, _) in SKILLS.items():
            self.role.addItem(f"{name} · {skill}", name)
        self.role.currentIndexChanged.connect(lambda _: self.hud.set_role(self.role.currentData() or self.auto_role))
        layout.addWidget(self.role)
        self.details = W.QPlainTextEdit(readOnly=True)
        layout.addWidget(self.status)
        layout.addWidget(self.details)
        self.show_extent = W.QCheckBox("在游戏棋盘上显示推算占格")
        self.show_extent.setChecked(True)
        self.show_extent.toggled.connect(self.sync_overlay)
        layout.addWidget(self.show_extent)
        buttons = W.QHBoxLayout()
        layout.addLayout(buttons)
        self.capture = W.QCheckBox("捕获")
        self.capture.setChecked(True)
        buttons.addWidget(self.capture)
        self.capture.toggled.connect(self.sync_overlay)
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
        self.prefs = open_preferences(folder)
        self.load_preferences()
        self.capture.toggled.connect(lambda value: self.save_pref("capture", value))
        self.show_extent.toggled.connect(lambda value: self.save_pref("extent", value))
        self.venue.currentTextChanged.connect(lambda value: self.save_pref("venue", value))
        self.role.currentIndexChanged.connect(lambda _: self.save_pref("role", self.role.currentData() or ""))
        self.write_page("等待拍卖画面")

    def save_pref(self, key, value):
        self.prefs.setValue(key, value)
        self.prefs.sync()

    def load_preferences(self):
        self.prefs.sync()
        self.capture.setChecked(self.prefs.value("capture", True, bool))
        self.show_extent.setChecked(self.prefs.value("extent", True, bool))
        self.hud.setVisible(self.prefs.value("hud", True, bool))
        opacity = min(100, max(22, self.prefs.value("opacity", 95, int))) / 100
        self.hud.setWindowOpacity(opacity)
        self.board_overlay.setWindowOpacity(opacity)
        self.venue.setCurrentText(self.prefs.value("venue", VENUES[0], str))
        self.role.setCurrentIndex(max(0, self.role.findData(self.prefs.value("role", "", str))))

    def new_game(self):
        self.journal.append({"scene": "reset", "captured": time.time()})
        self.board_visible = False
        self.board_overlay.estimate = None
        self.sync_overlay()
        self.discard_pending = self.busy
        self.reset_session.emit()
        self.hud.venue.setText(self.venue.currentText())
        self.hud.phase.setText("等待新盘面")
        self.hud.set_quote(None, 0)
        self.hud.cell_label.clear()
        self.details.clear()
        self.write_page("等待新盘面")

    def sync_overlay(self):
        self.board_overlay.sync(self.board_visible and self.show_extent.isChecked()
                                and self.capture.isChecked() and self.hud.isVisible())

    def tick(self):
        self.load_preferences()
        self.sync_overlay()
        self.hud.anchor()
        if self.capture.isChecked() and not self.busy:
            self.busy = True
            self.scan.emit(self.venue.currentText())

    def hotkey(self, key):
        if key == 101:
            self.hud.passthrough = not self.hud.passthrough
            self.hud.setWindowFlag(
                C.Qt.WindowType.WindowTransparentForInput, self.hud.passthrough
            )
            self.hud.show()
        elif key == 102:
            self.hud.setVisible(not self.hud.isVisible())
            self.save_pref("hud", self.hud.isVisible())
            self.sync_overlay()
        else:
            alpha = self.hud.windowOpacity() + (0.08 if key == 103 else -0.08)
            self.hud.setWindowOpacity(min(1, max(0.22, alpha)))
            self.board_overlay.setWindowOpacity(self.hud.windowOpacity())
            self.save_pref("opacity", round(self.hud.windowOpacity()*100))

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
        venue = msg.get("venue")
        if "venue" in msg:
            self.hud.venue.setText(venue or "场次待识别")
            self.auto_role = msg.get("role")
            self.hud.set_role(self.role.currentData() or self.auto_role)
        self.status.setText(self.hud.venue.text() + "  ·  " + msg["status"])
        st = msg.get("state")
        self.board_visible = msg.get("board_visible", False)
        self.board_overlay.estimate = st.get("cell_extent") if st else None
        self.sync_overlay()
        extent = self.board_overlay.estimate
        self.hud.cell_label.setText(cell_caption(extent) if extent and self.board_visible else "")
        self.hud.cell_label.setVisible(bool(extent and self.board_visible))
        phase = msg["status"]
        if st and st.get("round") and phase in ("盘面", "已有线索"):
            phase = "最终拍卖 · 终盘估价" if st["round"] == 5 else f"第 {st['round']} 回合 · {phase}"
        self.hud.phase.setText(phase)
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
                    (quote.get("basis") or "模型") + " · 2% 上限 " + price(quote["upper"]),
                ]
            )
        else:
            parts.append(
                "等待可信参考估值"
                if venue in ("新贵场", "富豪场")
                else ("等待可信参考估值" if venue else "等待识别场次，可在控制台手动选择")
            )
        if st.get("cell_extent"):
            parts.append(cell_caption(st["cell_extent"]))
        parts.append(f"已读 {len(clues)} 条线索")
        self.hud.set_quote(quote, len(clues))
        if st["bounds"]:
            parts.append("参考估值 " + " – ".join(map(price, st["bounds"])))
        if st["result"]:
            parts.append(
                "结算箱值" + (f"（{st['result_status']}）" if st.get("result_status") else "") + " "
                + price(st["result"][0])
                + "   获拍者花费 "
                + price(st["result"][1])
            )
        parts.extend(c["文本"] for c in clues)
        for item in st.get("item_price_candidates", []):
            y, x = item["box"][:2]
            amounts = "、".join(price(v) for v in item["prices"])
            parts.append(f"第 {y+1} 行第 {x+1} 列 · 候选价格 {amounts}")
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
                f"{area} 格藏品至少 {v['至少有']} 件，已识别矩形 {v['识别到的矩形']} 个，暗区至少另有 {v['暗区至少另有']} 件"
            )
        detail = "\n".join(parts)
        if self.details.toPlainText() != detail:
            self.details.setPlainText(detail)
        if event := msg.get("event"):
            event["board_overlay"] = self.board_overlay.status()
            self.hud.repaint()
            event["hud_update_ms"] = round(1000 * (time.time() - event["captured"]), 1)
            self.journal.append(event)
            self.write_page(detail)

    def closeEvent(self, event):
        self.timer.stop()
        W.QApplication.instance().removeNativeEventFilter(self.keys)
        for key in self.keys.ids:
            ctypes.windll.user32.UnregisterHotKey(None, key)
        self.thread.quit()
        self.thread.wait()
        self.worker.history.finish()
        self.worker.capper.cleanup()
        self.board_overlay.close()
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
