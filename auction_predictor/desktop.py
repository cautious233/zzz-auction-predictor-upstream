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

from .board_overlay import BoardOverlay, ExtentDisplay
from .cell_extent import cell_caption
from .const import SKILLS
from .controls import Hotkeys, bindings, role_set
from .opening_reveal import OpeningReveal, skill_words
from .match_preview import MatchPreview
from .clue_value import grade_context, colored, rating, COLORS, NAMES
from .matchmaking import MatchReader, MatchGate, decide, click_game, read_layout
from .preferences import open_preferences, VENUES
from .estimate import peak_band, venue_estimator
from .journal import RoundJournal
from .reader import Reader
from .session import Session
from .samples import GameSamples


def price(n):
    return f"{n / 10000:,.2f} 万"


def game_image(capper, marker=None):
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
            if marker and win32gui.IsWindowVisible(marker):
                mode=wintypes.DWORD()
                user32=ctypes.windll.user32
                if not user32.GetWindowDisplayAffinity(wintypes.HWND(marker),ctypes.byref(mode)) or mode.value!=0x11:
                    if not user32.SetWindowDisplayAffinity(wintypes.HWND(marker),0x11):
                        raise RuntimeError("桌面采样等待无遮挡盘面")
                    ctypes.windll.dwmapi.DwmFlush()
            rgb=np.asarray(ImageGrab.grab((x,y,x+rect.width,y+rect.height),all_screens=True))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return None


class Worker(C.QObject):
    done = C.Signal(object)

    def __init__(self, folder, marker=None):
        super().__init__()
        self.marker = marker
        self.folder = folder
        self.session = Session(venue_estimator(None))
        self.algorithm = None
        self.venue = None
        self.detected_venue = None
        self.detected_role = None
        self.in_lobby = False
        self.opening = OpeningReveal()
        self.match_reader = MatchReader(folder)
        self.lobby_role = None
        self.auction_until = 0
        self.history = GameSamples(folder / "场次样本.sqlite")
        self.reader = None
        self.capper = PrintWindowScreencapper(PcGameWindow(), 1920, 1080)
        self.signature = None

    def venue_model(self, venue):
        values = self.history.confirmed_values(venue) if venue and venue != "新贵场" else ()
        model = venue_estimator(venue, values)
        from .joint_inventory import profile_for
        profile = profile_for(venue, self.algorithm)
        if profile:model["inventory"]=profile
        return model

    @C.Slot(str, object, str, str)
    def scan(self, venue, match_config, selected_role, algorithm):
        try:
            observed = time.monotonic()
            pic = game_image(self.capper, self.marker)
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
                                           if skill == f.skill), self.detected_role if self.in_lobby else None)
                self.lobby_role = next((n for n,(skill,_) in SKILLS.items() if skill==f.skill),None)
                self.in_lobby = True
            elif f.scene in ("board", "drawer", "settlement"):
                self.in_lobby = False
            if venue == "自动识别场次":
                venue = self.detected_venue
            if algorithm != self.algorithm:
                self.algorithm = algorithm
                self.session.model = self.venue_model(venue)
                self.session.last_key = None
            if venue != self.venue:
                self.session = Session(self.venue_model(venue))
                self.venue = venue
                self.signature = None
            if f.round_no==1 and (self.session.round_no or 0)>1:
                self.opening.reset()
            role = selected_role or self.detected_role
            self.opening.observe(f,pic,role)
            self.session.ingest(f,skill_words(role,f.round_no or self.session.round_no,self.opening.evidence))
            state = self.session.snapshot()
            state["offers"] = f.offers
            state["cards"] = f.cards

            state["opening_skill_evidence"]=self.opening.evidence
            if f.scene=="lobby":
                self.auction_until=observed+120
            elif f.scene in ("board","drawer","settlement"):
                self.auction_until=0
            prompt=None
            estimated=time.perf_counter()
            if match_config is not None and observed<self.auction_until:
                prompt=self.match_reader.inspect(self.reader,pic,f.scene,match_config,self.lobby_role)
            preview=pic if prompt and prompt["kind"]=="confirm" else None
            if f.scene == "settlement":
                state["result_status"] = "读数已稳定" if self.history.stable else "待核对"
            signature = (f.scene, repr(f.raw), repr(state))
            event = None
            if signature != self.signature and f.scene in (
                "board",
                "drawer",
                "settlement",
                "bid_closed",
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
                    estimate_ms=round((estimated - parsed) * 1000, 1),
                    match_ms=round((time.perf_counter()-estimated)*1000,1) if match_config is not None else 0,
                    **state,
                )
            self.signature = signature
            status = {
                "board": "盘面",
                "drawer": "已有线索",
                "settlement": "结算",
                "bid_closed": "竞价结束 · 等待结算",
                "catalog": "图鉴 · 暂停估价",
                "detail": "正在核对藏品候选价格",
                "idle": "等待拍卖画面",
                "lobby": "选择场次",
                "unsupported_aspect": "当前仅支持 16:9 游戏窗口",
            }[f.scene]
            self.done.emit({"status": status, "scene":f.scene, "state": state, "event": event, "prompt":prompt, "match_wait":match_config is not None and observed<self.auction_until, "observed":observed, "target":self.capper.game_win.get_hwnd(), "preview":preview,
                            "board_visible": f.scene == "board" and bool(f.colors and state.get("cell_extent")),
                            "venue": venue, "role": self.detected_role})
        except Exception as err:  # noqa: BLE001 - every worker request must release the UI's busy flag
            self.done.emit({"status": "捕获失败 · " + str(err)})

    @C.Slot()
    def reset(self):
        self.opening.reset()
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
        self.clue_priority = W.QLabel()
        self.clue_priority.setWordWrap(True)
        self.clue_priority.hide()
        body.addWidget(self.clue_priority)
        self.match_label = W.QLabel()
        self.match_label.setWordWrap(True)
        self.match_label.hide()
        body.addWidget(self.match_label)
        self.effect = W.QLabel()
        self.effect.setObjectName("muted")
        self.effect.setWordWrap(True)
        body.addWidget(self.effect)
        self.caption = W.QLabel("最可能箱值")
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
        self.skill.setToolTip(entry[1] if entry else "")
        self.effect.hide()

    def set_quote(self, quote, count):
        self.bid.setVisible(bool(quote))
        self.caption.setVisible(bool(quote))
        self.chart.setVisible(bool(quote))
        self.chart.values = quote["bins"] if quote else []
        self.chart.edges = quote["bin_edges"] if quote else []
        self.chart.core = (quote["low"], quote["high"]) if quote else None
        self.chart.update()
        if quote:
            peak = peak_band(quote)[2]
            self.caption.setText("最可能箱值")
            self.bid.setToolTip(quote.get("basis") or "")
            self.bid.setText(price(peak))
            posterior=quote.get("posterior") or {}
            hidden=(f"<br>暗区有货 {posterior['hidden_probability']:.0%} · 暗区均值 {price(posterior['hidden_mean'])}" if "hidden_mean" in posterior else "")
            scenarios=posterior.get("scenarios",[])
            if scenarios:
                lead=scenarios[0]
                hidden=f"<br>{lead['label']} · 模型概率 {lead['probability']:.0%}"
            elif "effective_layouts" in posterior:
                hidden="<br>暗区局面样本不足"
            self.label.setText(
                f"建议 {price(quote['bid'])}　·　均值　<b style='font-size:20px'>{price(quote['mean'])}</b><br>"
                f"核心　<b style='font-size:18px'>{price(quote['low'])} – {price(quote['high'])}</b><br>"
                f"2% 上限　{price(quote['upper'])}　·　线索 {count} 条{hidden}"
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


class Panel(W.QWidget):
    scan = C.Signal(str, object, str, str)
    reset_session = C.Signal()

    def __init__(self, folder):
        super().__init__()
        self.folder = folder
        self.journal = RoundJournal(folder)
        self.busy = False
        self.discard_pending = False
        self.setWindowTitle("一条龙 · 拍卖估价")
        # The hidden HWND is used only for the plugin's start/stop protocol.
        self.setAttribute(C.Qt.WidgetAttribute.WA_DontShowOnScreen)
        self.winId()
        self.board_overlay = BoardOverlay()
        self.board_display = ExtentDisplay()
        self.board_visible = False
        self.hud = Hud()
        self.auto_role = None
        self.prefs = open_preferences(folder)
        self.venue = self.prefs.value("venue",VENUES[0],str)
        self.reset_request = self.prefs.value("reset_request","",str)
        self.thread = C.QThread(self)
        self.worker = Worker(folder, int(self.board_overlay.winId()))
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
        self.match_enabled = False
        self.match_gate = MatchGate()
        self.preview = MatchPreview(folder)
        self.rule_key = None
        self.match_note = ""
        self.load_preferences()
        self.write_page("等待拍卖画面")

    def match_config(self):
        if self.match_enabled and any(role_set(self.prefs,k) for k in ("reject","absent")):
            return read_layout(self.prefs)
        return None

    def handle_prompt(self,msg):
        if not self.match_enabled or not self.capture or W.QApplication.activeModalWidget():
            self.match_gate=MatchGate()
            return
        prompt=msg.get("prompt")
        reject=role_set(self.prefs,"reject")
        absent=role_set(self.prefs,"absent")
        queue=self.prefs.value("matching/queue",True,bool)
        action=decide(prompt,reject,absent or reject,queue)
        if prompt and prompt["kind"]=="confirm":
            names="、".join(n or "未识别" for n in prompt["roles"]) or "未识别"
            self.match_note="对手  "+names
        if self.match_gate.ready(prompt,action) and click_game(prompt[action],msg["observed"],msg["target"]):
            self.match_gate.fired=prompt["kind"]
            self.match_note={"accept":"已接受匹配","reject":"已拒绝匹配","queue":"已开始匹配"}[action]
        if msg.get("preview") is not None:
            self.preview.put(msg["preview"])
        self.hud.match_label.setText("自动匹配 · "+self.match_note.removeprefix("自动匹配已开启 · "))
        self.hud.match_label.setVisible(True)

    def save_pref(self, key, value):
        self.prefs.setValue(key, value)
        self.prefs.sync()

    def load_preferences(self):
        self.prefs.sync()
        editing=self.prefs.value("runtime/key_editor_until",0,int)>time.time()
        self.keys.update({} if editing else bindings(self.prefs))
        if self.prefs.value("runtime/hotkeys","",str)!=self.keys.warning:
            self.save_pref("runtime/hotkeys",self.keys.warning)
        enabled=self.prefs.value("matching/enabled",False,bool)
        if enabled != self.match_enabled:
            self.match_enabled=enabled
            self.match_gate=MatchGate()
            if enabled:
                self.save_pref("capture",True)
            self.match_feedback()
        elif enabled and not any(role_set(self.prefs,k) for k in ("reject","absent")):
            self.match_note="请选择对手角色 · 当前等待规则"

        rule_key=tuple(self.prefs.value("matching/"+key,"",str) for key in ("reject","absent","queue","layout"))
        if self.rule_key!=rule_key:
            self.match_gate=MatchGate()
            self.rule_key=rule_key
        self.capture=self.prefs.value("capture",True,bool)
        self.show_extent=self.prefs.value("extent",True,bool)
        self.role=self.prefs.value("role","",str)
        passthrough=self.prefs.value("passthrough",True,bool)
        if passthrough!=self.hud.passthrough:
            self.hud.passthrough=passthrough
            self.hud.setWindowFlag(C.Qt.WindowType.WindowTransparentForInput,passthrough)
        self.hud.setVisible(self.prefs.value("hud",True,bool))
        opacity=min(100,max(22,self.prefs.value("opacity",95,int)))/100
        self.hud.setWindowOpacity(opacity)
        self.board_overlay.setWindowOpacity(opacity)
        self.hud.set_role(self.role or self.auto_role)
        venue=self.prefs.value("venue",VENUES[0],str)
        request=self.prefs.value("reset_request","",str)
        if self.venue!=venue or self.reset_request!=request:
            self.venue,self.reset_request=venue,request
            self.new_game()

    def new_game(self):
        self.journal.append({"scene": "reset", "captured": time.time()})
        self.board_visible = False
        self.board_overlay.estimate = None
        self.board_overlay.cards=()
        self.board_display.clear()
        self.sync_overlay()
        self.discard_pending = self.busy
        self.reset_session.emit()
        self.hud.venue.setText(self.venue)
        self.hud.phase.setText("等待新盘面")
        self.hud.set_quote(None, 0)
        self.hud.cell_label.clear()
        self.hud.clue_priority.hide()
        self.write_page("等待新盘面")

    def sync_overlay(self):
        self.board_overlay.draw_board=self.board_visible and self.show_extent
        self.board_overlay.sync(self.capture and self.hud.isVisible())

    def tick(self):
        self.load_preferences()
        self.sync_overlay()
        self.hud.anchor()
        if self.capture and not self.busy:
            self.busy = True
            self.scan.emit(self.venue, self.match_config(), self.role or "", self.prefs.value("algorithm","按场次推荐",str))

    def hotkey(self, key):
        if key == 101:
            self.save_pref("passthrough",not self.hud.passthrough)
            self.load_preferences()
        elif key == 102:
            self.hud.setVisible(not self.hud.isVisible())
            self.save_pref("hud", self.hud.isVisible())
            self.sync_overlay()
        elif key==105:
            if isinstance(W.QApplication.focusWidget(),W.QKeySequenceEdit):return
            self.prefs.sync()
            self.save_pref("matching/enabled",not self.prefs.value("matching/enabled",False,bool))
            self.load_preferences()
        else:
            alpha = self.hud.windowOpacity() + (0.08 if key == 103 else -0.08)
            self.hud.setWindowOpacity(min(1, max(0.22, alpha)))
            self.board_overlay.setWindowOpacity(self.hud.windowOpacity())
            self.save_pref("opacity", round(self.hud.windowOpacity()*100))

    def match_feedback(self):
        enabled=self.match_enabled
        configured=any(role_set(self.prefs,k) for k in ("reject","absent"))
        note=("已开启 · 等待拍卖大厅" if configured else "已开启 · 请在估价设置选择角色") if enabled else "已关闭"
        self.match_note=note
        self.hud.match_label.setText("自动匹配 · "+note)
        self.hud.match_label.setVisible(True)
        if not enabled:
            C.QTimer.singleShot(2400,lambda:self.hud.match_label.setVisible(self.match_enabled))
        if not self.hud.isVisible():
            W.QToolTip.showText(G.QCursor.pos(),"自动匹配 · "+note,self,C.QRect(),2400)
        print("自动匹配",note,flush=True)

    def write_page(self, detail, rich=None):
        path = self.folder / "本局.html"
        temp = path.with_suffix(".tmp")
        temp.write_text(
            '<!doctype html><html lang="zh"><meta charset="utf-8"><meta http-equiv="refresh" content="3">'
            "<title>本局估价和线索</title><style>body{font:18px/1.7 system-ui;max-width:56em;margin:3em auto}"
            "pre{white-space:pre-wrap;font:inherit}</style><h1>本局估价和线索</h1><pre>"
            + (html.escape(detail) if rich is None else rich)
            + "</pre></html>",
            encoding="utf8",
        )
        os.replace(temp,path)
        self.last_detail=(detail,rich)

    def update_view(self, msg):
        self.busy = False
        if self.discard_pending:
            self.discard_pending = False
            return
        interval=150 if msg.get("match_wait") and self.match_enabled else 500
        if self.timer.interval()!=interval:self.timer.setInterval(interval)
        self.handle_prompt(msg)
        venue = msg.get("venue")
        if "venue" in msg:
            self.hud.venue.setText(venue or "场次待识别")
            self.auto_role = msg.get("role")
            self.hud.set_role(self.role or self.auto_role)
        status=self.hud.venue.text()+" · "+msg["status"]
        if self.prefs.value("runtime/status","",str)!=status:self.save_pref("runtime/status",status)
        st = msg.get("state")
        scene=msg.get("scene","board" if msg.get("board_visible") else "off")
        seen=st.get("clues",[]) if st else []
        derived=skill_words(self.role or self.auto_role,(st or {}).get("round"),(st or {}).get("opening_skill_evidence"))
        context_clues=seen+[{"文本":word} for word in derived if word not in {c["文本"] for c in seen}]
        value_context=grade_context(venue,st,context_clues) if st and (st.get("offers") or st.get("cards")) else None
        cards=[]
        if scene=="board" and st:
            for slot,text,owned in st.get("cards",[]):
                level,_,reason=rating(text,context_clues,not owned,value_context)
                cards.append((slot,level,reason,owned))
        self.board_overlay.cards=tuple(cards)
        extent=st.get("cell_extent") if st and msg.get("board_visible") else None
        context=((st or {}).get("round"),tuple(c["文本"] for c in seen))
        self.board_overlay.estimate=self.board_display.observe(scene,extent,context,time.monotonic())
        self.board_visible=self.board_overlay.estimate is not None
        self.sync_overlay()
        extent = self.board_overlay.estimate
        self.hud.cell_label.setText(cell_caption(extent) if extent and self.board_visible else "")
        self.hud.cell_label.setVisible(bool(extent and self.board_visible))
        phase = msg["status"]
        if st and st.get("round") and phase in ("盘面", "已有线索"):
            phase = "最终拍卖 · 终盘估价" if st["round"] == 5 else f"第 {st['round']} 回合 · {phase}"
        self.hud.phase.setText(phase)
        if not st:
            self.hud.clue_priority.hide()
            return
        quote = st["quote"]
        clues = st["clues"]
        offers = st.get("offers", [])
        highlights = {}
        for slot,text in offers:
            label = f"待购 {slot} · {text}"
            highlights[label] = f'待购 {slot} · '+colored(text,context_clues,True,value_context)

        for c in clues:
            highlights[c["文本"]] = colored(c["文本"],context_clues)
        self.hud.clue_priority.hide()
        parts = []
        if quote:
            parts.extend(
                [
                    "最可能箱值 " + price(peak_band(quote)[2]) + f"（最高柱 {peak_band(quote)[3]:.1%}）",
                    "建议 " + price(quote["bid"]) + "   均值 " + price(quote["mean"]),
                    "核心 " + price(quote["low"]) + " – " + price(quote["high"]),
                    (quote.get("basis") or "模型") + " · 2% 上限 " + price(quote["upper"]),
                ]
            )
        else:
            parts.append(
                "等待可信参考估值"
                if venue in ("新贵场", "富豪场")
                else ("等待可信参考估值" if venue else "等待识别场次，可在一条龙插件设置选择")
            )
        if quote:
            posterior=quote.get("posterior") or {}
            for case in posterior.get("scenarios",[])[:3]:
                parts.append(f"{case['label']} {case['probability']:.1%} · 箱值中位 {price(case['box_median'])}"
                             f" · 核心 {price(case['core'][0])} – {price(case['core'][1])}")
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
        parts.extend(f"待购 {slot} · {text}" for slot,text in offers)
        parts.extend(c["文本"] for c in clues)
        parts.extend("技能依据 · "+c["文本"] for c in context_clues[len(clues):])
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
        if st.get("average_status"):parts.append(st["average_status"])
        deductions=st.get("average_deductions",(quote or {}).get("deductions")) or []
        for d in deductions:
            fields=[str(d["items"])+" 件"] if "items" in d else []
            if "cells" in d:fields.append(str(d["cells"])+" 格")
            if "total" in d:fields.append(f"金额 {d['total']:,}")
            if "remaining_price" in d:fields.append(f"余下 1 件价值 {d['remaining_price']:,}")
            if d["candidates"]>1:fields.append(f"还有 {d['candidates']} 种数量与金额组合")
            if not d["candidates"]:fields.append("没有相容的组合")
            parts.append("均价反推 · "+d["scope"]+" · "+"，".join(fields))
        for area, v in st["size_evidence"].items():
            if any(d["scope"]==f"{area}格藏品" and "items" in d for d in deductions):continue
            parts.append(
                f"{area} 格藏品至少 {v['至少有']} 件，已识别矩形 {v['识别到的矩形']} 个，暗区至少另有 {v['暗区至少另有']} 件"
            )
        detail = "\n".join(parts)
        rich = "\n".join(highlights.get(line,html.escape(line)) for line in parts)
        if event := msg.get("event"):
            event["board_overlay"] = self.board_overlay.status()
            event["card_marks"] = cards
            event["skill_recommendation_evidence"]=derived
            self.hud.repaint()
            event["hud_update_ms"] = round(1000 * (time.time() - event["captured"]), 1)
            self.journal.append(event)
        if (detail,rich)!=self.last_detail:
            self.write_page(detail,rich)

    def closeEvent(self, event):
        self.timer.stop()
        self.save_pref("matching/enabled",False)
        W.QApplication.instance().removeNativeEventFilter(self.keys)
        self.keys.close()
        self.thread.quit()
        self.thread.wait()
        self.worker.history.finish()
        self.worker.capper.cleanup()
        self.board_overlay.close()
        self.hud.close()
        super().closeEvent(event)
        W.QApplication.instance().quit()


def main():
    app = W.QApplication(sys.argv[:1])
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    lock = C.QLockFile(str(folder / "companion.lock"))
    if not lock.tryLock(0):
        return
    panel = Panel(folder)
    app.setQuitOnLastWindowClosed(False)
    app.exec()


if __name__ == "__main__":
    main()
