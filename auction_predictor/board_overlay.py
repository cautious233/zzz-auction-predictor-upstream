import ctypes
from ctypes import wintypes

import win32gui
from PySide6 import QtCore as C, QtGui as G, QtWidgets as W

from .cell_extent import ROWS, COLS, cell_caption
from .reader import BOARD_RECT


def draw_extent(p, board, estimate):
    left, top, w, h = board.getRect()
    scale = w / 812
    p.save()
    p.setRenderHint(G.QPainter.RenderHint.Antialiasing)
    font = G.QFont("Microsoft YaHei UI")
    font.setPixelSize(max(10, round(16*scale)))
    font.setBold(True)
    p.setFont(font)
    caption = cell_caption(estimate)
    if estimate["total"] is not None:
        caption += "  |  虚线为推测边界"
    label = C.QRectF(left, 0, min(w, p.fontMetrics().horizontalAdvance(caption) + 20*scale), top-2*scale)
    p.setPen(C.Qt.PenStyle.NoPen)
    p.setBrush(G.QColor(18, 26, 35, 235))
    p.drawRoundedRect(label, 4*scale, 4*scale)
    p.setPen(G.QColor("#b2f5ef"))
    p.drawText(label, C.Qt.AlignmentFlag.AlignCenter, caption)
    if estimate["total"] is not None:
        footprint = set(estimate["footprint"])
        path = G.QPainterPath()
        dx, dy = w / COLS, h / ROWS
        for i in footprint:
            r,c = divmod(i, COLS)
            x, y = left+c*dx, top+r*dy
            for exposed, x1,y1,x2,y2 in (
                (r == 0 or i-COLS not in footprint, x,y,x+dx,y),
                (c == 0 or i-1 not in footprint, x,y,x,y+dy),
                (r == ROWS-1 or i+COLS not in footprint, x,y+dy,x+dx,y+dy),
                (c == COLS-1 or i+1 not in footprint, x+dx,y,x+dx,y+dy),
            ):
                if exposed:
                    path.moveTo(x1,y1)
                    path.lineTo(x2,y2)
        p.setBrush(C.Qt.BrushStyle.NoBrush)
        p.setPen(G.QPen(G.QColor(12,30,35,210), max(2, 4*scale)))
        p.drawPath(path)
        p.setPen(G.QPen(G.QColor("#75eee0"), max(2.0,3.5*scale), C.Qt.PenStyle.DashLine))
        p.drawPath(path)
    p.restore()


class BoardOverlay(W.QWidget):
    def __init__(self):
        flags = C.Qt.WindowType
        super().__init__(None, flags.Tool | flags.FramelessWindowHint
                         | flags.WindowTransparentForInput | flags.WindowDoesNotAcceptFocus)
        self.setWindowTitle("拍卖估价 · 占格边界")
        self.setAttribute(C.Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(C.Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.estimate = None
        ctypes.windll.user32.SetWindowDisplayAffinity(wintypes.HWND(int(self.winId())), 0x11)

    def sync(self, enabled):
        if not enabled or not self.estimate:
            self.hide()
            return
        game = next((h for title in ("绝区零", "絕區零", "Zenless Zone Zero")
                     if (h := win32gui.FindWindow(None, title)) and win32gui.IsWindowVisible(h)
                     and not win32gui.IsIconic(h)), None)
        if not game:
            self.hide()
            return
        _, _, w, h = win32gui.GetClientRect(game)
        if not h or abs(w/h-16/9) > .05:
            self.hide()
            return
        x, y = win32gui.ClientToScreen(game, (0, 0))
        l,t,r,b = BOARD_RECT
        bounds = (x+round(l*w)-2, y+round((t-32/1080)*h)-2, x+round(r*w)+2, y+round(b*h)+2)
        hwnd = int(self.winId())
        if win32gui.GetWindow(hwnd, 4) != game:  # GW_OWNER
            win32gui.SetWindowLong(hwnd, -8, game)  # GWLP_HWNDPARENT on a top-level popup
        showing = not self.isVisible()
        if showing:
            self.show()
        foreground = win32gui.GetForegroundWindow()
        in_game = foreground == game or (foreground and win32gui.GetAncestor(foreground, 3) == game)
        topmost = bool(win32gui.GetWindowLong(hwnd, -20) & 8)
        if showing or bounds != win32gui.GetWindowRect(hwnd) or topmost != bool(in_game):
            x1,y1,x2,y2 = bounds
            win32gui.SetWindowPos(hwnd, -1 if in_game else -2, x1,y1,x2-x1,y2-y1, 0x10)
            if not in_game and foreground and foreground != hwnd and not win32gui.IsIconic(foreground):
                # Keep the overlay with the background game when another app has focus.
                win32gui.SetWindowPos(hwnd, foreground, 0,0,0,0, 0x13)
        self.update()

    def status(self):
        hwnd = int(self.winId())
        return {"visible": bool(win32gui.IsWindowVisible(hwnd)), "rect": win32gui.GetWindowRect(hwnd)}

    def paintEvent(self, _):
        if self.estimate:
            p = G.QPainter(self)
            margin = 2 / self.devicePixelRatioF()
            h = self.height()-2*margin
            title = h*32/(677+32)
            draw_extent(p, C.QRectF(margin, margin+title, self.width()-2*margin, h-title), self.estimate)
            p.end()
