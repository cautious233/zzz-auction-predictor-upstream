import win32gui
from PySide6 import QtCore as C, QtGui as G, QtWidgets as W

from .clue_value import COLORS, NAMES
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
    hatched = set(estimate.get("projected", ())) | set(estimate.get("row_implied", ()))
    if hatched:
        caption += f"  |  青色斜纹：推算占格 {len(hatched)} 格"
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
        p.setPen(C.Qt.PenStyle.NoPen)
        for i in hatched:
            r, c = divmod(i, COLS)
            tile = C.QRectF(left+c*dx+1, top+r*dy+1, dx-2, dy-2)
            p.fillRect(tile, G.QColor(23, 201, 188, 43))
            p.fillRect(tile, G.QBrush(G.QColor(68, 225, 210, 83), C.Qt.BrushStyle.BDiagPattern))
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


def draw_cards(p, width, height, cards):
    scale=height/1080
    font=G.QFont("Microsoft YaHei UI")
    font.setBold(True)
    font.setPixelSize(max(9,round(19*scale)))
    p.save()
    p.setFont(font)
    p.setRenderHint(G.QPainter.RenderHint.Antialiasing)
    for slot,level,reason,owned in cards:
        top=(.218+(slot-1)*.202)*height
        box=C.QRectF(.599*width,top,.343*width,.193*height)
        color=G.QColor(COLORS[level])
        p.setBrush(C.Qt.BrushStyle.NoBrush)
        p.setPen(G.QPen(color,max(1.8,3*scale)))
        p.drawRoundedRect(box,5*scale,5*scale)
        text=("已读 " if owned else "")+NAMES[level]+" · "+reason
        label=C.QRectF(box.left(),top-7*scale,min(box.width(),p.fontMetrics().horizontalAdvance(text)+16*scale),24*scale)
        p.fillRect(label,G.QColor("#131820"))
        p.setPen(color)
        p.drawText(label.adjusted(6*scale,0,-3*scale,0),C.Qt.AlignmentFlag.AlignVCenter,
                   p.fontMetrics().elidedText(text,C.Qt.TextElideMode.ElideRight,round(label.width()-9*scale)))
    p.restore()


class ExtentDisplay:
    """Debounce transient board reads while immediately honoring clues and page changes."""
    def __init__(self):
        self.clear()

    def clear(self):
        self.current=self.context=self.pending=None
        self.misses=0
        self.last_time=0
        self.accepted_time=0
        self.recent=[]

    def observe(self,scene,estimate,context,now):
        if scene not in ("board","idle") or scene=="board" and not estimate:
            self.clear()
            return None
        if scene=="idle":
            self.misses+=1
            if self.misses>1 or now-self.last_time>1.5:self.clear()
            return self.current
        self.misses=0
        self.last_time=now
        # An unresolved outline can change shape for one frame during a transition.
        key=(estimate.get("total"),tuple(estimate.get("footprint",())),tuple(estimate.get("row_implied",())),tuple(estimate.get("projected",())))
        if context!=self.context:self.recent.clear()
        self.recent=(self.recent+[estimate])[-3:]
        if not self.current or context!=self.context or self.pending==key or estimate.get("total") is None:
            self.current=estimate
            self.accepted_time=now
        elif now-self.accepted_time>=2 and len(self.recent)==3 and all(s.get("total") is not None for s in self.recent):
            # Continuous OCR variation must not freeze a genuinely evolving board.
            self.current=sorted(self.recent,key=lambda s:s["total"])[1]
            self.accepted_time=now
        self.pending=key
        self.context=context
        return self.current


class BoardOverlay(W.QWidget):
    def __init__(self):
        flags = C.Qt.WindowType
        super().__init__(None, flags.Tool | flags.FramelessWindowHint
                         | flags.WindowTransparentForInput | flags.WindowDoesNotAcceptFocus)
        self.setWindowTitle("拍卖估价 · 占格边界")
        self.setAttribute(C.Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(C.Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.estimate = None
        self.paint_count = 0
        self.cards = ()
        self.draw_board = True
        self.last_drawn = None

    def sync(self, enabled):
        if not enabled or not (self.draw_board and self.estimate or self.cards):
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
        bounds = (x,y,x+w,y+h)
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
        paint=(self.estimate if self.draw_board else None,self.cards,w,h)
        if showing or paint!=self.last_drawn:
            self.last_drawn=paint
            self.update()

    def status(self):
        hwnd = int(self.winId())
        return {"visible": bool(win32gui.IsWindowVisible(hwnd)), "rect": win32gui.GetWindowRect(hwnd),
                "paints": self.paint_count, "projected": len((self.estimate or {}).get("projected", ())),
                "topmost": bool(win32gui.GetWindowLong(hwnd, -20) & 8)}

    def paintEvent(self, _):
        p=G.QPainter(self)
        w,h=self.width(),self.height()
        if self.draw_board and self.estimate:
            left,top,right,bottom=BOARD_RECT
            title=h*32/1080
            p.save()
            p.translate(w*left,h*top-title)
            draw_extent(p,C.QRectF(0,title,w*(right-left),h*(bottom-top)),self.estimate)
            p.restore()
        draw_cards(p,w,h,self.cards)
        p.end()
        self.paint_count+=1
