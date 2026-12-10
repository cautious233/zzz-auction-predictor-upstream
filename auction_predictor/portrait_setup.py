"""Locally label the three opponent portraits and confirmation controls."""
import json
import cv2
import numpy as np
from PySide6 import QtCore as C, QtGui as G, QtWidgets as W

from .const import SKILLS
from .matchmaking import anchor, portrait, read_layout, signature

POINTS = ("第一名对手头像", "第二名对手头像", "第三名对手头像", "匹配确认标题", "接受按钮", "拒绝按钮")


class MapLabel(W.QLabel):
    selected = C.Signal(float, float)

    def mousePressEvent(self, event):
        p = event.position()
        self.selected.emit(p.x()/self.width(), p.y()/self.height())


class PortraitSetup(W.QDialog):
    def __init__(self, prefs, parent=None, preview=None):
        super().__init__(parent)
        self.prefs = prefs
        self.pic = None
        self.points = []
        self.setWindowTitle("匹配确认画面取样")
        layout = W.QVBoxLayout(self)
        choose = W.QPushButton("打开一张完整游戏窗口截图")
        choose.clicked.connect(self.choose)
        layout.addWidget(choose)
        capture = W.QPushButton("读取当前游戏窗口")
        capture.clicked.connect(self.capture)
        layout.addWidget(capture)
        self.caption = W.QLabel("请选择同时含三名对手和两个操作按钮的匹配确认截图。")
        layout.addWidget(self.caption)
        self.canvas = MapLabel()
        self.canvas.setFixedSize(640, 360)
        self.canvas.selected.connect(self.mark)
        layout.addWidget(self.canvas)
        row = W.QHBoxLayout()
        self.roles = []
        for index in range(3):
            row.addWidget(W.QLabel(f"对手 {index+1}"))
            widget = W.QComboBox()
            widget.addItems(["未标注", *SKILLS])
            self.roles.append(widget)
            row.addWidget(widget)
        layout.addLayout(row)
        actions = W.QDialogButtonBox(W.QDialogButtonBox.StandardButton.Save | W.QDialogButtonBox.StandardButton.Cancel)
        reset = actions.addButton("重新标点", W.QDialogButtonBox.ButtonRole.ResetRole)
        reset.clicked.connect(self.reset)
        actions.accepted.connect(self.save)
        actions.rejected.connect(self.reject)
        layout.addWidget(actions)
        if preview is not None:
            self.load(preview)

    def capture(self):
        from .desktop import game_image, PcGameWindow, PrintWindowScreencapper
        capper=PrintWindowScreencapper(PcGameWindow(),1920,1080)
        try:
            image=game_image(capper)
            if image is None:
                raise RuntimeError("请先打开游戏的匹配确认页。")
            self.load(image)
        except Exception as exc:
            W.QMessageBox.warning(self,"读取窗口",str(exc))
        finally:
            capper.cleanup()

    def choose(self):
        path, _ = W.QFileDialog.getOpenFileName(self, "匹配确认截图", "", "图片 (*.png *.jpg *.jpeg *.bmp)")
        if path:
            self.load(cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR))

    def load(self, image):
        if image is None or abs(image.shape[1]/image.shape[0]-16/9) > .05:
            W.QMessageBox.warning(self, "截图", "请选择未裁切的 16:9 游戏窗口截图。")
            return
        self.pic = image
        self.reset()

    def reset(self):
        self.points.clear()
        if self.pic is None:
            return
        self.refresh()

    def refresh(self):
        rgb = cv2.cvtColor(cv2.resize(self.pic, (640, 360)), cv2.COLOR_BGR2RGB)
        for index, (x, y) in enumerate(self.points, 1):
            at = (round(x*640), round(y*360))
            cv2.circle(rgb, at, 8, (255,205,40), 2)
            cv2.putText(rgb,str(index),at,cv2.FONT_HERSHEY_SIMPLEX,.55,(255,235,80),2)
        self.canvas.setPixmap(G.QPixmap.fromImage(G.QImage(rgb.data,640,360,rgb.strides[0],G.QImage.Format.Format_RGB888)))
        self.caption.setText("点击"+POINTS[len(self.points)]+"的中心" if len(self.points)<6 else "请标注认识的对手角色后保存。")

    def mark(self, x, y):
        if self.pic is not None and len(self.points)<6 and .05<x<.95 and .035<y<.965:
            if any(abs(x-xx)<.025 and abs(y-yy)<.03 for xx,yy in self.points):
                return
            self.points.append((x,y))
            self.refresh()

    def save(self):
        if len(self.points)!=6 or not any(w.currentIndex()>0 for w in self.roles):
            W.QMessageBox.warning(self,"取样","请标出全部六个位置，并至少指定一名对手。")
            return
        layout = read_layout(self.prefs)
        samples = layout.get("samples", {})
        anchors = []
        for x,y in self.points[3:]:
            patch = anchor(self.pic,x,y)
            if patch is None or patch.std()<15:
                W.QMessageBox.warning(self,"取样","标题和按钮中心需要包含清晰可辨的文字或图标。")
                return
            anchors.append([x,y,signature(patch)])
        for widget, point in zip(self.roles, self.points):
            if widget.currentIndex():
                patch = portrait(self.pic,*point)
                if patch is None or patch.std()<12:
                    W.QMessageBox.warning(self,"取样","标注的头像缺少可辨特征，请重新标点。")
                    return
                refs = samples.setdefault(widget.currentText(),[])
                value = signature(patch)
                if value not in refs:
                    refs.append(value)
                del refs[:-8]
        self.prefs.setValue("matching/layout", json.dumps(dict(slots=self.points[:3], anchors=anchors, samples=samples)))
        self.prefs.sync()
        self.accept()
