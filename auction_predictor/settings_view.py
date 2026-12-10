from pathlib import Path

from PySide6.QtCore import Qt, QSignalBlocker, QTimer, QUuid
from PySide6.QtWidgets import (QFormLayout, QLabel, QPushButton, QTabWidget,
                               QTextBrowser, QVBoxLayout, QWidget)
from qfluentwidgets import CheckBox, ComboBox, Slider
from one_dragon_qt.widgets.app_setting.app_setting_flyout import AppSettingFlyout

from .const import SKILLS
from .controls import ControlSettings, MatchSettings
from .launcher import data_folder
from .match_preview import MatchPreview
from .preferences import VENUES, open_preferences
from .run_button import RunButton


class AuctionSettings(AppSettingFlyout):
    def _setup_ui(self,layout):
        self.folder=data_folder(self.ctx)
        self.prefs=open_preferences(self.folder)
        self.page_stamp=None
        self.run=RunButton(self.ctx,self)
        layout.addWidget(self.run)
        self.status=QLabel()
        layout.addWidget(self.status)
        self.tabs=QTabWidget()
        layout.addWidget(self.tabs)
        main=QWidget()
        form=QFormLayout(main)
        extras=QWidget()
        advanced=QFormLayout(extras)
        advanced.setContentsMargins(0,0,0,0)
        self.flags={}
        flags=[("capture","捕获游戏盘面"),("hud","显示悬浮窗和棋盘标记"),
               ("extent","在棋盘上画占格边界"),("passthrough","悬浮窗鼠标穿透")]
        for key,title in flags:
            box=CheckBox(title,self)
            self.flags[key]=box
            (form if key in ("capture","hud") else advanced).addRow(box)
            box.toggled.connect(lambda on,k=key:self.save(k,on))
        self.opacity=Slider(Qt.Orientation.Horizontal,self)
        self.opacity.setRange(22,100)
        advanced.addRow("不透明度",self.opacity)
        self.opacity.valueChanged.connect(lambda n:self.save("opacity",n))
        self.venue=ComboBox(self)
        self.venue.addItems(VENUES)
        form.addRow("场次",self.venue)
        self.venue.currentTextChanged.connect(lambda text:self.save("venue",text))
        self.algorithm=ComboBox(self)
        self.algorithm.addItems(["按场次推荐","联合库存（实验）","原版"])
        form.addRow("估价模型",self.algorithm)
        self.algorithm.currentTextChanged.connect(lambda text:self.save("algorithm",text))
        self.role=ComboBox(self)
        self.role.addItems(["自动识别角色技能",*SKILLS])
        advanced.addRow("角色",self.role)
        self.role.currentIndexChanged.connect(lambda i:self.save("role",self.role.currentText() if i else ""))
        keys=QPushButton("快捷键设置…",self)
        keys.clicked.connect(lambda:ControlSettings(self.prefs,self).exec())
        advanced.addRow(keys)
        more=QPushButton("显示与识别设置")
        more.setCheckable(True)
        form.addRow(more)
        form.addRow(extras)
        extras.hide()
        more.toggled.connect(extras.setVisible)
        self.tabs.addTab(main,"估价")
        self.preview=MatchPreview(self.folder)
        self.match_options=MatchSettings(self.prefs,self,self.preview.get)
        self.tabs.addTab(self.match_options,"自动匹配")
        page=QWidget()
        details=QVBoxLayout(page)
        self.details=QTextBrowser()
        self.details.setMinimumSize(300,220)
        details.addWidget(self.details)
        self.reset_button=QPushButton("开始新局")
        self.reset_button.clicked.connect(lambda:self.save("reset_request",QUuid.createUuid().toString()))
        details.addWidget(self.reset_button)
        self.tabs.addTab(page,"本局详情")
        self.timer=QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(500)

    def init_config(self):
        self.refresh()

    def refresh(self):
        self.prefs.sync()
        self.match_options.refresh()
        for key,box in self.flags.items():
            with QSignalBlocker(box):box.setChecked(self.prefs.value(key,True,bool))
        with QSignalBlocker(self.opacity):self.opacity.setValue(self.prefs.value("opacity",95,int))
        with QSignalBlocker(self.venue):self.venue.setCurrentText(self.prefs.value("venue",VENUES[0],str))
        with QSignalBlocker(self.algorithm):self.algorithm.setCurrentText(self.prefs.value("algorithm","按场次推荐",str))
        with QSignalBlocker(self.role):self.role.setCurrentText(self.prefs.value("role","",str) or "自动识别角色技能")
        active=bool(self.run.panel)
        self.reset_button.setEnabled(active)
        note=self.prefs.value("runtime/hotkeys","",str) or self.prefs.value("runtime/status","正在启动",str)
        if not self.flags["capture"].isChecked():note="已暂停捕获"
        self.status.setText(note if active else "估价已停止")
        if self.tabs.currentIndex()==2:
            page=self.folder/"本局.html"
            try:
                stamp=page.stat().st_mtime_ns
                if stamp!=self.page_stamp:
                    self.details.setHtml(page.read_text(encoding="utf8"))
                    self.page_stamp=stamp
            except FileNotFoundError:
                self.details.setPlainText("等待首个盘面")

    def save(self,key,value):
        self.prefs.setValue(key,value)
        self.prefs.sync()
