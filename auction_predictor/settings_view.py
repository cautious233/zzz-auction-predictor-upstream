from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFormLayout
from qfluentwidgets import CheckBox, ComboBox, Slider, PrimaryPushButton, BodyLabel
from one_dragon_qt.widgets.app_setting.app_setting_flyout import AppSettingFlyout

from .const import APP_ID, SKILLS
from .launcher import launch_from_manager
from .preferences import VENUES, open_preferences


class AuctionSettings(AppSettingFlyout):
    def _setup_ui(self, layout):
        self.prefs = open_preferences(Path(self.ctx.get_plugin_data_dir(APP_ID)))
        start = PrimaryPushButton("启动估价助手", self)
        start.clicked.connect(self.launch)
        layout.addWidget(start)
        self.launch_status = BodyLabel("", self)
        self.launch_status.hide()
        layout.addWidget(self.launch_status)
        self.flags = {}
        for key, title in (("capture", "捕获游戏盘面"), ("hud", "显示悬浮窗和棋盘标记"),
                           ("extent", "在棋盘上画占格边界")):
            box = CheckBox(title, self)
            self.flags[key] = box
            layout.addWidget(box)
        form = QFormLayout()
        layout.addLayout(form)
        self.opacity = Slider(Qt.Orientation.Horizontal, self)
        self.opacity.setRange(22, 100)
        form.addRow("不透明度", self.opacity)
        self.venue = ComboBox(self)
        self.venue.addItems(VENUES)
        form.addRow("场次", self.venue)
        self.role = ComboBox(self)
        self.role.addItem("自动识别角色技能")
        self.role.addItems(list(SKILLS))
        form.addRow("角色", self.role)

    def init_config(self):
        self.prefs.sync()
        for key, box in self.flags.items():
            box.setChecked(self.prefs.value(key, True, bool))
            box.toggled.connect(lambda value, k=key: self.save(k, value))
        self.opacity.setValue(self.prefs.value("opacity", 95, int))
        self.opacity.valueChanged.connect(lambda value: self.save("opacity", value))
        self.venue.setCurrentText(self.prefs.value("venue", VENUES[0], str))
        self.venue.currentTextChanged.connect(lambda value: self.save("venue", value))
        self.role.setCurrentText(self.prefs.value("role", "", str) or "自动识别角色技能")
        self.role.currentIndexChanged.connect(lambda i: self.save("role", self.role.currentText() if i else ""))

    def launch(self):
        try:
            message = launch_from_manager(self.ctx)
        except OSError as err:
            message = f"启动失败 · {err}"
        self.launch_status.setText(message)
        self.launch_status.show()

    def save(self, key, value):
        self.prefs.setValue(key, value)
        self.prefs.sync()
