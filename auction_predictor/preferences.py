from PySide6.QtCore import QSettings

VENUES = ["自动识别场次", "新贵场", "大众场", "富豪场"]


def open_preferences(folder):
    return QSettings(str(folder / "settings.ini"), QSettings.Format.IniFormat)
