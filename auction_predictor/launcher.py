import os
import subprocess
from pathlib import Path

import win32con
import win32gui
import win32process
from one_dragon.utils import os_utils

from .const import APP_ID


def launch_from_manager(ctx):
    data = Path(ctx.get_plugin_data_dir(APP_ID))
    lock = data / "companion.lock"
    try:
        pid = int(lock.read_text(encoding="utf8").splitlines()[0])
    except (OSError, ValueError, IndexError):
        pid = None
    if pid:
        windows = []
        def find_panel(hwnd, _):
            if (win32process.GetWindowThreadProcessId(hwnd)[1] == pid and
                    win32gui.GetWindowText(hwnd) == "一条龙 · 拍卖估价"):
                windows.append(hwnd)
        win32gui.EnumWindows(find_panel, None)
        if windows:
            panel = windows[0]
            win32gui.ShowWindow(panel, win32con.SW_RESTORE if win32gui.IsIconic(panel) else win32con.SW_SHOW)
            try:
                win32gui.SetForegroundWindow(panel)
            except win32gui.error:
                win32gui.FlashWindow(panel, True)
            return "估价助手已在运行，已打开控制台"
    data.mkdir(parents=True, exist_ok=True)
    host = Path(os_utils.get_work_dir())
    python = host / ".venv" / "Scripts" / "pythonw.exe"
    if not python.is_file():
        raise OSError("一条龙 Python 环境不可用")
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(
            (str(Path(__file__).resolve().parent.parent), str(host / "src"))
        ),
    )
    with (data / "startup.log").open("w", encoding="utf8") as log:
        subprocess.Popen(
            [str(python), "-m", APP_ID + ".desktop", str(data)],
            env=env,
            cwd=host,
            stdout=log,
            stderr=log,
        )
    return "已启动估价助手"
