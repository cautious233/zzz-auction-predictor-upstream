import os
import subprocess
from pathlib import Path

import win32con
import win32gui
import win32process
from one_dragon.utils import os_utils

from .const import APP_ID


def data_folder(ctx):
    return Path(ctx.get_plugin_data_dir(APP_ID))


def running_panel(ctx):
    lock = data_folder(ctx) / "companion.lock"
    try:
        pid = int(lock.read_text(encoding="utf8").splitlines()[0])
    except (OSError, ValueError, IndexError):
        return None

    windows = []
    def find_panel(hwnd, _):
        if (win32process.GetWindowThreadProcessId(hwnd)[1] == pid and
                win32gui.GetWindowText(hwnd) == "一条龙 · 拍卖估价"):
            windows.append(hwnd)
    win32gui.EnumWindows(find_panel, None)
    return windows[0] if windows else None


def stop_assistant(ctx, expected_hwnd):
    panel = running_panel(ctx)
    if panel and panel == expected_hwnd:
        win32gui.PostMessage(panel, win32con.WM_CLOSE, 0, 0)


def launch_from_manager(ctx):
    panel = running_panel(ctx)
    if panel:
        return "估价助手已在后台运行"
    data = data_folder(ctx)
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
