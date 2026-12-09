import os
import subprocess
from pathlib import Path

from one_dragon.base.operation.operation_node import operation_node
from one_dragon.utils import os_utils
from zzz_od.application.zzz_application import ZApplication

from .const import APP_ID, APP_NAME


class AuctionWindowAction(ZApplication):
    def __init__(self, ctx):
        super().__init__(ctx, APP_ID, op_name=APP_NAME, need_check_game_win=False)

    @operation_node(name="打开拍卖估价窗口", is_start_node=True)
    def open_panel(self):
        data = Path(self.ctx.get_plugin_data_dir(APP_ID))
        data.mkdir(parents=True, exist_ok=True)
        host = Path(os_utils.get_work_dir())
        python = host / ".venv" / "Scripts" / "pythonw.exe"
        if not python.is_file():
            return self.round_fail("一条龙 Python 环境不可用")
        env = dict(
            os.environ,
            PYTHONPATH=os.pathsep.join(
                (str(Path(__file__).resolve().parent.parent), str(host / "src"))
            ),
        )
        try:
            with (data / "startup.log").open("w", encoding="utf8") as log:
                subprocess.Popen(
                    [str(python), "-m", APP_ID + ".desktop", str(data)],
                    env=env,
                    cwd=host,
                    stdout=log,
                    stderr=log,
                )
        except OSError as err:
            return self.round_fail(str(err))
        return self.round_success("估价窗口已启动")
