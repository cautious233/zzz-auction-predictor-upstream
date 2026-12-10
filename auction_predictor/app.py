from one_dragon.base.operation.operation_node import operation_node
from zzz_od.application.zzz_application import ZApplication

from .const import APP_ID, APP_NAME
from .launcher import launch_from_manager


class AuctionWindowAction(ZApplication):
    def __init__(self, ctx):
        super().__init__(ctx, APP_ID, op_name=APP_NAME, need_check_game_win=False)

    @operation_node(name="打开拍卖估价窗口", is_start_node=True)
    def open_panel(self):
        try:
            return self.round_success(launch_from_manager(self.ctx))
        except OSError as err:
            return self.round_fail(str(err))
