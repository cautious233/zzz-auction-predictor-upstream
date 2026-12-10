from one_dragon.base.operation.application.application_config import ApplicationConfig
from one_dragon.base.operation.application.application_factory import ApplicationFactory

from . import const
from .app import AuctionWindowAction
from .launcher import launch_from_manager as launch_from_manager


def create_manager_button(ctx, parent):
    from .run_button import RunButton
    return RunButton(ctx, parent, compact=True)


class Factory(ApplicationFactory):
    def __init__(self, ctx):
        super().__init__(const)
        self.context = ctx

    def create_config(self, instance_idx, group_id):
        return ApplicationConfig(const.APP_ID, instance_idx, group_id)

    def create_application(self, instance_idx, group_id):
        return AuctionWindowAction(self.context)
