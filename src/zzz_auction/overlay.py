"""悬浮 HUD 模式：把 Web 控制台变成一个始终置顶、半透明、可鼠标穿透的小窗。

技术路线和 akasha-navigator 一致 —— WebView2 内核 + 原生窗口属性：
  1. frameless + 置顶          -> 盖在游戏上面
  2. SetLayeredWindowAttributes -> 整体半透明（能看见下面的游戏）
  3. WS_EX_TRANSPARENT          -> 鼠标穿透（点击落到游戏里）
  4. SetWindowDisplayAffinity   -> 对截屏不可见（不污染自己的盘面识别）
"""

from __future__ import annotations

import threading
import time
from typing import Optional

from . import winutil
from .config import HOTKEY_META, load_config

HUD_TITLE = "ZZZ-AUCTION-HUD"
OPACITY_STEPS = (100, 88, 76, 64, 52, 40)


class HudController:
    """管理 HUD 窗口的原生属性，并把它暴露给页面 JS 调用。"""

    def __init__(self, cfg: Optional[dict] = None) -> None:
        self.cfg = cfg or load_config()
        self.hwnd: Optional[int] = None
        self.opacity_index = self._nearest_step(int(self.cfg.get("opacity", 92)))
        self.click_through = True
        self.capture_excluded = True   # True = 对截屏不可见（默认，保护盘面识别）
        self._visible = True
        self._hotkeys: Optional[winutil.HotkeyListener] = None
        self._window = None
        self._pos = self.cfg.get("pos")
        self._width = int(self.cfg.get("width", 380))
        self._fitted_height = 0

    # ---------- 内部 ----------
    @staticmethod
    def _nearest_step(pct: int) -> int:
        best = 0
        for i, v in enumerate(OPACITY_STEPS):
            if abs(v - pct) < abs(OPACITY_STEPS[best] - pct):
                best = i
        return best

    @property
    def opacity(self) -> int:
        return OPACITY_STEPS[self.opacity_index]

    def _apply_all(self) -> None:
        if not self.hwnd:
            return
        winutil.set_topmost(self.hwnd, True)
        winutil.set_tool_window(self.hwnd, True)
        winutil.set_opacity(self.hwnd, self.opacity)
        winutil.set_click_through(self.hwnd, self.click_through)
        winutil.set_capture_excluded(self.hwnd, self.capture_excluded)

    # ---------- 生命周期 ----------
    def attach(self, window) -> None:
        self._window = window
        hwnd = winutil.hwnd_from_window(window)
        if hwnd is None:
            hwnd = winutil.find_window_by_title(HUD_TITLE)
        self.hwnd = hwnd
        self._place()
        self._apply_all()
        self._start_hotkeys()

    def _place(self) -> None:
        """把窗口挪到右上角。

        注意：pywebview 创建窗口时按 DIP 缩放坐标，而 GetWindowRect/SetWindowPos
        用的是真实像素。所以位置统一在拿到 HWND 之后自己算，避免两套坐标系打架。
        """
        if not self.hwnd:
            return
        if self._pos is not None:
            winutil.move_window(self.hwnd, self._pos[0], self._pos[1])
            return
        rect = winutil.get_window_rect(self.hwnd)
        if rect is None:
            return
        left, top, right, bottom = rect
        w, h = right - left, bottom - top
        ax, ay, aw, ah = winutil.primary_work_area()
        margin = 24
        winutil.move_window(self.hwnd, ax + aw - w - margin, ay + margin)

    def _hotkey_bindings(self):
        """把配置里的热键字符串翻成 (name, mods, vk, callback)，解析失败的直接跳过。"""
        actions = {
            "click_through": self.toggle_click_through,
            "toggle_visible": self.toggle_visible,
            "opacity_up": self.opacity_up,
            "opacity_down": self.opacity_down,
            "capture_toggle": self.toggle_capture,
        }
        bindings = []
        for name, cb in actions.items():
            spec = self.cfg.get("hotkeys", {}).get(name, "")
            parsed = winutil.parse_hotkey(spec)
            if parsed is None:
                continue
            mods, vk = parsed
            bindings.append((name, mods, vk, cb))
        return bindings

    def _start_hotkeys(self) -> None:
        self._hotkeys = winutil.HotkeyListener()
        self._hotkeys.start(self._hotkey_bindings())

    def hotkey_status(self) -> dict:
        """每个热键是否注册成功。False 通常意味着被其它程序占用。"""
        status = self._hotkeys.status if self._hotkeys else {}
        return {name: bool(status.get(name, False)) for name in HOTKEY_META}

    def reload_hotkeys(self, new_cfg: dict) -> dict:
        """热重载：换绑并返回注册结果（含冲突信息）。"""
        self.cfg = new_cfg
        if self._hotkeys is None:
            return {}
        self._hotkeys.apply(self._hotkey_bindings())
        # 换绑在消息线程里异步执行，等它跑完再读状态
        time.sleep(0.25)
        return self.hotkey_status()

    def shutdown(self) -> None:
        if self._hotkeys:
            self._hotkeys.stop()

    # ---------- 给 JS 调的 API ----------
    def begin_drag(self) -> bool:
        if self.hwnd:
            winutil.begin_drag(self.hwnd)
            return True
        return False

    def fit_height(self, css_height: int, dpr: float = 1.0) -> int:
        """由页面按自身内容高度回调。

        页面报的是 CSS 像素，而 SetWindowPos 吃真实像素，所以要乘 devicePixelRatio。
        只有这样在 125% / 150% / 175% 各种缩放下窗口才不会被裁掉底部。
        """
        h = max(180, min(900, int(css_height)))
        if self.hwnd is None:
            return h
        if abs(h - self._fitted_height) <= 2 and self._fitted_height:
            return self._fitted_height
        self._fitted_height = h
        try:
            scale = float(dpr) if dpr and float(dpr) > 0.5 else 1.0
            phys_w = int(round(self._width * scale))
            phys_h = int(round(h * scale))
            winutil.resize_window(self.hwnd, phys_w, phys_h)
            self._apply_all()
            self._place()
        except Exception:
            pass
        return h

    def get_controls(self) -> dict:
        return {"through": self.click_through, "opacity": self.opacity}

    def toggle_click_through(self) -> bool:
        self.click_through = not self.click_through
        if self.hwnd:
            winutil.set_click_through(self.hwnd, self.click_through)
        return self.click_through

    def toggle_capture(self) -> bool:
        """切换「能否被截图/录屏拍到」。返回切换后的状态（True = 现在能被拍到）。"""
        self.capture_excluded = not self.capture_excluded
        if self.hwnd:
            ok = winutil.set_capture_excluded(self.hwnd, self.capture_excluded)
            if not ok:
                # 设置失败就回滚，避免界面状态和实际不一致
                self.capture_excluded = not self.capture_excluded
        self._push_capture_state()
        return not self.capture_excluded

    @property
    def capture_visible(self) -> bool:
        return not self.capture_excluded

    def _push_capture_state(self) -> None:
        """把状态推给 HUD 页面，让边框和角标跟着变。"""
        if self._window is None:
            return
        try:
            self._window.evaluate_js(
                "window.__hudSetCaptureVisible && window.__hudSetCaptureVisible(%s)"
                % ("true" if self.capture_visible else "false")
            )
        except Exception:
            pass

    def get_capture_state(self) -> bool:
        """页面加载时查询：当前是否处于「可被截图」状态。"""
        return self.capture_visible

    def cycle_opacity(self) -> int:
        self.opacity_index = (self.opacity_index + 1) % len(OPACITY_STEPS)
        if self.hwnd:
            winutil.set_opacity(self.hwnd, self.opacity)
        return self.opacity

    def opacity_up(self) -> int:
        self.opacity_index = max(0, self.opacity_index - 1)
        if self.hwnd:
            winutil.set_opacity(self.hwnd, self.opacity)
        return self.opacity

    def opacity_down(self) -> int:
        self.opacity_index = min(len(OPACITY_STEPS) - 1, self.opacity_index + 1)
        if self.hwnd:
            winutil.set_opacity(self.hwnd, self.opacity)
        return self.opacity

    def hide_hud(self) -> None:
        self._set_visible(False)

    def toggle_visible(self) -> bool:
        self._set_visible(not self._visible)
        return self._visible

    def _set_visible(self, visible: bool) -> None:
        self._visible = visible
        if self._window is None:
            return
        try:
            if visible:
                self._window.show()
                if self.hwnd:
                    winutil.set_topmost(self.hwnd, True)
                    winutil.set_capture_excluded(self.hwnd, self.capture_excluded)
            else:
                self._window.hide()
        except Exception:
            pass


_active_controller: Optional[HudController] = None


def get_active_controller() -> Optional[HudController]:
    """给后端 API 用：拿到当前运行中的 HUD 控制器（没有悬浮窗时返回 None）。"""
    return _active_controller


def run_overlay(url: str, cfg: Optional[dict] = None) -> None:
    """阻塞运行悬浮窗（必须在主线程调用）。"""
    global _active_controller
    import webview  # 延迟导入，非 overlay 模式不需要

    cfg = cfg or load_config()
    width = int(cfg.get("width", 380))
    height = int(cfg.get("height", 330))

    hud_url = url.rstrip("/") + "/hud"
    controller = HudController(cfg)
    controller._width = width
    _active_controller = controller

    window = webview.create_window(
        HUD_TITLE,
        url=hud_url,
        width=width,
        height=height,
        frameless=True,
        easy_drag=False,      # 用自绘拖拽条，避免抢占按钮点击
        on_top=True,
        resizable=True,
        js_api=controller,
        background_color="#0b0e14",
    )

    def _on_shown(win=window):
        # 等 WebView 真正出画面再改窗口样式，否则 Handle 可能还没建好
        for _ in range(50):
            time.sleep(0.05)
            hwnd = winutil.hwnd_from_window(win) or winutil.find_window_by_title(HUD_TITLE)
            if hwnd:
                controller.attach(win)
                break

    def _bootstrap(*_ignored):
        threading.Thread(target=_on_shown, daemon=True).start()

    try:
        webview.start(_bootstrap, window, debug=False)
    finally:
        controller.shutdown()
        _active_controller = None
