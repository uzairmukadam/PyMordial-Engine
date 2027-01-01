"""Optional Dear ImGui backend for the Core developer debug menus.

This module is optional: when ``imgui-bundle`` is not installed the debug
system keeps using the built-in text overlay fallback. The backend owns all
ImGui-specific types and exposes only plain Core types to the rest of engine.
"""

from __future__ import annotations

from typing import Any

from engine.input.types import Key, MouseButton

try:  # pragma: no cover - optional dependency
    from imgui_bundle import ImVec2, imgui

    _IMGUI_ERROR: Exception | None = None
except Exception as exc:  # pragma: no cover - fallback path
    ImVec2 = None  # type: ignore[assignment]
    imgui = None  # type: ignore[assignment]
    _IMGUI_ERROR = exc

from .options import (
    ActionOption,
    ChoiceOption,
    DebugOption,
    InfoOption,
    NumberOption,
    ToggleOption,
)

MENU_OFF = "off"
MENU_PERF = "perf"
MENU_GRAPHICS = "graphics"
MENU_CUSTOM = "custom"

_KEY_PAIRS = (
    ("TAB", "tab"),
    ("LEFT", "left_arrow"),
    ("RIGHT", "right_arrow"),
    ("UP", "up_arrow"),
    ("DOWN", "down_arrow"),
    ("RETURN", "enter"),
    ("ESCAPE", "escape"),
    ("BACKSPACE", "backspace"),
    ("SPACE", "space"),
    ("DELETE", "delete"),
    ("HOME", "home"),
    ("END", "end"),
)


def imgui_available() -> bool:
    return imgui is not None


class ImGuiDebugBackend:
    """ImGui rendering backend for ``DebugMenuSystem``."""

    def __init__(self) -> None:
        self._initialized = False
        self._context = None
        self._backends = getattr(imgui, "backends", None) if imgui is not None else None

    @staticmethod
    def is_available() -> bool:
        return imgui is not None and ImVec2 is not None

    def initialize(self, graphics) -> bool:
        if not self.is_available() or graphics is None:
            return False
        if getattr(graphics, "headless", False):
            return False
        try:
            self._context = imgui.create_context()
            imgui.set_current_context(self._context)
            io = imgui.get_io()
            flags = getattr(getattr(imgui, "ConfigFlags_", None), "nav_enable_keyboard", None)
            if flags is not None:
                io.config_flags |= flags
            if not self._backends.opengl3_init("#version 430"):
                raise RuntimeError("ImGui OpenGL3 backend failed to initialize")
            self._initialized = True
            return True
        except Exception:
            self.shutdown()
            return False

    def shutdown(self) -> None:
        if not self._initialized:
            return
        try:
            if self._backends is not None:
                self._backends.opengl3_shutdown()
        except Exception:
            pass
        try:
            if self._context is not None and imgui is not None:
                imgui.destroy_context(self._context)
        except Exception:
            pass
        self._initialized = False
        self._context = None

    # ------------------------------------------------------------------ input
    def _apply_input(self, system, graphics, context: dict[str, Any]) -> tuple[int, int]:
        io = imgui.get_io()
        display_w = max(1, int(getattr(graphics, "display_width", 1)))
        display_h = max(1, int(getattr(graphics, "display_height", 1)))
        fb_w = max(1, int(getattr(graphics, "framebuffer_width", display_w)))
        fb_h = max(1, int(getattr(graphics, "framebuffer_height", display_h)))
        io.display_size = ImVec2(float(display_w), float(display_h))
        io.display_framebuffer_scale = ImVec2(
            float(fb_w) / float(display_w), float(fb_h) / float(display_h)
        )
        try:
            io.delta_time = max(0.001, float(context.get("frame_time_ms", 16.0)) / 1000.0)
        except Exception:
            io.delta_time = 1.0 / 60.0

        app = getattr(system, "_app", None)
        input_service = getattr(app, "input", None) if app is not None else None
        if input_service is None:
            return display_w, display_h
        try:
            mx, my = input_service.mouse_position()
            io.add_mouse_pos_event(float(mx), float(my))
        except Exception:
            pass
        for button, index in (
            (MouseButton.LEFT, 0),
            (MouseButton.RIGHT, 1),
            (MouseButton.MIDDLE, 2),
        ):
            try:
                io.add_mouse_button_event(
                    index, bool(input_service.mouse_button_down(button))
                )
            except Exception:
                pass
        try:
            _sx, sy = input_service.mouse_scroll()
            if sy:
                try:
                    io.add_mouse_wheel_event(0.0, float(sy))
                except TypeError:
                    io.add_mouse_wheel_event(float(sy))
        except Exception:
            pass
        for core_name, imgui_name in _KEY_PAIRS:
            core_key = getattr(Key, core_name, None)
            im_key = getattr(imgui.Key, imgui_name, None)
            if core_key is None or im_key is None:
                continue
            try:
                io.add_key_event(im_key, bool(input_service.key_down(core_key)))
            except Exception:
                continue
        return display_w, display_h

    # ------------------------------------------------------------------ drawing
    @staticmethod
    def _text(value: str) -> None:
        fn = getattr(imgui, "text_unformatted", None) or imgui.text
        fn(str(value))

    def _draw_option(self, option: DebugOption) -> None:
        if isinstance(option, ToggleOption):
            changed, value = imgui.checkbox(option.label, option.value())
            if changed:
                option.set_value(bool(value))
        elif isinstance(option, ChoiceOption):
            choices = option.choices()
            labels = [option.format_value(choice) for choice in choices]
            if labels:
                changed, index = imgui.combo(option.label, option.index(), labels)
                if changed and 0 <= int(index) < len(choices):
                    option.set_value(choices[int(index)])
        elif isinstance(option, NumberOption):
            changed, value = imgui.slider_float(
                option.label,
                float(option.value()),
                float(option.minimum),
                float(option.maximum),
            )
            if changed:
                option.set_value(float(value))
        elif isinstance(option, ActionOption):
            if imgui.button(option.label):
                option.activate(0)
        elif isinstance(option, InfoOption):
            self._text(f"{option.label}: {option.display_value()}")
        else:
            self._text(option.row_text())

    def _draw_sections(self, sections, title: str) -> None:
        if not sections:
            return
        for section in sections:
            if not section.options:
                continue
            imgui.begin(f"{title} - {section.name}")
            for option in section.options:
                self._draw_option(option)
            imgui.end()

    def render(self, system, renderer, context: dict[str, Any]) -> bool:
        if not self._initialized:
            return False
        active = system.active
        if active == MENU_OFF:
            return False
        graphics = renderer.graphics
        self._apply_input(system, graphics, context)

        self._backends.opengl3_new_frame()
        imgui.new_frame()

        if active == MENU_PERF:
            try:
                panels = system._build_perf_panels(context)
            except Exception:
                panels = []
            for panel in panels:
                imgui.begin(str(panel.title))
                for line in panel.lines:
                    self._text(str(line))
                imgui.end()
        elif active == MENU_GRAPHICS:
            self._draw_sections(system.graphics_options.sections(), "GRAPHICS [F2]")
        elif active == MENU_CUSTOM:
            self._draw_sections(system.custom_options.sections(), "CUSTOM [F3]")

        imgui.render()
        get_draw_data = getattr(imgui, "get_draw_data", None)
        draw_data = get_draw_data() if callable(get_draw_data) else None
        if draw_data is not None:
            self._backends.opengl3_render_draw_data(draw_data)
            return True
        return False


__all__ = ["ImGuiDebugBackend", "imgui_available"]
