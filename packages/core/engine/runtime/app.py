"""The Application: composition root of the engine core.

Owns config, time, event bus, logger, diagnostics, task system, module host,
engine loop, resources, and ECS.
"""

from __future__ import annotations

from typing import Any, Optional

from engine.debug import DebugMenuSystem, debug_menu_enabled_from_env
from engine.shared.config import CVar, ConfigRegistry
from engine.shared.diagnostics import Diagnostics
from engine.shared.events import EventBus
from engine.shared.logging import LogLevel, Logger
from engine.shared.time import Time
from engine.tasks.system import TaskSystem
from engine.runtime.modules import ModuleHost
from engine.runtime.loop import EngineLoop
from engine.resources.manager import ResourceManager
from engine.resources.vfs import VFS
from engine.resources.format_loaders import register_builtin_loaders
from engine.ecs.world import World as EcsWorld
from engine.graphics.graphics import Graphics
from engine.graphics.resource_integration import bind_gpu_finalization
from engine.input.input import Input
from engine.physics.physics import Physics
from engine.physics.ecs_sync import PhysicsSync
from engine.world.world import World
from engine.audio.audio import Audio


class AppConfig:
    """Strongly typed application configuration.

    Only settings the kernel itself requires. Future subsystems register their
    own configuration through the shared ConfigRegistry.
    """

    def __init__(
        self,
        name: str = "PyMordial",
        fixed_hz: float = 60.0,
        max_delta_time: float = 0.20,
        max_frames: int | None = None,
        headless: bool = False,
        debug: bool = False,
        debug_menu: bool = False,
    ) -> None:
        if fixed_hz <= 0.0 or fixed_hz > 1000.0:
            raise ValueError("fixed_hz must be in (0, 1000]")
        if max_delta_time <= 0.0:
            raise ValueError("max_delta_time must be positive")
        if max_frames is not None and max_frames < 0:
            raise ValueError("max_frames must be non-negative or None")

        self.name = name
        self.fixed_hz = fixed_hz
        self.max_delta_time = max_delta_time
        self.max_frames = max_frames
        self.headless = headless
        self.debug = debug
        self.debug_menu = debug_menu


class Application:
    """Composition root owning Core shared services and the module host."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config if config is not None else AppConfig()
        self.time = Time(fixed_dt=1.0 / self.config.fixed_hz, max_delta_time=self.config.max_delta_time)
        self.events = EventBus()
        self.logging = Logger(
            console=True,
            ring_buffer=True,
            min_level=LogLevel.DEBUG if self.config.debug else LogLevel.WARN,
        )
        self.diagnostics = Diagnostics(enabled=True)
        self.config_registry = ConfigRegistry()
        self.tasks = TaskSystem()
        self.modules = ModuleHost()
        self.loop = EngineLoop(self)
        self.resources = ResourceManager(vfs=VFS(), tasks=self.tasks)
        self.ecs = EcsWorld()
        self.world = World(ecs=self.ecs)
        self.graphics: Optional[Graphics] = None
        self._gpu_cache = None
        self.physics: Optional[Physics] = None
        self.physics_sync: Optional[PhysicsSync] = None
        self.input: Optional[Input] = None
        self.audio: Optional[Audio] = None

        # Opt-in developer debug menus (F1/F2/F3). Only allocated when enabled
        # via AppConfig or the PYMORDIAL_DEBUG_MENU / PYMORDIAL_DEBUG env var.
        debug_menu_on = (
            bool(self.config.debug_menu)
            or bool(self.config.debug)
            or debug_menu_enabled_from_env()
        )
        self.debug_menu: Optional[DebugMenuSystem] = (
            DebugMenuSystem() if debug_menu_on else None
        )
        self._input_blockers: list = []
        # Interactive developer menus block gameplay input through the standard
        # Application input blocker path.
        self.register_input_blocker(
            lambda: bool(
                self.debug_menu is not None
                and self.debug_menu.blocks_game_input
            )
        )

        # Register kernel configuration variables.
        self.config_registry.register(CVar("engine.fixed_hz", self.config.fixed_hz, "Fixed simulation frequency in Hz"))
        self.config_registry.register(CVar("engine.max_delta_time", self.config.max_delta_time, "Maximum frame delta clamp in seconds"))
        self.config_registry.register(CVar("engine.debug", self.config.debug, "Debug/development flag"))
        self.config_registry.register(CVar("engine.debug_menu", debug_menu_on, "Developer debug menus enabled"))

        # Register built-in CPU resource format loaders.
        register_builtin_loaders(self.resources)

        self._started = False
        self._stopping = False
        self.paused = False

    @property
    def is_running(self) -> bool:
        return self.loop.is_running

    @property
    def logger(self) -> Logger:
        return self.logging

    def add_module(self, module_id: str, factory, manifest=None) -> Any:
        """Register a module factory and return the registry record."""
        return self.modules.registry.register(module_id, factory, manifest)

    def add_module_instance(self, instance: Any, module_id: str | None = None) -> Any:
        """Register an already-constructed module instance."""
        return self.modules.registry.register_instance(instance, module_id)

    def get_module(self, module_id: str) -> Any:
        """Look up an attached module instance by id. Returns None if not attached."""
        record = self.modules.registry.get(module_id)
        return record.instance if record is not None else None

    def has_module(self, module_id: str) -> bool:
        record = self.modules.registry.get(module_id)
        return record is not None and record.instance is not None

    def start_graphics(
        self,
        width: int = 1280,
        height: int = 720,
        headless: bool = False,
        device=None,
        presenter=None,
    ) -> Graphics:
        """Initialize Graphics and wire CPU->GPU resource finalization."""
        if self.graphics is not None:
            return self.graphics
        if presenter is None and not headless and device is None:
            presenter = self._resolve_window_presenter(width, height)
        if not headless and presenter is not None:
            # Adopt the actual window size when a window already exists (e.g.
            # started by the input backend at its default size), otherwise the
            # GL viewport can be smaller than the window.
            getter = getattr(presenter, "current_drawable_size", None)
            if callable(getter):
                try:
                    size = getter()
                    w, h = int(size[0]), int(size[1])
                    if w > 0 and h > 0:
                        width, height = w, h
                except Exception:
                    pass
        graphics = Graphics(
            width=width,
            height=height,
            headless=headless,
            device=device,
            presenter=presenter,
        )
        graphics.start()
        self.graphics = graphics
        self._gpu_cache = bind_gpu_finalization(self.resources, self.graphics)
        if self.debug_menu is not None:
            self.debug_menu.bind_graphics(self.graphics)
            self.graphics.debug_menu = self.debug_menu
        return self.graphics

    def start_window(
        self,
        width: int = 1280,
        height: int = 720,
        *,
        title: str | None = None,
        headless: bool = False,
        device=None,
        presenter=None,
    ) -> Graphics:
        """Start input and graphics as a standard game window.

        Convenience wrapper around :meth:`start_input` and
        :meth:`start_graphics` that also sets the window title when running
        with a real window.
        """
        self.start_input()
        graphics = self.start_graphics(
            width=width,
            height=height,
            headless=headless,
            device=device,
            presenter=presenter,
        )
        if title and self.input is not None and not headless:
            try:
                self.input.set_window_title(str(title))
            except Exception:
                pass
        return graphics

    # ------------------------------------------------------------------ debug tools
    def enable_debug_menu(self) -> DebugMenuSystem:
        """Enable the developer debug menus at runtime (opt-in)."""
        if self.debug_menu is None:
            self.debug_menu = DebugMenuSystem()
            if self.graphics is not None:
                self.debug_menu.bind_graphics(self.graphics)
                self.graphics.debug_menu = self.debug_menu
        return self.debug_menu

    def disable_debug_menu(self) -> None:
        """Turn off and release the debug menus."""
        if self.debug_menu is not None:
            self.debug_menu.close()
            self.debug_menu.enabled = False

    def register_input_blocker(self, blocker) -> None:
        """Register a callable returning True when gameplay input is blocked."""
        if callable(blocker) and blocker not in self._input_blockers:
            self._input_blockers.append(blocker)

    @property
    def input_blocked(self) -> bool:
        for blocker in self._input_blockers:
            try:
                if blocker():
                    return True
            except Exception:
                continue
        return False

    def register_debug_options(self, contributor) -> None:
        """Register a module/game contributor of custom F3 debug options.

        The contributor is a callable accepting a ``DebugOptions`` registry or
        an object exposing ``register_debug_options(options)``. No-op when the
        debug menus are disabled.
        """
        if self.debug_menu is not None:
            self.debug_menu.register_contributor(contributor)

    def _resolve_window_presenter(self, width: int, height: int):
        """Resolve a window presenter for non-headless graphics startup.

        Reuses a window already created by a started input subsystem, otherwise
        creates the Core pygame window.
        """
        if self.input is not None:
            dev = getattr(self.input, "device", None)
            pres = getattr(dev, "presenter", None) if dev is not None else None
            if pres is not None:
                return pres
        try:
            from engine.graphics.window.pygame_presenter import ensure_pygame_window

            return ensure_pygame_window(width, height)
        except Exception:
            return None

    def start_physics(self, device=None) -> Physics:
        """Initialize the physics simulation world (optional; lazy)."""
        if self.physics is not None:
            return self.physics
        physics = Physics(device=device)
        physics.start()
        self.physics = physics
        self.physics_sync = PhysicsSync(self.physics.device)
        self.world.bind_physics(self.physics, self.physics_sync)
        return self.physics

    def start_input(self, device=None) -> Input:
        """Initialize the input device (optional; lazy)."""
        if self.input is not None:
            return self.input
        input_service = Input(device=device)
        input_service.start()
        self.input = input_service
        return self.input

    def start_world(self) -> World:
        """Initialize and activate the world (optional; lazy)."""
        if self.world.is_active:
            return self.world
        self.world.activate()
        return self.world

    def start_audio(self, device=None) -> Audio:
        """Initialize the audio device (optional; lazy)."""
        if self.audio is not None:
            return self.audio
        audio = Audio(device=device)
        audio.start()
        self.audio = audio
        return self.audio

    def start(self) -> None:
        """Initialize shared services and attach all registered modules."""
        if self._started:
            return
        self._started = True
        self.logger.info("engine", f"Starting {self.config.name}")
        self.tasks.start()
        self.modules.attach_all(self)
        if self.debug_menu is not None:
            self.debug_menu.bind_graphics(self.graphics)
            if self.graphics is not None:
                self.graphics.debug_menu = self.debug_menu
            self.debug_menu.refresh_modules(self)

    def step(self, frame_time: float | None = None) -> int:
        """Execute a single engine frame. Returns the number of fixed ticks."""
        if not self._started:
            raise RuntimeError("Application.start() must be called before stepping the loop")
        return self.loop.step_frame(frame_time)

    def run(self) -> None:
        """Run the engine loop until stopped or max_frames is reached."""
        self.start()
        try:
            self.loop.run(max_frames=self.config.max_frames)
        finally:
            self.shutdown()

    def set_paused(self, paused: bool) -> None:
        """Set the application simulation pause state for time-driven modules."""
        self.paused = bool(paused)

    def stop(self) -> None:
        """Request the frame loop to stop.

        This does not mark the Application as shut down: a later
        :meth:`shutdown` must still perform deterministic cleanup.
        """
        self.loop.stop()

    def shutdown(self) -> None:
        """Deterministic shutdown: stop loop, graphics, resources, tasks, detach modules, finalize services."""
        if self._stopping:
            return
        self._stopping = True
        self.loop.stop()
        # Graphics destroys GPU resources before backend/context shutdown.
        if self.debug_menu is not None:
            self.debug_menu.shutdown()
        if self.graphics is not None:
            self.graphics.shutdown()
            self.graphics = None
        # World destroys world-owned physics bodies/colliders before Physics shuts down.
        self.world.shutdown()
        # Physics destroys simulation resources before shutdown.
        if self.physics is not None:
            self.physics.shutdown()
            self.physics = None
        # Input destroys input device resources before shutdown.
        if self.input is not None:
            self.input.shutdown()
            self.input = None
        # Audio destroys audio resources before shutdown.
        if self.audio is not None:
            self.audio.shutdown()
            self.audio = None
        # Resources stop accepting requests before Tasks shut down.
        self.resources.shutdown()
        self.tasks.shutdown(wait=True)
        self.modules.detach_all(self)
        self.ecs.clear()
        self.logging.shutdown()
        self.logger.info("engine", "Shutdown complete")


__all__ = ["AppConfig", "Application"]
