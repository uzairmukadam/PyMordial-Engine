"""Performance metrics collection for the F1 debug menu.

Collects frame timing (FPS, frame time statistics), CPU usage, process and
system RAM, GPU/backend information and tracked GPU memory allocations. OS
facilities are queried through the standard library / native platform APIs
with graceful fallbacks on unsupported platforms.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import os
import sys
import time
from typing import Any

try:  # Windows platform APIs (optional).
    import ctypes
    from ctypes import wintypes
except Exception:  # pragma: no cover - non-Windows or restricted ctypes
    ctypes = None  # type: ignore[assignment]
    wintypes = None  # type: ignore[assignment]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def format_bytes(value: float | int | None) -> str:
    """Human-readable byte size (binary units)."""
    if value is None:
        return "--"
    try:
        amount = float(value)
    except Exception:
        return "--"
    if amount < 0:
        return "--"
    units = ("B", "KB", "MB", "GB", "TB")
    index = 0
    while amount >= 1024.0 and index < len(units) - 1:
        amount /= 1024.0
        index += 1
    if index == 0:
        return f"{int(amount)} B"
    return f"{amount:.1f} {units[index]}"


# --------------------------------------------------------------------------- #
# Native memory / CPU sampling
# --------------------------------------------------------------------------- #


if sys.platform == "win32" and ctypes is not None:  # pragma: no branch

    class _MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", wintypes.DWORD),
            ("dwMemoryLoad", wintypes.DWORD),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    class _FILETIME(ctypes.Structure):
        _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]

    def _filetime_to_int(value: "_FILETIME") -> int:
        return (int(value.dwHighDateTime) << 32) | int(value.dwLowDateTime)

    def _sample_system_cpu() -> int | None:
        """Return a monotonic-ish counter of busy+idle system CPU time."""
        try:
            idle = _FILETIME()
            kernel = _FILETIME()
            user = _FILETIME()
            if not ctypes.windll.kernel32.GetSystemTimes(
                ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
            ):
                return None
            total = _filetime_to_int(kernel) + _filetime_to_int(user)
            idle_ticks = _filetime_to_int(idle)
            bus = total - idle_ticks
            return bus if bus >= 0 else None
        except Exception:
            return None

    def _sample_os_memory() -> tuple[int, int, int]:
        """Return (process_rss_bytes, system_used_bytes, system_total_bytes)."""
        process_rss = 0
        used = total = 0
        try:
            counters = _PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(
                handle, ctypes.byref(counters), counters.cb
            ):
                process_rss = int(counters.WorkingSetSize)
        except Exception:
            process_rss = 0
        try:
            status = _MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                total = int(status.ullTotalPhys)
                used = int(status.ullTotalPhys - status.ullAvailPhys)
        except Exception:
            pass
        return process_rss, used, total

else:

    def _sample_system_cpu() -> int | None:
        try:
            with open("/proc/stat", "r", encoding="utf-8") as handle:
                line = handle.readline()
            parts = [int(part) for part in line.split()[1:]]
            # idle + iowait
            idle = parts[3] + (parts[4] if len(parts) > 4 else 0)
            total = sum(parts)
            return max(0, total - idle)
        except Exception:
            return None

    def _sample_os_memory() -> tuple[int, int, int]:
        process_rss = 0
        used = total = 0
        try:
            with open("/proc/self/statm", "r", encoding="utf-8") as handle:
                pages = int(handle.read().split()[1])
            process_rss = pages * os.sysconf("SC_PAGE_SIZE")
        except Exception:
            process_rss = 0
        try:
            info: dict[str, int] = {}
            with open("/proc/meminfo", "r", encoding="utf-8") as handle:
                for line in handle:
                    key, _, rest = line.partition(":")
                    parts = rest.split()
                    if parts:
                        info[key] = int(parts[0]) * 1024
            total = int(info.get("MemTotal", 0))
            available = int(info.get("MemAvailable", info.get("MemFree", 0)))
            used = max(0, total - available)
        except Exception:
            pass
        return process_rss, used, total


class _CpuSampler:
    """Tracks CPU usage deltas between samples."""

    def __init__(self) -> None:
        self._wall = time.perf_counter()
        self._process = time.process_time()
        self._system = _sample_system_cpu()
        self._process_prev = self._process
        self._system_prev = self._system

    def sample(self, now: float | None = None) -> tuple[float | None, float | None]:
        wall = time.perf_counter() if now is None else float(now)
        process = time.process_time()
        elapsed = wall - self._wall
        process_percent: float | None = None
        system_percent: float | None = None
        if elapsed > 1e-6:
            process_delta = process - self._process_prev
            process_percent = max(0.0, (process_delta / elapsed) * 100.0)
            system_current = _sample_system_cpu()
            if system_current is not None and self._system_prev is not None:
                system_delta = system_current - self._system_prev
                # System CPU counters are in processor-time units; normalize
                # against wall time and logical CPU count.
                cpus = max(1, os.cpu_count() or 1)
                denom = elapsed * 1e7 * cpus  # FILETIME 100ns units, or /proc ticks
                if sys.platform != "win32":
                    denom = elapsed * os.sysconf("SC_CLK_TCK") * cpus
                if denom > 0:
                    system_percent = max(0.0, min(100.0, (system_delta / denom) * 100.0))
                self._system_prev = system_current
            self._process_prev = process
            self._wall = wall
        else:
            self._system_prev = _sample_system_cpu() or self._system_prev
        self._system = self._system_prev
        return process_percent, system_percent


# --------------------------------------------------------------------------- #
# Metrics snapshot
# --------------------------------------------------------------------------- #


@dataclass(slots=True)
class PerformanceMetrics:
    # Timing
    fps: float = 0.0
    frame_time_ms: float = 0.0
    frame_avg_ms: float = 0.0
    frame_min_ms: float = 0.0
    frame_max_ms: float = 0.0
    frame_low1_ms: float = 0.0
    frame_count: int = 0

    # CPU
    cpu_percent: float | None = None
    process_cpu_percent: float | None = None

    # Memory
    process_ram_bytes: int = 0
    system_ram_used_bytes: int = 0
    system_ram_total_bytes: int = 0

    # GPU / graphics backend
    gpu_backend: str = ""
    gpu_device: str = ""
    gpu_vendor: str = ""
    gpu_version: str = ""
    gpu_usage_percent: float | None = None

    # Tracked GPU memory (device resource tables)
    vram_bytes: int = 0
    texture_bytes: int = 0
    buffer_bytes: int = 0
    mesh_bytes: int = 0
    texture_count: int = 0
    buffer_count: int = 0
    mesh_count: int = 0

    # Renderer diagnostics
    render_width: int = 0
    render_height: int = 0
    framebuffer_width: int = 0
    framebuffer_height: int = 0
    display_width: int = 0
    display_height: int = 0
    render_scale: float = 1.0
    draw_calls: int = 0
    visible_instances: int = 0
    submitted_instances: int = 0
    batches: int = 0
    active_lights: int = 0
    triangles: int = 0
    frustum_culled: int = 0
    active_shader_variants: int = 0
    frame_passes: int = 0
    shadow_cascades: int = 0
    shadow_memory_bytes: int = 0
    shadow_draw_calls: int = 0
    hiz_mip_count: int = 0
    ssrt_pass_count: int = 0
    ssrt_coarse_tests: int = 0
    ssrt_fine_tests: int = 0
    ssrt_confirmed_hits: int = 0
    volumetric_passes: int = 0
    particle_active_particles: int = 0
    particle_active_emitters: int = 0
    backend_headless: bool = False
    max_texture_size: int = 0
    compute: bool = False
    debug_view: str = "none"


# --------------------------------------------------------------------------- #
# Monitor
# --------------------------------------------------------------------------- #


class PerformanceMonitor:
    """Rolling frame-time statistics plus throttled OS sampling."""

    def __init__(
        self,
        window: int = 180,
        *,
        os_sample_interval: float = 0.25,
    ) -> None:
        self._frames: deque[float] = deque(maxlen=max(1, int(window)))
        self._os_sample_interval = max(0.01, float(os_sample_interval))
        self._cpu = _CpuSampler()
        self._cpu_percent: float | None = None
        self._process_cpu_percent: float | None = None
        self._process_ram_bytes = 0
        self._system_ram_used_bytes = 0
        self._system_ram_total_bytes = 0
        self._last_os_sample = 0.0
        self.frame_count = 0
        self.last_frame_ms = 0.0

    def record_frame(self, dt: float) -> None:
        """Record one frame delta (seconds)."""
        if dt is None:
            return
        dt = float(dt)
        if dt <= 0.0:
            return
        # Guard against absurd hitches from sleeping/suspended processes.
        dt = min(dt, 10.0)
        self.frame_count += 1
        self.last_frame_ms = dt * 1000.0
        self._frames.append(self.last_frame_ms)

    def reset(self) -> None:
        self._frames.clear()
        self.frame_count = 0
        self.last_frame_ms = 0.0

    def _sample_os(self, now: float) -> None:
        if self._last_os_sample > 0.0 and (now - self._last_os_sample) < self._os_sample_interval:
            return
        self._last_os_sample = now
        self._process_cpu_percent, self._cpu_percent = self._cpu.sample(now)
        process_rss, system_used, system_total = _sample_os_memory()
        self._process_ram_bytes = process_rss
        self._system_ram_used_bytes = system_used
        self._system_ram_total_bytes = system_total

    def collect(
        self,
        *,
        graphics: Any = None,
        renderer: Any = None,
        now: float | None = None,
    ) -> PerformanceMetrics:
        """Return a complete performance snapshot."""
        metrics = PerformanceMetrics()
        frame_count = len(self._frames)
        if frame_count:
            samples = list(self._frames)
            metrics.frame_count = self.frame_count
            metrics.frame_time_ms = self.last_frame_ms
            metrics.frame_avg_ms = sum(samples) / frame_count
            metrics.frame_min_ms = min(samples)
            metrics.frame_max_ms = max(samples)
            ordered = sorted(samples)
            low_count = max(1, frame_count // 100)
            metrics.frame_low1_ms = sum(ordered[-low_count:]) / low_count
            if metrics.frame_avg_ms > 0.0:
                metrics.fps = 1000.0 / metrics.frame_avg_ms
        self._sample_os(time.perf_counter() if now is None else float(now))
        metrics.cpu_percent = self._cpu_percent
        metrics.process_cpu_percent = self._process_cpu_percent
        metrics.process_ram_bytes = self._process_ram_bytes
        metrics.system_ram_used_bytes = self._system_ram_used_bytes
        metrics.system_ram_total_bytes = self._system_ram_total_bytes

        if graphics is not None:
            caps = getattr(graphics, "capabilities", None)
            if caps is not None:
                metrics.gpu_backend = str(getattr(caps, "backend", "") or "")
                metrics.backend_headless = bool(getattr(caps, "headless", False))
                metrics.max_texture_size = int(getattr(caps, "max_texture_size", 0) or 0)
                metrics.compute = bool(getattr(caps, "compute", False))
            device = getattr(graphics, "device", None)
            gpu_info = getattr(device, "gpu_info", None)
            if callable(gpu_info):
                try:
                    info = gpu_info() or {}
                    metrics.gpu_device = str(info.get("device", "") or "")
                    metrics.gpu_vendor = str(info.get("vendor", "") or "")
                    metrics.gpu_version = str(info.get("version", "") or "")
                except Exception:
                    pass
            stats = getattr(device, "memory_stats", None)
            if callable(stats):
                try:
                    data = stats() or {}
                    metrics.vram_bytes = int(data.get("total_bytes", 0) or 0)
                    metrics.texture_bytes = int(data.get("texture_bytes", 0) or 0)
                    metrics.buffer_bytes = int(data.get("buffer_bytes", 0) or 0)
                    metrics.mesh_bytes = int(data.get("mesh_bytes", 0) or 0)
                    metrics.texture_count = int(data.get("texture_count", 0) or 0)
                    metrics.buffer_count = int(data.get("buffer_count", 0) or 0)
                    metrics.mesh_count = int(data.get("mesh_count", 0) or 0)
                except Exception:
                    pass
            for attr, name in (
                ("framebuffer_width", "framebuffer_width"),
                ("framebuffer_height", "framebuffer_height"),
                ("render_width", "render_width"),
                ("render_height", "render_height"),
                ("display_width", "display_width"),
                ("display_height", "display_height"),
            ):
                try:
                    setattr(metrics, name, int(getattr(graphics, attr, 0) or 0))
                except Exception:
                    pass

        if renderer is not None:
            diag = getattr(renderer, "diagnostics", None)
            if diag is not None:
                metrics.draw_calls = int(getattr(diag, "draw_calls", 0) or 0)
                metrics.visible_instances = int(getattr(diag, "visible_instances", 0) or 0)
                metrics.submitted_instances = int(getattr(diag, "submitted_instances", 0) or 0)
                metrics.batches = int(getattr(diag, "batches", 0) or 0)
                metrics.active_lights = int(getattr(diag, "active_lights", 0) or 0)
                metrics.triangles = int(getattr(diag, "triangle_count", 0) or 0)
                metrics.frustum_culled = int(getattr(diag, "frustum_culled", 0) or 0)
                metrics.active_shader_variants = int(
                    getattr(diag, "active_shader_variants", 0) or 0
                )
                metrics.frame_passes = int(getattr(diag, "frame_passes", 0) or 0)
                metrics.shadow_cascades = int(getattr(diag, "shadow_cascades", 0) or 0)
                metrics.shadow_memory_bytes = int(
                    getattr(diag, "shadow_memory_bytes", 0) or 0
                )
                metrics.shadow_draw_calls = int(getattr(diag, "shadow_draw_calls", 0) or 0)
                metrics.hiz_mip_count = int(getattr(diag, "hiz_mip_count", 0) or 0)
                metrics.ssrt_pass_count = int(getattr(diag, "ssrt_pass_count", 0) or 0)
                metrics.ssrt_coarse_tests = int(getattr(diag, "ssrt_coarse_tests", 0) or 0)
                metrics.ssrt_fine_tests = int(getattr(diag, "ssrt_fine_tests", 0) or 0)
                metrics.ssrt_confirmed_hits = int(
                    getattr(diag, "ssrt_confirmed_hits", 0) or 0
                )
                metrics.volumetric_passes = int(
                    getattr(diag, "volumetric_density_injection_passes", 0) or 0
                ) + int(getattr(diag, "volumetric_light_injection_passes", 0) or 0) + int(
                    getattr(diag, "volumetric_integration_passes", 0) or 0
                ) + int(getattr(diag, "volumetric_composition_passes", 0) or 0)
                metrics.particle_active_particles = int(
                    getattr(diag, "particle_active_particles", 0) or 0
                )
                metrics.particle_active_emitters = int(
                    getattr(diag, "particle_active_emitters", 0) or 0
                )
                metrics.debug_view = str(getattr(diag, "debug_view", "none") or "none")
            settings = getattr(renderer, "settings", None)
            if settings is not None:
                metrics.draw_calls = metrics.draw_calls or 0
            # Best-effort scale lookup.
            try:
                metrics.render_scale = float(
                    getattr(renderer, "_render_scale", 1.0) or 1.0
                )
            except Exception:
                metrics.render_scale = 1.0
            if metrics.render_width <= 0:
                metrics.render_width = int(getattr(renderer, "_render_width", 0) or 0)
                metrics.render_height = int(getattr(renderer, "_render_height", 0) or 0)
        return metrics


__all__ = [
    "PerformanceMetrics",
    "PerformanceMonitor",
    "format_bytes",
]
