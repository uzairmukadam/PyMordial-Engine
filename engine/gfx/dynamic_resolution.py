"""Core Dynamic Resolution Controller for PyMordial Engine.

Separates OUTPUT RESOLUTION from INTERNAL RENDER RESOLUTION. Internal
resolution adapts within bounded limits based on measured renderer timing while
output resolution remains stable.

Built on top of the Core temporal upscaling contract (motion vectors, depth,
history, jitter, disocclusion).

Requirements:
- explicit enable/disable
- fixed-resolution mode remains supported
- min scale / max scale
- target GPU/frame time
- smoothing / hysteresis to prevent rapid oscillation
- safe resource transitions
- temporal history validity handling
- compatible with temporal upscaling
- stable fixed-resolution mode

Python performs coarse measurement and scale computation only. Heavy rendering
work remains GPU-side. No per-frame Python callbacks on hot paths.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "DynamicResolutionController",
    "DynamicResolutionConfig",
]


@dataclass(slots=True)
class DynamicResolutionConfig:
    """Configuration for dynamic resolution."""

    enabled: bool = False
    """Whether dynamic resolution is active."""

    min_scale: float = 0.5
    """Minimum internal render scale (fraction of output resolution)."""

    max_scale: float = 1.0
    """Maximum internal render scale (fraction of output resolution)."""

    target_frame_time_ms: float = 16.67
    """Target frame time in milliseconds (60 Hz default)."""

    target_gpu_time_ms: float | None = None
    """Target GPU time in milliseconds. If None, uses CPU frame time."""

    scale_step: float = 0.1
    """Amount to adjust scale per frame when outside hysteresis band."""

    hysteresis: float = 0.05
    """Hysteresis band around target time to prevent rapid oscillation."""

    smooth_frames: int = 4
    """Number of frames to average timing over before adjusting scale."""

    min_frames_between_changes: int = 2
    """Minimum frames between scale changes to prevent thrashing."""


class DynamicResolutionController:
    """Controls internal render resolution based on measured timing.

    The controller measures frame/GPU time and adjusts the internal render
    scale within [min_scale, max_scale]. Output resolution stays stable.
    Temporal upscaling reconstructs the internal resolution to output.

    Usage::

        controller = DynamicResolutionController(
            output_width=1920, output_height=1080,
            config=DynamicResolutionConfig(enabled=True, target_frame_time_ms=16.67),
        )
        # Each frame:
        scale = controller.update(frame_time_ms, gpu_time_ms)
        internal_w = int(output_width * scale)
        internal_h = int(output_height * scale)
    """

    def __init__(
        self,
        output_width: int,
        output_height: int,
        config: DynamicResolutionConfig | None = None,
    ) -> None:
        self.output_width = output_width
        self.output_height = output_height
        self.config = config if config is not None else DynamicResolutionConfig()

        self._scale: float = 1.0
        self._frame_times: list[float] = []
        self._gpu_times: list[float] = []
        self._frames_since_change: int = 0
        self._last_scale_change_frame: int = -1000
        self._frame_index: int = 0

    @property
    def scale(self) -> float:
        """Current internal render scale (fraction of output resolution)."""
        return self._scale

    @property
    def internal_width(self) -> int:
        """Current internal render width."""
        return max(1, int(self.output_width * self._scale))

    @property
    def internal_height(self) -> int:
        """Current internal render height."""
        return max(1, int(self.output_height * self._scale))

    @property
    def is_enabled(self) -> bool:
        """Whether dynamic resolution is active."""
        return self.config.enabled

    def set_output_resolution(self, width: int, height: int) -> None:
        """Updates output resolution. Resets scale to 1.0 and invalidates history."""
        self.output_width = width
        self.output_height = height
        self._scale = 1.0
        self._frame_times.clear()
        self._gpu_times.clear()
        self._frames_since_change = 0

    def set_enabled(self, enabled: bool) -> None:
        """Enables or disables dynamic resolution."""
        self.config.enabled = enabled
        if not enabled:
            self._scale = 1.0
            self._frame_times.clear()
            self._gpu_times.clear()

    def update(
        self,
        frame_time_ms: float,
        gpu_time_ms: float | None = None,
    ) -> float:
        """Updates the controller with measured timing and returns the new scale.

        Args:
            frame_time_ms: CPU frame time in milliseconds.
            gpu_time_ms: GPU frame time in milliseconds, or None to use CPU time.

        Returns:
            The new internal render scale.
        """
        if not self.config.enabled:
            self._scale = 1.0
            self._frames_since_change += 1
            return self._scale

        self._frame_index += 1
        self._frames_since_change += 1

        # Record timing
        measure_time = gpu_time_ms if gpu_time_ms is not None else frame_time_ms
        self._frame_times.append(frame_time_ms)
        self._gpu_times.append(measure_time)

        # Keep only the smoothing window
        if len(self._frame_times) > self.config.smooth_frames:
            self._frame_times.pop(0)
        if len(self._gpu_times) > self.config.smooth_frames:
            self._gpu_times.pop(0)

        # Not enough samples yet
        if len(self._frame_times) < self.config.smooth_frames:
            return self._scale

        # Minimum frames between changes
        if self._frames_since_change < self.config.min_frames_between_changes:
            return self._scale

        avg_time = statistics_mean(self._gpu_times)
        target = self.config.target_frame_time_ms
        low = target * (1.0 - self.config.hysteresis)
        high = target * (1.0 + self.config.hysteresis)

        new_scale = self._scale
        if avg_time > high:
            # Frame too slow: reduce scale
            new_scale = max(self.config.min_scale, self._scale - self.config.scale_step)
        elif avg_time < low:
            # Frame fast enough: increase scale
            new_scale = min(self.config.max_scale, self._scale + self.config.scale_step)

        # Clamp
        new_scale = max(self.config.min_scale, min(self.config.max_scale, new_scale))

        if abs(new_scale - self._scale) > 1e-6:
            self._scale = new_scale
            self._frames_since_change = 0
            self._last_scale_change_frame = self._frame_index

        return self._scale

    def reset(self) -> None:
        """Resets the controller state (scale, timing history)."""
        self._scale = 1.0
        self._frame_times.clear()
        self._gpu_times.clear()
        self._frames_since_change = 0


def statistics_mean(values: list[float]) -> float:
    """Returns the mean of a list of floats."""
    if not values:
        return 0.0
    return sum(values) / len(values)
