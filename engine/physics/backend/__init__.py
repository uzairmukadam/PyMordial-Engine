"""Physics backends (NC-4A).

The Rapier backend is the default production backend. The pure-Python backend
is retained only as a reference/test implementation and is never selected
silently when Rapier is available.
"""

from engine.physics.backend.rapier import RapierPhysicsBackend
from engine.physics.backend.pure import PurePhysicsBackend

__all__ = ["RapierPhysicsBackend", "PurePhysicsBackend"]
