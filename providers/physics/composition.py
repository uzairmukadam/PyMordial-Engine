"""Explicit default composition for the bundled Physics provider."""


def create_default_physics_device():
    from providers.physics.rapier.device import RapierPhysicsBackend

    return RapierPhysicsBackend()


def create_reference_physics_device():
    from providers.physics.reference.device import PurePhysicsBackend

    return PurePhysicsBackend()
