"""Standard PyMordial distribution bootstrap."""

from providers.bootstrap import install_standard_providers

install_standard_providers()

from engine import *  # noqa: F403
