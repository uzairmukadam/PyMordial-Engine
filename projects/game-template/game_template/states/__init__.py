"""Game states for the template."""

from game_template.states.base import GameState
from game_template.states.gameplay import GameplayState
from game_template.states.main_menu import MainMenuState

__all__ = ["GameState", "GameplayState", "MainMenuState"]
