"""Physics-informed networks for Schrodinger eigenvalue problems."""

from .tise import MLP, TISEPINN, second_derivative

__all__ = ["MLP", "TISEPINN", "second_derivative"]
