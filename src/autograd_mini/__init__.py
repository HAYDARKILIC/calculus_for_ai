"""autograd_mini — minimal from-scratch automatic differentiation.

Built across Weeks 3-4 of the calculus_for_ai masterclass:
    - Dual  : forward-mode autodiff via dual numbers (a + b*eps, eps**2 = 0)
    - Value : reverse-mode autodiff (backpropagation) on a scalar graph

Both are intentionally tiny and dependency-light (NumPy only) so the source
reads like the math. They are *not* meant to compete with PyTorch/JAX; they
exist to demystify what those libraries do.
"""
from .dual import Dual, sin, cos, exp, log, tanh, sqrt
from .value import Value

__all__ = ["Dual", "Value", "sin", "cos", "exp", "log", "tanh", "sqrt"]
__version__ = "0.1.0"
