"""Pick the array library of the inputs, so the same physics runs in JAX, PyTorch or NumPy."""

import numpy as np


def ns(x):
    root = type(x).__module__.split(".")[0]
    if root == "torch":
        import torch
        return torch
    if root == "numpy":
        return np
    try:
        import jax.numpy as jnp        # JAX arrays, tracers, and plain Python numbers
        return jnp
    except ImportError:                # JAX is optional when only PyTorch / NumPy are used
        return np
