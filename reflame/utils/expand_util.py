"""Feature blocks ordered by degree, then by input column."""

from numbers import Integral

import numpy as np
from scipy import special

EXPANDS = ("chebyshev", "legendre", "gegenbauer", "laguerre", "hermite", "power", "trigonometric")


def expand(X, name, n_funcs):
    if name not in EXPANDS:
        raise ValueError(f"expand_name must be one of {EXPANDS}")
    if isinstance(n_funcs, bool) or not isinstance(n_funcs, Integral) or not 1 <= n_funcs <= 10:
        raise ValueError("n_funcs must be an integer from 1 to 10")
    result = globals()["expand_" + name](X, n_funcs)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite expansion. Scale X or reduce n_funcs.")
    return result


def _blocks(x, n_funcs, term):
    return np.concatenate([term(k, np.asarray(x)) for k in range(1, n_funcs + 1)], axis=1)


def expand_chebyshev(x, n_funcs=5):
    return _blocks(x, n_funcs, special.eval_chebyt)


def expand_legendre(x, n_funcs=5):
    return _blocks(x, n_funcs, special.eval_legendre)


def expand_gegenbauer(x, n_funcs=5, a=1.0):
    return _blocks(x, n_funcs, lambda k, t: special.eval_gegenbauer(k, a, t))


def expand_laguerre(x, n_funcs=5):
    return _blocks(x, n_funcs, special.eval_laguerre)


def expand_hermite(x, n_funcs=5):
    return _blocks(x, n_funcs, special.eval_hermitenorm)


def expand_power(x, n_funcs=5):
    # Preserve the cumulative basis used in 1.0.
    return np.concatenate(np.cumsum([np.asarray(x) ** k for k in range(1, n_funcs + 1)], axis=0), axis=1)


def expand_trigonometric(x, n_funcs=5, a0=1.0):
    terms = [(np.cos if k % 2 == 0 else np.sin)((k // 2 + 1) * np.asarray(x)) for k in range(n_funcs)]
    return np.concatenate(a0 / 2 + np.cumsum(terms, axis=0), axis=1)
