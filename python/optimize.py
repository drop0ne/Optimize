"""Optimize 0.1.0. Dense first-order updates on finite binary64 vectors."""

from math import isfinite, sqrt
from typing import NamedTuple

__version__ = "0.1.0"
MAX_SIZE = 1_048_576
MAX_STEPS = 2**53 - 1
METHODS = ("gd", "sgd", "momentum", "adagrad", "rmsprop", "adam", "adamw")
_FIRST = ("momentum", "adam", "adamw")
_SECOND = ("adagrad", "rmsprop", "adam", "adamw")


class _Config(NamedTuple):
    n: int
    method: str
    lr: float
    beta1: float
    beta2: float
    eps: float
    decay: float
    clip: float


def _scalar(x):
    if type(x) not in (int, float):
        raise TypeError("expected int or float")
    x = float(x)
    if not isfinite(x):
        raise ValueError("nonfinite value")
    return x


def _vector(x, n):
    if type(x) not in (list, tuple):
        raise TypeError("expected list or tuple")
    if len(x) != n:
        raise ValueError("wrong vector length")
    return [_scalar(a) for a in x]


def _clip(g, limit):
    if limit:
        scale = max(map(abs, g))
        if scale:
            ss = 0.0
            for x in g:
                y = x / scale
                ss += y * y
            root = sqrt(ss)
            if scale > limit / root:
                for i, x in enumerate(g):
                    g[i] = (x / scale / root) * limit


class Optimizer:
    """One optimizer per parameter vector. Save the parameters separately."""

    def __init__(self, n, method="adam", lr=0.001, beta1=0.9, beta2=0.999,
                 eps=1e-8, decay=0.0, clip=0.0):
        if type(n) is not int or not 1 <= n <= MAX_SIZE:
            raise ValueError("invalid vector length")
        if type(method) is not str or method not in METHODS:
            raise ValueError("unknown method")
        lr, beta1, beta2, eps, decay, clip = map(
            _scalar, (lr, beta1, beta2, eps, decay, clip))
        if lr <= 0 or eps <= 0 or clip < 0 or not (0 <= beta1 < 1 and 0 <= beta2 < 1):
            raise ValueError("invalid hyperparameters")
        if decay < 0 or lr * decay > 1 or (decay and method != "adamw"):
            raise ValueError("invalid weight decay")
        self._config = _Config(n, method, lr, beta1, beta2, eps, decay, clip)
        self._state = (0, [0.0] * n, [0.0] * n)

    @property
    def steps(self):
        """Number of committed updates."""
        return self._state[0]

    def state_dict(self):
        """Return a detached JSON-compatible snapshot."""
        steps, m, v = self._state
        return dict(self._config._asdict(), version=1, steps=steps,
                    m=m.copy(), v=v.copy())

    @classmethod
    def from_state_dict(cls, state):
        """Validate and copy all fields. No file parsing or I/O."""
        keys = set(_Config._fields) | {"version", "steps", "m", "v"}
        if type(state) is not dict or len(state) != len(keys) or state.keys() != keys:
            raise ValueError("incorrect snapshot fields")
        if type(state["version"]) is not int or state["version"] != 1:
            raise ValueError("unsupported snapshot version")
        t = state["steps"]
        if type(t) is not int or not 0 <= t <= MAX_STEPS:
            raise ValueError("invalid step count")
        opt = cls(**{k: state[k] for k in _Config._fields})
        cfg = opt._config
        m, v = _vector(state["m"], cfg.n), _vector(state["v"], cfg.n)
        if any(x < 0 for x in v):
            raise ValueError("negative second moment")
        if ((not t or cfg.method not in _FIRST) and any(m)) or (
                (not t or cfg.method not in _SECOND) and any(v)):
            raise ValueError("nonzero initial or unused moment")
        opt._state = t, m, v
        return opt

    def step(self, params, gradients):
        """Return new parameters and advance moments only on success."""
        cfg = self._config
        t, old_m, old_v = self._state
        if t >= MAX_STEPS:
            raise OverflowError("step limit")
        result = _vector(params, cfg.n)
        g = _vector(gradients, cfg.n)
        _clip(g, cfg.clip)
        m, v = old_m.copy(), old_v.copy()
        t += 1
        method, b1, b2 = cfg.method, cfg.beta1, cfg.beta2
        adam = method in ("adam", "adamw")
        if adam:
            correction1, correction2 = 1 - b1**t, 1 - b2**t
        shrink = 1 - cfg.lr * cfg.decay
        for i, x in enumerate(g):
            direction = x
            if method == "momentum":
                m[i] = b1 * m[i] + x
                direction = m[i]
            elif method in _SECOND:
                square = x * x
                if method == "adagrad":
                    v[i] += square
                else:
                    v[i] = b2 * v[i] + (1 - b2) * square
                if adam:
                    m[i] = b1 * m[i] + (1 - b1) * x
                    first, second = m[i] / correction1, v[i] / correction2
                else:
                    first, second = x, v[i]
                denom = sqrt(second) + cfg.eps
                if not isfinite(denom):
                    raise OverflowError("second moment overflow")
                direction = first / denom
            result[i] = shrink * result[i] - cfg.lr * direction
            if not isfinite(result[i]):
                raise OverflowError("update overflow")
        self._state = t, m, v
        return result
