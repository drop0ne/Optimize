"""Deterministic fixtures, an independent Decimal reference, and a microbenchmark."""
import json
import math
import random
import statistics
import subprocess
import sys
import time
from decimal import Decimal as D, localcontext

from optimize import MAX_SIZE, MAX_STEPS, METHODS, Optimizer

PREFIX = "san" if sys.argv[1:] == ["--sanitize"] else "check"
NATIVE = (f"build/{PREFIX}-c", f"build/{PREFIX}-cpp")


def rejects(exc, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc:
        return
    raise AssertionError("expected rejection")


def failures():
    missing = Optimizer(2).state_dict()
    del missing["v"]
    rejects(ValueError, Optimizer.from_state_dict, missing)
    for n in (0, -1, 1.0, True, MAX_SIZE + 1):
        rejects(ValueError, Optimizer, n)
    rejects(ValueError, Optimizer, 2, "Adam")
    rejects(ValueError, Optimizer, 2, "gd", decay=0.1)
    rejects(ValueError, Optimizer, 2, "adamw", lr=1.0, decay=2)
    for name in ("lr", "eps", "clip", "beta1", "beta2", "decay"):
        bad = [math.inf, -math.inf, math.nan, -0.1, False, "2"]
        if name in ("lr", "eps"):
            bad.append(0)
        if name in ("beta1", "beta2"):
            bad.append(1)
        for value in bad:
            rejects((TypeError, ValueError), Optimizer, 2, "adamw", **{name: value})
    opt = Optimizer(2, "adam")
    p, g = [1.0, 2.0], [0.0, 1.0]
    first = opt.step(p, g)
    assert p == [1, 2] and g == [0, 1] and first != p
    original = opt.state_dict()
    for invalid in ([1], [0, 1, 2], [math.inf, 1], [0, math.nan], [1, True],
                    [1, "2"], [1, 10**500], "00", iter([0, 1])):
        rejects((ValueError, TypeError, OverflowError), opt.step, p, invalid)
        rejects((ValueError, TypeError, OverflowError), opt.step, invalid, g)
    rejects(OverflowError, opt.step, p, [1, 1e308])
    assert opt.state_dict() == original and p == [1, 2]
    for change in (dict(v=[-1, 0]), dict(v=[math.inf, 0]), dict(m=[1, math.nan]),
                   dict(m=[1]), dict(steps=0), dict(steps=-1), dict(steps=True),
                   dict(steps=MAX_STEPS + 1), dict(method="gd"), dict(version=2),
                   dict(version=True), dict(extra=1), dict(lr=0), dict(n=1)):
        rejects(ValueError, Optimizer.from_state_dict, {**original, **change})
    full = Optimizer.from_state_dict({**original, "steps": MAX_STEPS})
    rejects(OverflowError, full.step, p, g)
    assert full.steps == MAX_STEPS
    clone = Optimizer.from_state_dict(original)
    original["m"][1] = 100
    assert opt.state_dict() == clone.state_dict() != original
    assert opt.step(p, g) == clone.step(tuple(p), tuple(g))
    gd = Optimizer(2, "gd", 2)
    rejects(OverflowError, gd.step, p, [1, 1e308])
    assert gd.steps == 0
    assert gd.step(p, p) == [-1, -2]


def numeric_fields(config):
    return [config[k] for k in ("lr", "beta1", "beta2", "eps", "decay", "clip")]


def reference(config, initial, gradients):
    # Direct norm, unscaled decimal arithmetic. Compute the Adam denominator
    # from sqrt(v) / sqrt(1 - beta2**t), independent of binary64 code order.
    lr, b1, b2, eps, decay, clip = map(D, numeric_fields(config))
    method = config["method"]
    p = list(map(D, initial))
    m, v = [D(0)] * len(p), [D(0)] * len(p)
    for t, batch in enumerate(gradients, 1):
        g = list(map(D, batch))
        norm = sum(x * x for x in g).sqrt()
        if clip and norm > clip:
            g = [x * clip / norm for x in g]
        for i, x in enumerate(g):
            if method == "momentum":
                m[i] = b1 * m[i] + x
                d = m[i]
            elif method == "adagrad":
                v[i] += x * x
                d = x / (eps + v[i].sqrt())
            elif method == "rmsprop":
                v[i] += (1 - b2) * (x * x - v[i])
                d = x / (eps + v[i].sqrt())
            elif method in ("adam", "adamw"):
                m[i] += (1 - b1) * (x - m[i])
                v[i] += (1 - b2) * (x * x - v[i])
                d = (m[i] / (1 - b1**t)) / (eps + v[i].sqrt() / (1 - b2**t).sqrt())
            else:
                d = x
            p[i] -= lr * (d + decay * p[i])
        yield [t] + list(map(float, p + m + v))


def fixtures():
    rng = random.Random(8821)
    for method in METHODS:
        decay = 0.125 if method == "adamw" else 0.0
        yield (Optimizer(2, method, 0.25, 0.5, 0.75, 0.5, decay), [2, 1],
               [[3, -4], [0, 0], [-6, 2]])
        yield (Optimizer(1, method, 0.125, 0.0, 0.0, 0.25, decay, 0.5), [3],
               [[0], [1], [0.125], [0.5], [-1], [0]])
        huge = sys.float_info.max
        yield (Optimizer(2, method, 0.2, decay=decay, clip=2), [0, 0],
               [[huge, -huge], [0, 0], [0, -huge], [0.25, 0.5]])
        for clip in (0.0, 1.0):
            yield (Optimizer(7, method, 0.025, 0.8125, 0.875, 1e-6, decay, clip),
                   [rng.uniform(-2, 2) for _ in range(7)],
                   [[rng.uniform(-8, 8) for _ in range(7)] for _ in range(32)])
    # No explicit gradients means each language computes them from local parameters.
    for method, rate in zip(METHODS, (0.2, 0.2, 0.1, 1, 0.05, 0.12, 0.12)):
        yield Optimizer(2, method, rate, 0.8, 0.99, 0.1), [4, -2], []
    yield Optimizer(3, "sgd", 0.3), [4, -2, -3], []


def solve(opt, p):
    seed = 19
    sgd = opt.state_dict()["method"] == "sgd"
    for k in range(800):
        if len(p) == 3:
            grad = [0.0] * 3
            for _ in range(2):
                seed = (seed * 73 + 19) % 997
                x = seed % 3 - 1
                residual = p[0] * x * x + p[1] * x + p[2] - (2 * x * x - x + 3)
                for i, feature in enumerate((x * x, x, 1)):
                    grad[i] += 0.5 * residual * feature
        else:
            scale = (1.5 if k % 2 else 0.5) if sgd else 1
            grad = [scale * (p[0] - 1), scale * 2 * (p[1] + 1)]
        p = opt.step(p, grad)
        if k == 399:
            opt = Optimizer.from_state_dict(json.loads(json.dumps(opt.state_dict())))
    return p, opt.state_dict()


def compare(name, actual, expected):
    assert len(actual) == len(expected) and actual[0] == expected[0]
    for i, (got, want) in enumerate(zip(actual[1:], expected[1:])):
        assert math.isclose(got, want, rel_tol=3e-12, abs_tol=3e-12), (name, i, got, want)


def verify():
    failures()
    cases = list(fixtures())
    lines = []
    for opt, p, gradients in cases:
        cfg = opt.state_dict()
        row = [METHODS.index(cfg["method"]), len(p), len(gradients)] + numeric_fields(cfg)
        lines.append(" ".join(map(str, row + p)))
        lines.extend(" ".join(map(str, g)) for g in gradients)
    native = {}
    for path in NATIVE:
        output = subprocess.check_output([path], input="\n".join(lines) + "\n", text=True)
        native[path] = iter(output.splitlines())
    checks = 0
    for opt, p, gradients in cases:
        cfg = opt.state_dict()
        if gradients:
            with localcontext() as ctx:
                ctx.prec = 80
                expected = list(reference(cfg, p, gradients))
        else:
            p, state = solve(opt, p)
            truth = [1, -1] if len(p) == 2 else [2, -1, 3]
            expected = [[800] + truth + state["m"] + state["v"]]
        for k, target in enumerate(expected, 1):
            if gradients:
                p = opt.step(p, gradients[k - 1])
                state = opt.state_dict()
                if k == len(gradients) // 2:
                    opt = Optimizer.from_state_dict(json.loads(json.dumps(state, allow_nan=False)))
            py = [state["steps"]] + p + state["m"] + state["v"]
            compare("Python", py, target)
            for path, rows in native.items():
                actual = list(map(float, next(rows).split()))
                compare(path, actual, target)
                compare(path, actual, py)
            checks += 3 * (len(target) - 1)
    assert all(next(rows, None) is None for rows in native.values())
    print(f"PASS {len(cases)} trials, {checks} parameter/moment comparisons against targets, "
          "7 quadratic solves and 1 sampled regression per language, replay and failure checks")


def bench():
    answers = []
    for command in (*NATIVE, "Python"):
        elapsed = []
        for _ in range(3):
            start = time.perf_counter()
            if command == "Python":
                opt = Optimizer(512, "adamw", decay=0.01, clip=2)
                p = [0.0] * 512
                g = [float(i % 11 - 5) for i in range(512)]
                for _ in range(4096):
                    p = opt.step(p, g)
                sample = p[0]
            else:
                sample = float(subprocess.check_output([command, "--bench"]))
            elapsed.append(time.perf_counter() - start)
            answers.append(sample)
        print(f"{command} {4096 / statistics.median(elapsed):,.0f} steps/s, median of 3, "
              "4096 AdamW steps x 512, global clip 2")
    assert all(math.isclose(x, answers[0], rel_tol=3e-12) for x in answers)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("tests require Python assertions")
    if sys.argv[1:] == ["--bench"]:
        bench()
    else:
        verify()
