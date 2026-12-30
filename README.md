# Optimize 0.1.0

**Copyright © 2026 Jacob Dougherty. All rights reserved.**

This code is public for researchers and testers. For licensing and permissions,
contact [drop0ne@outlook.com](mailto:drop0ne@outlook.com). I’m open to fair,
good-faith proposals. [Read the full notice](LICENSE).

Run dense first-order optimization on a CPU with one standalone file. Pick
`c/optimize.h` for C11, `cpp/optimize.hpp` for C++17 or `python/optimize.py`
for Python 3.9+. Each implementation uses its language's standard library and
runs offline. Link C with `-lm` where required.

The caller computes a gradient at the current parameters. The optimizer takes
one step and keeps the history for that vector. Supply the full gradient for
gradient descent or a sampled minibatch gradient for SGD. The caller controls
sampling, averaging, parameter order and stopping. There is no built-in random
source, differentiation engine or file access.

## A first run

Fit the minimum of half the squared distance to (1, −1) with momentum.

~~~python
from optimize import Optimizer

p = [4.0, -2.0]
opt = Optimizer(2, "momentum", lr=0.2, beta1=0.5)
for _ in range(60):
    p = opt.step(p, [p[0] - 1, p[1] + 1])

record = {"params": p, "optimizer": opt.state_dict()}
resumed = Optimizer.from_state_dict(record["optimizer"])
assert resumed.steps == 60 and abs(p[0] - 1) < 1e-7
~~~

Run the three complete versions in `examples/` from the project root.

~~~sh
make normal
make sanitize
make -j2 test
make bench
make clean
~~~

`normal` compiles and runs the examples and the ordinary test suite. `sanitize`
runs the numerical and failure suite with AddressSanitizer and
UndefinedBehaviorSanitizer on the native drivers. `test` includes both.
Use GNU Make, GCC/G++ and Python on Linux for the full suite. Native test
drivers and executables go into `build/`. Portable library use requires none of
the other implementations or test tools.

## API

| Operation | C11 | C++17 in namespace optimize | Python |
| --- | --- | --- | --- |
| Select settings | `opt_config c = opt_defaults(); c.method = OPT_ADAM;` | `Config c; c.method = Method::adam;` | constructor arguments |
| Start | `opt_state *s = NULL; opt_create(&s,n,c)` | `Optimizer opt(n, c);` | `opt = Optimizer(n, method="adam")` |
| Update | `opt_step(s,n,p,g,out)` | `p = opt.step(p,g);` | `p = opt.step(p,g)` |
| Save history | `opt_export(s,n,&c,&t,m,v)` | `State snap = opt.state();` | `snap = opt.state_dict()` |
| Restore | `opt_restore(&s,n,c,t,m,v)` | `Optimizer resumed(snap);` | `Optimizer.from_state_dict(snap)` |
| Release | `opt_destroy(s)` | automatic | automatic |

- **C** uses status returns. Check for `OPT_OK` on every call that returns a
  status. Errors are `OPT_INVALID` for bad arguments, `OPT_LIMIT` for exceeded
  bounds, `OPT_NOMEM` on allocation failure and `OPT_RANGE` for nonfinite
  arithmetic. Create and restore require the address of a null pointer. Keep
  state private and free it once. Each array must contain n doubles. Use
  disjoint spans except that the step output may equal the parameter input.
  Export requires disjoint destinations and a `uint64_t` count. C cannot
  verify pointer provenance, storage lengths or use after free.
- **C++** uses `std::vector<double>` and returns a new vector. Inspect the
  count with `opt.steps()`. Invalid inputs raise `std::invalid_argument` or
  `std::length_error`. Counter or arithmetic overflow raises
  `std::overflow_error`. Allocation failures propagate as `std::bad_alloc`.
- **Python** accepts plain lists or tuples of finite built-in integers and
  floats. Booleans are excluded. The result is a new list of floats. Read
  `opt.steps`. Errors use TypeError, ValueError, OverflowError and MemoryError.
  Snapshots are ordinary dictionaries compatible with JSON. Save and parse
  them in the caller with suitable size limits.

Save the parameters, optimizer history, data position and any sampling state
at the same boundary for a reproducible restart. A snapshot copies the
configuration, count and both moments. In C keep n alongside them. In C++ the
two vector lengths supply n. Python stores n plus `version=1`. Restore validates
shapes, finite values, initial and unused zeros and nonnegative second moments.
Those checks cannot establish the origin of a snapshot or prove that the
provided parameters belong to it. Avoid concurrent mutation of any optimizer
or input. See [SPEC.md](SPEC.md) for the numerical contract.

## Verification and measurements

On Linux x86-64, GCC/G++ 14.2 and Python 3.12, the ordinary and sanitized
suites each passed 43 trials and 29,637 scalar parameter and moment checks
against targets across the three languages. Fixed and seeded gradient
trajectories use a separate 80-digit Decimal reference. Seven quadratic
solves and one polynomial fit with two observations sampled per step check
known minimizers in each language. Terminal moments for these solves use
Python as the cross-language reference. Each suite also compares native
results directly to Python, verifies step counts, restores halfway through
runs and checks rejection of invalid inputs and failed updates. Absolute
and relative tolerances are 3e−12 on these fixtures. They provide no general
accuracy guarantee. Sanitizer runs disable leak checking.

The native test drivers read bounded whitespace-separated test data prepared
by `tests/check.py`. A trial header contains a zero-based method index in the
order in SPEC.md, n, number of steps, lr, beta1, beta2, eps, decay and clip.
Initial parameters and gradient rows follow. Zero steps selects the built-in
800-step solve. Output rows contain step count, parameters, m and v. Only
the last row is emitted for the solves. These drivers expect trusted fixtures.

A local `make bench` run at native `-O2` measured 102,102 C, 93,205 C++ and
1,642 Python updates per second. These are medians of three wall-clock runs of
4,096 AdamW steps on 512 coordinates with clipping at 2. Each native run
includes process startup. Python runs inside the harness. The measurements
depend on host load, allocation patterns and compiler settings.

## Version history

**0.1.0 · 2026-12-30** — Initial seven methods, global norm clipping,
transactional updates, restartable moment history and three-language fixtures.
