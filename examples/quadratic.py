"""Run from the project root with PYTHONPATH=python python3 examples/quadratic.py."""
import json

from optimize import Optimizer

x = [4.0, -2.0]
optimizer = Optimizer(2, "momentum", lr=0.2, beta1=0.5)
for _ in range(60):
    x = optimizer.step(x, [x[0] - 1, x[1] + 1])
saved = json.dumps({"params": x, "optimizer": optimizer.state_dict()}, allow_nan=False)
checkpoint = json.loads(saved)
resumed = Optimizer.from_state_dict(checkpoint["optimizer"])
assert resumed.steps == 60 and max(abs(x[0] - 1), abs(x[1] + 1)) < 1e-7
print("Python", resumed.steps, checkpoint["params"])
