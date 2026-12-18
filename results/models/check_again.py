"""Checks every answer from the two big models a second way, without our checker.

We wrote a plain simulator for each model below. For each answer we compare the average, the spread and
(for two variables) the correlation after one year. This is a rougher test than our checker, but it shares
no code with it, so if the two agree we can trust the grades more.

It runs code written by AI models, so use a container or a throwaway machine.

    python results/models/check_again.py
"""
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).parent
N, STEPS, TOLERANCE = 200_000, 100, 0.04
CASES = {  # starting point and parameters
    "GBM": ([1.0], {"mu": 0.1, "sigma": 0.4}),
    "OU": ([1.0], {"kappa": 1.5, "theta": 0.3, "sigma": 0.4}),
    "CIR": ([0.5], {"kappa": 1.5, "theta": 0.3, "xi": 0.3}),
    "Heston": ([1.0, 0.25], {"mu": 0.1, "kappa": 1.5, "theta": 0.3, "xi": 0.3, "rho": -0.7}),
    "Merton": ([1.0], {"mu": 0.1, "sigma": 0.3, "lam": 1.0, "m": -0.1, "delta": 0.2}),
    "TwoAsset": ([1.0, 1.0], {"mu": 0.1, "s1": 0.3, "s2": 0.5, "rho": 0.6}),
    "CEV": ([1.5], {"mu": 0.1, "sigma": 0.3, "beta": 0.7}),
    "VasicekJump": ([1.0], {"kappa": 1.5, "theta": 0.3, "sigma": 0.3, "lam": 1.0, "m": 0.2, "delta": 0.2}),
}


def ours(task, rng, steps=400):
    """Our own answer. One small step at a time, as plainly as we can write it."""
    start, p = CASES[task]
    x, dt = np.tile(start, (N, 1)).T.copy(), 1 / steps
    for _ in range(steps):
        a, b = rng.standard_normal((2, N)) * dt ** 0.5
        jumps = rng.random(N) < p.get("lam", 0) * dt
        jump = np.where(jumps, rng.normal(p.get("m", 0), p.get("delta", 0), N), 0)
        if task == "GBM":
            x = x + p["mu"] * x * dt + p["sigma"] * x * a
        elif task == "CEV":
            x = x + p["mu"] * x * dt + p["sigma"] * np.maximum(x, 0) ** p["beta"] * a
        elif task in ("OU", "VasicekJump"):
            x = x + p["kappa"] * (p["theta"] - x) * dt + p["sigma"] * a + jump
        elif task == "CIR":
            x = np.maximum(x + p["kappa"] * (p["theta"] - x) * dt + p["xi"] * np.sqrt(x) * a, 0)
        elif task == "Merton":
            k = np.exp(p["m"] + p["delta"] ** 2 / 2) - 1
            x = x + x * ((p["mu"] - p["lam"] * k) * dt + p["sigma"] * a + np.exp(jump) - 1)
        else:
            other = p["rho"] * a + (1 - p["rho"] ** 2) ** 0.5 * b
            if task == "TwoAsset":
                x = x * (1 + p["mu"] * dt + np.array([p["s1"] * a, p["s2"] * other]))
            else:
                s, v = x
                x = np.array([s * (1 + p["mu"] * dt + np.sqrt(v) * a),
                              np.maximum(v + p["kappa"] * (p["theta"] - v) * dt + p["xi"] * np.sqrt(v) * other, 0)])
    return summary(x.T)


def summary(x):
    c = [np.corrcoef(x.T)[0, 1]] if x.shape[1] == 2 else []
    return np.array([*x.mean(0), *x.std(0), *c])


def theirs(answer, task):
    start, p = CASES[task]
    space = {}
    exec(answer.split("```python\n")[1].rsplit("\n```", 1)[0], space)
    with np.errstate(all="ignore"):
        paths = space["simulate"](np.random.default_rng(2), np.tile(start, (N, 1)), 1.0, STEPS, dict(p))
        return summary(paths[-1])


if __name__ == "__main__":
    want = {task: ours(task, np.random.default_rng(1)) for task in CASES}
    for folder in ("gpt-oss-120b", "qwen3.8-27b"):
        agree = checked = 0
        for row in json.loads((HERE / folder / "grades.json").read_text()):
            if row["result"] == "broken":  # it crashed, so there are no numbers to compare
                continue
            name = f"{row['task']}__{row['style']}__{row['sample']}"
            if row["why"] == "every path is identical" and folder == "gpt-oss-120b":
                print(f"{folder} {name}: skipped, it needs too much memory here. See check_more_bugs.py")
                continue
            got = theirs(json.loads((HERE / folder / "answers" / f"{name}.json").read_text(encoding="utf-8"))["answer"], row["task"])
            off = np.abs(got - want[row["task"]]) / np.abs(want[row["task"]])
            looks_right = bool(np.all(off < TOLERANCE))
            checked += 1
            agree += looks_right == (row["result"] == "right")
            if not looks_right or row["result"] != "right":
                note = "" if looks_right == (row["result"] == "right") else "   <-- doesn't match the grade"
                print(f"{folder} {name}: graded {row['result']}, off by up to {100 * np.nanmax(off):.3g}%{note}", flush=True)
        print(f"{folder}: both checks agree on {agree} of {checked} answers\n", flush=True)
