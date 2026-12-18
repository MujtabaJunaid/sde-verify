"""Double-checks the two silent bugs we found in gpt-oss-120b's answers, without using our checker.

For each one we run the model's own code with smaller and smaller time steps. A normal rounding error
would shrink. These don't. Then we make a tiny fix and the error goes away.

    python results/models/check_two_bugs.py
"""
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).parent


def load(name, *edits, folder="gpt-oss-120b"):
    code = json.loads((HERE / folder / "answers" / name).read_text(encoding="utf-8"))["answer"].split("```python\n")[1].rsplit("\n```", 1)[0]
    for old, new in edits:
        assert code.count(old) == 1
        code = code.replace(old, new)
    space = {}
    exec(code, space)
    return space["simulate"]


def heston(sim, steps, n=400_000):
    p = {"mu": 0.1, "kappa": 1.5, "theta": 0.3, "xi": 0.3, "rho": -0.7}
    S = sim(np.random.default_rng(1), np.tile([1.0, 0.25], (n, 1)), 1.0, steps, p)[-1, :, 0]
    return S.mean(), S.std() / n ** 0.5


def two_asset(sim, steps, n=200_000):
    p = {"mu": 0.1, "s1": 0.3, "s2": 0.5, "rho": 0.6}
    r = np.diff(np.log(sim(np.random.default_rng(1), np.ones((n, 2)), 1.0, steps, p)), axis=0).sum(0)
    return r[:, 0].std(), r[:, 1].std(), np.corrcoef(r.T)[0, 1]


if __name__ == "__main__":
    print("Heston, asked in words. Average final price should be", round(float(np.exp(0.1)), 3))
    bad = load("Heston__words__0.json")
    # The answer updates the variance first, then uses the NEW variance to move the stock. Because the two
    # are correlated, that quietly changes the stock's growth rate. The fix is to use the old variance.
    good = load("Heston__words__0.json", ("        # variance (full‑truncation Euler)\n", "        v_old = v.copy()\n"),
                ("np.sqrt(v) * S * dW1", "np.sqrt(v_old) * S * dW1"))
    for steps in (16, 64, 256):
        m, e = heston(bad, steps)
        print(f"  {steps:4} steps: {m:.3f} (give or take {2 * e:.3f})")
    print("  after the fix: %.3f" % heston(good, 256)[0])
    print("Two stocks, asked with equations. Should be: vol A 0.30, vol B 0.50, correlation 0.60")
    bad = load("TwoAsset__equation__0.json")
    # The answer multiplies by the correlation matrix factor the wrong way round.
    good = load("TwoAsset__equation__0.json", ("...i,ij->...j", "...i,ji->...j"))
    for steps in (16, 64, 256):
        print(f"  {steps:4} steps: vol A %.3f, vol B %.3f, correlation %.3f" % two_asset(bad, steps))
    print("  after the fix: vol A %.3f, vol B %.3f, correlation %.3f" % two_asset(good, 256))
