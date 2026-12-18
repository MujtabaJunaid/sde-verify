"""Double-checks the wrong answers qwen3.8-27b gave, without using our checker.

Each one is run next to a fixed version. The fix is one small change, shown below.

    python results/models/check_qwen_bugs.py
"""
import numpy as np

import check_two_bugs as old
from check_more_bugs import merton


def load(name, *fix):
    return old.load(name, *fix, folder="qwen3.8-27b")


def wobble(sim, steps, n=200_000):
    """How much the final price spreads out around its average after a year."""
    p = {"mu": 0.1, "kappa": 1.5, "theta": 0.09, "xi": 0.3, "rho": -0.6}
    S = sim(np.random.default_rng(1), np.tile([1.0, 0.09], (n, 1)), 1.0, steps, p)[-1, :, 0]
    return S.std()


def show(title, name, fix, run):
    print(title)
    bad, good = load(name), load(name, fix)
    for steps in (16, 64, 256):
        print(f"  {steps:4} steps: {run(bad, steps)}   fixed: {run(good, steps)}")


if __name__ == "__main__":
    # The noise is never scaled by the size of the time step, so more steps means more noise.
    show("Heston, words, try 0. Spread of the final price. It shouldn't depend on the number of steps",
         "Heston__words__0.json",
         ("        dW_S = Z1\n        dW_v = rho * Z1 + sqrt_one_minus_rho_sq * Z2\n",
          "        dW_S = np.sqrt(dt) * Z1\n        dW_v = np.sqrt(dt) * (rho * Z1 + sqrt_one_minus_rho_sq * Z2)\n"),
         lambda s, k: "%.3g" % wobble(s, k))
    # The stock's noise uses mu where the square root of v should be, and the growth is missing.
    show("Heston, words, try 1. Spread of the final price", "Heston__words__1.json",
         ("dS = mu * S * np.sqrt(dt) * dS_noise", "dS = mu * S * dt + np.sqrt(v_safe) * S * np.sqrt(dt) * dS_noise"),
         lambda s, k: "%.3g" % wobble(s, k))
    # It mixes up the growth of the price with the growth of its logarithm.
    show("Merton, words, try 1. Average final price should be %.3f" % np.exp(0.1), "Merton__words__1.json",
         ("\n    drift_log = mu + 0.5 * sigma**2 - lam * (m - 0.5 * delta**2)",
          "\n    drift_log = mu - 0.5 * sigma**2 - lam * (np.exp(m + 0.5 * delta**2) - 1)"),
         lambda s, k: "%.3f" % merton(s, k)[0])
    # The volatility is already inside the correlated noise, and then it's multiplied in again.
    show("Two stocks, words, try 0. Should be: vol A 0.30, vol B 0.50, correlation 0.60", "TwoAsset__words__0.json",
         ("L = np.linalg.cholesky(cov)", "L = np.linalg.cholesky(corr)"),
         lambda s, k: "vol A %.2f, vol B %.2f, correlation %.2f" % old.two_asset(s, k))
