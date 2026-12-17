"""Double-checks the wrong answers gpt-oss-120b gave when we asked each question more times.

Same idea as check_two_bugs.py, and it doesn't use our checker either.

    python results/models/check_more_bugs.py
"""
import numpy as np

from check_two_bugs import heston, load, two_asset


def merton(sim, steps, n=400_000):
    p = {"mu": 0.1, "sigma": 0.5, "lam": 1.0, "m": -0.1, "delta": 0.2}
    S = sim(np.random.default_rng(1), np.ones((n, 1)), 1.0, steps, p)[-1, :, 0]
    return S.mean(), S.std() / n ** 0.5


def show(title, bad, good, run):
    print(title)
    for steps in (16, 64, 256):
        m, e = run(bad, steps)
        print(f"  {steps:4} steps: {m:.3f} (give or take {2 * e:.3f})")
    print("  after the fix: %.3f" % run(good, 256)[0])


if __name__ == "__main__":
    want = round(float(np.exp(0.1)), 3)
    # Same mistake as before: the variance moves first and the stock then uses the new variance.
    name = "Heston__equation__7.json"
    show(f"Heston, equations, try 7. Average final price should be {want}", load(name),
         load(name, ("        sqrt_v = np.sqrt(v)               # now v is guaranteed >=0\n", "")), heston)
    # The price is built with exp(), but the usual minus half sigma squared is missing, so it grows too fast.
    for i, old, new in ((1, "np.exp((mu - lam * k) * dt)", "np.exp((mu - lam * k - 0.5 * sigma**2) * dt)"),
                        (3, "(mu - lam * k_exp) * dt", "(mu - lam * k_exp - 0.5 * sigma**2) * dt")):
        name = f"Merton__equation__{i}.json"
        show(f"Merton, equations, try {i}. Average final price should be {want}", load(name), load(name, (old, new)), merton)

    # Same mistake as before: the correlation matrix factor is applied the wrong way round.
    for i in (4, 5):
        name = f"TwoAsset__words__{i}.json"
        print(f"Two stocks, words, try {i}. Should be: vol A 0.30, vol B 0.50, correlation 0.60")
        bad, good = load(name), load(name, ("'tni,ij->tnj'", "'tni,ji->tnj'"))
        for steps in (16, 64, 256):
            print(f"  {steps:4} steps: vol A %.3f, vol B %.3f, correlation %.3f" % two_asset(bad, steps))
        print("  after the fix: vol A %.3f, vol B %.3f, correlation %.3f" % two_asset(good, 256))

    # This one mixes up array shapes, so every path gets the same random numbers. With a few hundred paths it
    # runs and looks fine. With a lot of paths it needs a huge amount of memory and crashes.
    p = {"kappa": 1.5, "theta": 0.3, "xi": 0.3}
    print("CIR, words, try 2. Average correlation between the first path and the others should be close to 0")
    for label, sim in (("as written", load("CIR__words__2.json")),
                       ("after the fix", load("CIR__words__2.json", ("np.sqrt(r_pos) * dW", "np.sqrt(r_pos) * dW[:, None]")))):
        r = sim(np.random.default_rng(1), np.full((500, 1), 0.3), 1.0, 2000, p)[:, :, 0]
        print(f"  {label}: %.3f" % np.corrcoef(np.diff(r, axis=0).T)[0, 1:].mean())
