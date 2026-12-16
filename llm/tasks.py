"""The questions we ask each model.

Every finance model is asked for in two ways: once with the equations, once in plain words. Both
say exactly the same thing, so any difference in the score comes from how the question was put.
"""

RULES = """Write one Python function using NumPy:

def simulate(rng, x0, T, steps, params):

- rng is a numpy.random.Generator. Use it for all random numbers.
- x0 is an array of shape (n, {d}): n independent paths, {d} state variable(s), in this order: {state}.
- T is the total time in years. Split it into `steps` equal time steps (steps can be 1).
- params is a dict with these keys: {params}.
- Return an array of shape (steps + 1, n, {d}) holding every path at every time, starting with x0.
- Use vectorised NumPy across paths. Do not loop over paths.
- Any standard scheme is fine, as long as it converges to the right model as steps grows.

Reply with only the code, in one Python code block."""

# name: (state, params, equations, plain words)
TASKS = {
    "GBM": ("S", "mu, sigma",
            "dS = mu S dt + sigma S dW",
            "A stock price S. Its expected growth rate is mu per year and its volatility is sigma per year, "
            "both proportional to the current price. The average of S after time t must be S0 * exp(mu * t)."),
    "OU": ("x", "kappa, theta, sigma",
           "dx = kappa (theta - x) dt + sigma dW",
           "A quantity x that gets pulled back towards its long-run level theta at speed kappa, "
           "with constant random noise of volatility sigma that does not depend on x."),
    "CIR": ("r", "kappa, theta, xi",
            "dr = kappa (theta - r) dt + xi sqrt(r) dW",
            "An interest rate r that gets pulled back towards theta at speed kappa. Its random noise has size xi "
            "times the square root of the current rate. The rate should not cause errors if it touches zero."),
    "Heston": ("S, v", "mu, kappa, theta, xi, rho",
               "dS = mu S dt + sqrt(v) S dW1,  dv = kappa (theta - v) dt + xi sqrt(v) dW2,  corr(dW1, dW2) = rho",
               "A stock price S with expected growth rate mu and a random variance v. The stock's volatility is the square "
               "root of v. The variance gets pulled back towards theta at speed kappa, and its own noise has size xi times "
               "the square root of v. The noise driving the stock and the noise driving the variance have correlation rho."),
    "Merton": ("S", "mu, sigma, lam, m, delta",
               "dS/S = (mu - lam * k) dt + sigma dW + (exp(Z) - 1) dN,  N is Poisson with intensity lam per year, "
               "Z is Normal with mean m and standard deviation delta, k = E[exp(Z) - 1]",
               "A stock price S with volatility sigma that also jumps. Jumps arrive at random, lam per year on average. "
               "Each jump multiplies the price by exp(Z), where Z is normal with mean m and standard deviation delta. "
               "The total expected growth rate, with the jumps included, must be exactly mu per year."),
    "TwoAsset": ("A, B", "mu, s1, s2, rho",
                 "dA = mu A dt + s1 A dW1,  dB = mu B dt + s2 B dW2,  corr(dW1, dW2) = rho",
                 "Two stock prices A and B, both with expected growth rate mu per year. A has volatility s1 and B has "
                 "volatility s2, proportional to their prices. Their random moves have correlation rho."),
    "CEV": ("S", "mu, sigma, beta",
            "dS = mu S dt + sigma S^beta dW",
            "A stock price S with expected growth rate mu per year. The size of its random noise is sigma times S "
            "raised to the power beta, instead of being proportional to S."),
    "VasicekJump": ("x", "kappa, theta, sigma, lam, m, delta",
                    "dx = kappa (theta - x) dt + sigma dW + Z dN,  N is Poisson with intensity lam per year, "
                    "Z is Normal with mean m and standard deviation delta",
                    "A quantity x that gets pulled back towards theta at speed kappa, with constant noise of volatility sigma. "
                    "On top of that it jumps, lam times per year on average. Each jump adds a normal amount with mean m and "
                    "standard deviation delta. Do not correct the drift for the jumps."),
}


def prompt(name, style):
    state, params, eq, words = TASKS[name]
    head = f"Simulate this stochastic differential equation (Ito convention):\n{eq}" if style == "equation" \
        else f"Simulate this model:\n{words}"
    return head + "\n\n" + RULES.format(d=len(state.split(",")), state=state, params=params)
