# sde-verify

LLMs write finance simulators that run fine, look fine, and are quietly wrong. A missing `sigma^2/2`
or a random key used twice won't crash anything. It just gives you wrong prices.

This project checks that code against the model it was supposed to build. You describe the model, hand
over the simulator, and it tells you whether the two match and what looks off.

```python
from sdeverify import SDE, verify, check_ito

gbm = SDE(["S"], ["mu*S"], [["sigma*S"]], {"mu": 0.15, "sigma": 0.4}, positive=["S", "mu", "sigma"])

check_ito(gbm, "log(S)", "mu", ["sigma"])        # REFUTED, someone forgot the Ito term
verify(gbm, my_simulator, states=[[1.0], [1.6]])  # runs the code and checks how it behaves
```

## What's inside

- `symbolic.py` checks formulas (Ito's lemma, pricing equations).
- `simulator.py` checks simulators by running them. It doesn't need a known answer or a trusted simulator.
- `causal.py` checks whether a trading signal looks into the future. This is a known trick, not our idea.

## Results so far

| Test | Our checker | Compare final average | Compare average and spread |
|---|---|---|---|
| First set of bugs (30) | 29 | 15 | 27 |
| Second set, first try (15) | 13 | 8 | 13 |
| Second set, after a fix (15) | 15 | 8 | 13 |

The two simple methods need a simulator you already trust. Ours doesn't.

We also ran 16 correct simulators with 12 random seeds each. No false alarms in 192 runs.

## Please read this before trusting the numbers

- We wrote all the bugs in that table ourselves. Real answers from AI models are further down.
- The checker was improved after seeing the first set, and again after seeing the second. The only fair
  surprise score is 13 out of 15. The paper needs a fresh set.
- It is good at catching wrong volatility (1% off is enough) and bad at catching small drift mistakes.
  See `results/checker/sensitivity.txt`.
- Bugs that fade away as the time step shrinks get through. `jumps_not_independent` is one.
- Models whose drift or volatility depends directly on time aren't supported yet.
- The formula checker uses SymPy. That's solid evidence, not a formal proof.

## Run it

```
pip install -r requirements.txt
python -m pytest
python -m benchmark.run main
```

## Testing real AI models

1. `python llm/generate.py` asks the models in your local Ollama to write simulators and saves the answers.
   It only saves text. You can stop it and start it again any time.
   On Windows you can double-click `start.bat` instead.
2. `python llm/grade.py` runs that code and checks it. Use Linux, in a container or a throwaway machine,
   because it runs code nobody has reviewed.

If you asked the questions in the Ollama desktop app instead, `python llm/from_app.py` pulls the answers
out of a copy of its chat database.

For big models we used Groq's free playground page. `python llm/groq_page.py script` gives you a script to
paste into that page, and `python llm/groq_page.py save` stores the answers. You never put an API key in
a file.

## What we found

| Model | Right | Silently wrong | Broken |
|---|---|---|---|
| gpt-oss-120b | 152 | 8 | 0 |
| qwen3.8-27b | 140 | 18 | 2 |
| llama3.2:3b | 0 | 3 | 13 |

The small model mostly writes code that crashes, which is easy to notice. The big ones almost never crash, but
some of their simulators give wrong numbers without any warning. That's 8 of 160 (5%) for gpt-oss-120b and 18 of
160 (11%) for qwen3.8-27b.

We asked the big models all 16 questions 10 times each. The small model only got one try per question, so don't
compare it with the others too closely. The gap between the two big ones could still be luck.

Every answer is in [results/models](results/models/README.md), and [results/LOG.md](results/LOG.md) tells you how
each run went and which mistakes kept coming back.

The paper plan and notes on related work are in [docs/PLAN.md](docs/PLAN.md).
