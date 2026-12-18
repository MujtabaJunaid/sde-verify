# Paper plan and research notes

Last updated 18 Dec 2026.

## The question

How often do AI models write simulators for random processes that run fine but follow the wrong model, and
can we catch that automatically, without a trusted simulator to compare with?

## Why we think it's worth a paper

Code that crashes is easy to spot. Code that runs and gives wrong prices isn't. gpt-oss-120b
got 8 of 160 simulators wrong this way, and qwen3.8-27b got 18 of 160.

Our checker doesn't need the right answer or a second simulator. It runs the code and asks: once you take
out the drift the model predicts, is what's left pure noise of the right size, with nothing predictable
from the past? In maths terms, it tests the Stroock-Varadhan martingale problem.

## What others have already done

**Closest to us. Read these first, reviewers will bring them up.**

- *Your Simulation Runs but Solves the Wrong Physics* (Song et al., [arXiv:2605.09360](https://arxiv.org/abs/2605.09360)).
  The same idea for physics. 41 to 60% of the simulation files that run break the intended equations. They
  read the equations out of input files for one physics tool. We run the code and look at how it behaves,
  and our processes are random. Their abstract doesn't mention random processes or finance.
- *SWE-Quant* (Li et al., [arXiv:2612.21946](https://arxiv.org/abs/2612.21946), 14 Dec 2026). 200 tasks from
  real quant finance code. 72% of failures are silent number or regression errors. They grade with
  prepared tests for each task. We check against the model itself.
- A medRxiv preprint by Omote ([April 2026](https://www.medrxiv.org/content/10.64898/2026.04.27.26351582v1.full.pdf))
  on drug dosing simulators. 200 runs across five AI models, and three were silent failures. Checked
  against a reference simulator, with no randomness in the model itself.

**Peeking at the future in trading tests.** We dropped this as the main topic because it's crowded.

- *Look-Ahead-Freedom as Temporal Non-Interference* (Fonseca, [arXiv:2607.04958](https://arxiv.org/abs/2607.04958)).
  Has a checker with proofs, and shows nobody can certify every possible program.
- *Look-Ahead-Bench* (Benhenda, [arXiv:2601.13770](https://arxiv.org/abs/2601.13770)).
- *Detecting Lookahead Bias in LLM Forecasts* (Gao, Jiang and Yan, [arXiv:2512.23847](https://arxiv.org/abs/2512.23847)).

**Useful later.** [formal-mathfin](https://github.com/formal-applied-math/formal-mathfin), a Lean 4 library of
finance maths, if we ever want real proofs for the formula part.

We haven't found a paper that checks AI-written simulators for random processes this way. That's from a
handful of searches, not a full review, so don't write "first" in the paper until we've done one.

## What we must not claim

- "Hallucination free" or "catches everything". It doesn't. See the weak spots in the readme.
- An error rate from one try per question.
- That one big model is better than the other, or that plain words cause more mistakes. The numbers hint at both,
  but they aren't strong enough yet.

## Next steps

1. Done: 10 tries per question on two strong models, gpt-oss-120b and qwen3.8-27b. No more models for now.
2. A fresh set of planted bugs, written by someone who hasn't seen the checker.
3. Compare with simple checks people already use, and with asking another AI to review the code.
4. See if showing the checker's report to the model helps it fix its own code.
5. Read the closest papers in full and do a proper literature search.
6. Find someone who can endorse us on arXiv. Pick a conference once we have the numbers.
