# What we ran, and what happened

Newest first. The Ollama runs were on one laptop with 16 GB of memory and no GPU.

## 18 Dec 2026, qwen3.8-27b: first 48 of 160 answers graded

Same questions and the same 6,000 token limit. Everything else is what Groq sets for this model: temperature
0.6, top_p 0.95 and default reasoning. 44 are right, 4 are silently wrong and none crashed. It's too early
to read much into that.

All 4 wrong ones were asked in plain words. Two are Heston, one is Merton and one is the two stocks. They're
different mistakes from the ones gpt-oss-120b makes. We confirmed them without our checker, see
`check_qwen_bugs.py`.

Groq often refuses this model. Its free plan allows only 1,000 tokens of output a minute, and it turns a
question away if the answer might be longer. We checked Groq's own log: every gap was a refusal, and the
model never ran out of room. So asking again doesn't hide any bad answers. We didn't lower the token limit
to get around it, because that would cut off the long answers.

We also asked one Merton question by hand first, to see if the page worked. It isn't counted.

## 17 Dec 2026, gpt-oss-120b: all 160 answers graded

We asked all 16 questions 10 times each, with the same settings as before. 152 are right, 8 are silently
wrong and none crashed. That's 5% wrong. With this many answers the real rate could be anywhere from about
3% to 10%.

Equations or plain words made no difference: 4 wrong each.

The same few mistakes keep coming back:

- **Two stocks, 3 times.** The correlation is applied the wrong way round.
- **Merton, 2 times.** It builds the price with exp() but forgets to take off half of sigma squared. The
  average price comes out at 1.25 instead of 1.105.
- **Heston, 2 times.** It moves the variance first, then uses the new variance for the stock.
- **CIR, once.** Array shapes get mixed up, so every path gets the same random numbers. With a few hundred
  paths it runs and looks fine.

We confirmed all of them without our checker. See `check_two_bugs.py` and `check_more_bugs.py` in
`results/models`.

**Things we changed along the way.** The grader first called the CIR one broken, because our checker uses so
many paths that the code ran out of memory. That hid the real problem, so the grader now also checks whether
every path is identical. We graded everything again, and no other result changed. It also shows a gap: the
checker itself never compares one path with another.

The first version of the Groq script missed an answer because Chrome stops drawing tabs you aren't looking
at. The model had answered, but we never saw it, so that question was asked again.

## 16 Dec 2026, gpt-oss-120b: 16 answers graded

Asked through Groq's playground, one fresh chat per question, with temperature 1, medium reasoning and a
6,000 token limit. 14 were right, 2 were silently wrong and none were broken.

The two wrong ones look like clean, well commented code:

- **Heston, asked in words.** It updates the variance first, then uses the new variance to move the stock
  price. The two are correlated, so this quietly changes the stock's growth. After a year the average
  price is 0.997 instead of 1.105.
- **Two stocks, asked with equations.** It multiplies by the correlation matrix the wrong way round. One
  stock ends up too volatile (0.35 instead of 0.30), the other too calm (0.40 instead of 0.50), and the
  correlation is 0.51 instead of 0.60.

We confirmed both without our checker. The errors don't shrink with smaller time steps, and they go away
after a tiny fix. Run `python results/models/check_two_bugs.py` to see it.

When the same model was asked the other way (equations for Heston, words for the two stocks), it got both
right. With one try per question we can't say yet if that's the wording or just luck.

We compared a fingerprint (SHA-256) of each answer on the page and in our file, so the copies are exact.
One answer (OU, equations) got cut off while we were copying it, so we asked that question again and kept
the second answer. We later turned the steps we used on that page into `llm/groq_page.py`, and tried it on
one question to make sure it works. That extra answer isn't part of the results.

## 16 Dec 2026, qwen3.5:4b: stopped, not graded

Asked through the Ollama desktop app. This model thinks before it answers. On the very first question it
thought for about 17 minutes (995 seconds, roughly 4 words a second), used up the app's 4,096 token
limit, and got cut off before writing any code.

That's our setup running out of room, not the model getting the question wrong, so we don't count it in
the results. To test this model fairly we need a bigger limit, thinking turned off, or a faster machine.

## 16 Dec 2026, llama3.2:3b: 16 answers graded

Asked through the Ollama desktop app with its default settings, one new chat per question. None were
right, 3 were silently wrong and 13 were broken. Details are in [models](models/README.md).

We first failed four answers just for importing scipy, which wasn't fair. We fixed the grader and graded
everything again. Those four were still broken, for other reasons.
