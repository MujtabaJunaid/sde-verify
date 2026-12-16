# What the AI models wrote

| Model | Answers | Right | Silently wrong | Broken |
|---|---|---|---|---|
| openai/gpt-oss-120b | 16 | 14 | 2 | 0 |
| llama3.2:3b | 16 | 0 | 3 | 13 |

Right means our checker found nothing wrong. Silently wrong means the code runs but doesn't follow the
model. Broken means it crashes, returns the wrong shape or gives invalid numbers.

Each model's folder has every answer word for word. This page is written by `python llm/grade.py`.

## openai/gpt-oss-120b

| Task | Asked with | Result | What the checker saw |
|---|---|---|---|
| CEV | equation | right |  |
| CEV | words | right |  |
| CIR | equation | right |  |
| CIR | words | right |  |
| GBM | equation | right |  |
| GBM | words | right |  |
| Heston | equation | right |  |
| Heston | words | silently wrong | path drift S from [1.0, 0.25]: got -0.205, expected 0; path drift S from [1.2999999523162842, 0.4000000059604645]: got -0.185, expected 0; local dS at [1.0, 0.2 |
| Merton | equation | right |  |
| Merton | words | right |  |
| OU | equation | right |  |
| OU | words | right |  |
| TwoAsset | equation | silently wrong | path cov B,B from [1.0, 1.0]: got -0.36, expected 0; path cov B,B from [1.399999976158142, 0.800000011920929]: got -0.36, expected 0; path cov A,A from [1.39999 |
| TwoAsset | words | right |  |
| VasicekJump | equation | right |  |
| VasicekJump | words | right |  |

## llama3.2:3b

| Task | Asked with | Result | What the checker saw |
|---|---|---|---|
| CEV | equation | broken | ValueError: could not broadcast input array from shape (500,1) into shape (500,) |
| CEV | words | broken | ValueError: non-broadcastable output operand with shape (500,1) doesn't match the broadcast shape (500,500) |
| CIR | equation | silently wrong | local dr*dr at [0.20000000298023224]: got 2.68, expected 0.018; local dr*dr at [0.5]: got 0.489, expected 0.045; path cov r,r from [0.5]: got 37.8, expected 0 |
| CIR | words | broken | not finite |
| GBM | equation | broken | ValueError: could not broadcast input array from shape (500,1) into shape (1,1) |
| GBM | words | broken | ValueError: could not broadcast input array from shape (500,500) into shape (500,1) |
| Heston | equation | broken | ValueError: could not broadcast input array from shape (2,500) into shape (500,2) |
| Heston | words | broken | ValueError: operands could not be broadcast together with shapes (500,) (500,2) (500,)  |
| Merton | equation | broken | ValueError: could not broadcast input array from shape (500,1) into shape (500,) |
| Merton | words | broken | IndexError: too many indices for array: array is 1-dimensional, but 2 were indexed |
| OU | equation | silently wrong | path cov x,x from [0.0]: got -1, expected 0; path cov x,x from [1.2000000476837158]: got -0.994, expected 0; path first step size x from [0.0]: got -0.997, expe |
| OU | words | silently wrong | path drift x from [0.0]: got -7.46e+25, expected 0; path memory x->x from [0.0]: got inf, expected 0; path neighbour memory x->x from [0.0]: got inf, expected 0 |
| TwoAsset | equation | broken | NameError: name 'i' is not defined |
| TwoAsset | words | broken | IndexError: index 2 is out of bounds for axis 0 with size 2 |
| VasicekJump | equation | broken | ValueError: could not broadcast input array from shape (500,8) into shape (500,1) |
| VasicekJump | words | broken | AttributeError: 'float' object has no attribute 'sum' |
