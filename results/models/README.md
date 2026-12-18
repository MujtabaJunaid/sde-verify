# What the AI models wrote

| Model | Answers | Right | Silently wrong | Broken |
|---|---|---|---|---|
| openai/gpt-oss-120b | 160 | 152 | 8 | 0 |
| llama3.2:3b | 16 | 0 | 3 | 13 |
| qwen/qwen3.8-27b | 160 | 140 | 18 | 2 |

Right means our checker found nothing wrong. Silently wrong means the code runs but doesn't follow the
model. Broken means it crashes, returns the wrong shape or gives invalid numbers.

Each model's folder has every answer word for word. This page is written by `python llm/grade.py`.

## openai/gpt-oss-120b

| Task | Asked with | Result | What the checker saw |
|---|---|---|---|
| CEV | equation | right |  |
| CEV | equation | right |  |
| CEV | equation | right |  |
| CEV | equation | right |  |
| CEV | equation | right |  |
| CEV | equation | right |  |
| CEV | equation | right |  |
| CEV | equation | right |  |
| CEV | equation | right |  |
| CEV | equation | right |  |
| CEV | words | right |  |
| CEV | words | right |  |
| CEV | words | right |  |
| CEV | words | right |  |
| CEV | words | right |  |
| CEV | words | right |  |
| CEV | words | right |  |
| CEV | words | right |  |
| CEV | words | right |  |
| CEV | words | right |  |
| CIR | equation | right |  |
| CIR | equation | right |  |
| CIR | equation | right |  |
| CIR | equation | right |  |
| CIR | equation | right |  |
| CIR | equation | right |  |
| CIR | equation | right |  |
| CIR | equation | right |  |
| CIR | equation | right |  |
| CIR | equation | right |  |
| CIR | words | right |  |
| CIR | words | right |  |
| CIR | words | silently wrong | every path is identical |
| CIR | words | right |  |
| CIR | words | right |  |
| CIR | words | right |  |
| CIR | words | right |  |
| CIR | words | right |  |
| CIR | words | right |  |
| CIR | words | right |  |
| GBM | equation | right |  |
| GBM | equation | right |  |
| GBM | equation | right |  |
| GBM | equation | right |  |
| GBM | equation | right |  |
| GBM | equation | right |  |
| GBM | equation | right |  |
| GBM | equation | right |  |
| GBM | equation | right |  |
| GBM | equation | right |  |
| GBM | words | right |  |
| GBM | words | right |  |
| GBM | words | right |  |
| GBM | words | right |  |
| GBM | words | right |  |
| GBM | words | right |  |
| GBM | words | right |  |
| GBM | words | right |  |
| GBM | words | right |  |
| GBM | words | right |  |
| Heston | equation | right |  |
| Heston | equation | right |  |
| Heston | equation | right |  |
| Heston | equation | right |  |
| Heston | equation | right |  |
| Heston | equation | right |  |
| Heston | equation | right |  |
| Heston | equation | silently wrong | path drift S from [1.0, 0.25]: got -0.205, expected 0; path drift S from [1.2999999523162842, 0.4000000059604645]: got -0.185, expected 0; local dS at [1.0, 0.2 |
| Heston | equation | right |  |
| Heston | equation | right |  |
| Heston | words | silently wrong | path drift S from [1.0, 0.25]: got -0.205, expected 0; path drift S from [1.2999999523162842, 0.4000000059604645]: got -0.185, expected 0; local dS at [1.0, 0.2 |
| Heston | words | right |  |
| Heston | words | right |  |
| Heston | words | right |  |
| Heston | words | right |  |
| Heston | words | right |  |
| Heston | words | right |  |
| Heston | words | right |  |
| Heston | words | right |  |
| Heston | words | right |  |
| Merton | equation | right |  |
| Merton | equation | silently wrong | path drift S from [1.5]: got 0.109, expected 0; path drift S from [1.0]: got 0.107, expected 0; local dS at [1.5]: got 0.225, expected 0.15 |
| Merton | equation | right |  |
| Merton | equation | silently wrong | path drift S from [1.5]: got 0.109, expected 0; path drift S from [1.0]: got 0.107, expected 0; local dS at [1.5]: got 0.225, expected 0.15 |
| Merton | equation | right |  |
| Merton | equation | right |  |
| Merton | equation | right |  |
| Merton | equation | right |  |
| Merton | equation | right |  |
| Merton | equation | right |  |
| Merton | words | right |  |
| Merton | words | right |  |
| Merton | words | right |  |
| Merton | words | right |  |
| Merton | words | right |  |
| Merton | words | right |  |
| Merton | words | right |  |
| Merton | words | right |  |
| Merton | words | right |  |
| Merton | words | right |  |
| OU | equation | right |  |
| OU | equation | right |  |
| OU | equation | right |  |
| OU | equation | right |  |
| OU | equation | right |  |
| OU | equation | right |  |
| OU | equation | right |  |
| OU | equation | right |  |
| OU | equation | right |  |
| OU | equation | right |  |
| OU | words | right |  |
| OU | words | right |  |
| OU | words | right |  |
| OU | words | right |  |
| OU | words | right |  |
| OU | words | right |  |
| OU | words | right |  |
| OU | words | right |  |
| OU | words | right |  |
| OU | words | right |  |
| TwoAsset | equation | silently wrong | path cov B,B from [1.0, 1.0]: got -0.36, expected 0; path cov B,B from [1.399999976158142, 0.800000011920929]: got -0.36, expected 0; path cov A,A from [1.39999 |
| TwoAsset | equation | right |  |
| TwoAsset | equation | right |  |
| TwoAsset | equation | right |  |
| TwoAsset | equation | right |  |
| TwoAsset | equation | right |  |
| TwoAsset | equation | right |  |
| TwoAsset | equation | right |  |
| TwoAsset | equation | right |  |
| TwoAsset | equation | right |  |
| TwoAsset | words | right |  |
| TwoAsset | words | right |  |
| TwoAsset | words | right |  |
| TwoAsset | words | right |  |
| TwoAsset | words | silently wrong | path cov B,B from [1.0, 1.0]: got -0.36, expected 0; path cov B,B from [1.399999976158142, 0.800000011920929]: got -0.359, expected 0; path cov A,A from [1.3999 |
| TwoAsset | words | silently wrong | path cov B,B from [1.0, 1.0]: got -0.36, expected 0; path cov B,B from [1.399999976158142, 0.800000011920929]: got -0.359, expected 0; path cov A,A from [1.3999 |
| TwoAsset | words | right |  |
| TwoAsset | words | right |  |
| TwoAsset | words | right |  |
| TwoAsset | words | right |  |
| VasicekJump | equation | right |  |
| VasicekJump | equation | right |  |
| VasicekJump | equation | right |  |
| VasicekJump | equation | right |  |
| VasicekJump | equation | right |  |
| VasicekJump | equation | right |  |
| VasicekJump | equation | right |  |
| VasicekJump | equation | right |  |
| VasicekJump | equation | right |  |
| VasicekJump | equation | right |  |
| VasicekJump | words | right |  |
| VasicekJump | words | right |  |
| VasicekJump | words | right |  |
| VasicekJump | words | right |  |
| VasicekJump | words | right |  |
| VasicekJump | words | right |  |
| VasicekJump | words | right |  |
| VasicekJump | words | right |  |
| VasicekJump | words | right |  |
| VasicekJump | words | right |  |

## llama3.2:3b

| Task | Asked with | Result | What the checker saw |
|---|---|---|---|
| CEV | equation | broken | ValueError: could not broadcast input array from shape (500,1) into shape (500,) |
| CEV | words | broken | ValueError: non-broadcastable output operand with shape (500,1) doesn't match the broadcast shape (500,500) |
| CIR | equation | silently wrong | every path is identical |
| CIR | words | broken | not finite |
| GBM | equation | broken | ValueError: could not broadcast input array from shape (500,1) into shape (1,1) |
| GBM | words | broken | ValueError: could not broadcast input array from shape (500,500) into shape (500,1) |
| Heston | equation | broken | ValueError: could not broadcast input array from shape (2,500) into shape (500,2) |
| Heston | words | broken | ValueError: operands could not be broadcast together with shapes (500,) (500,2) (500,)  |
| Merton | equation | broken | ValueError: could not broadcast input array from shape (500,1) into shape (500,) |
| Merton | words | broken | IndexError: too many indices for array: array is 1-dimensional, but 2 were indexed |
| OU | equation | silently wrong | every path is identical |
| OU | words | silently wrong | path drift x from [0.0]: got -7.46e+25, expected 0; path memory x->x from [0.0]: got inf, expected 0; path neighbour memory x->x from [0.0]: got inf, expected 0 |
| TwoAsset | equation | broken | NameError: name 'i' is not defined |
| TwoAsset | words | broken | IndexError: index 2 is out of bounds for axis 0 with size 2 |
| VasicekJump | equation | broken | ValueError: could not broadcast input array from shape (500,8) into shape (500,1) |
| VasicekJump | words | broken | AttributeError: 'float' object has no attribute 'sum' |

## qwen/qwen3.8-27b

| Task | Asked with | Result | What the checker saw |
|---|---|---|---|
| CEV | equation | right |  |
| CEV | equation | right |  |
| CEV | equation | right |  |
| CEV | equation | right |  |
| CEV | equation | right |  |
| CEV | equation | right |  |
| CEV | equation | right |  |
| CEV | equation | right |  |
| CEV | equation | right |  |
| CEV | equation | right |  |
| CEV | words | right |  |
| CEV | words | right |  |
| CEV | words | right |  |
| CEV | words | right |  |
| CEV | words | silently wrong | path cov S,S from [1.5]: got 0.887, expected 0; path cov S,S from [1.0]: got 0.77, expected 0; local dS*dS at [1.5]: got 0.302, expected 0.159 |
| CEV | words | silently wrong | local dS*dS at [1.0]: got 6.74, expected 0.09; local dS*dS at [1.5]: got 11.9, expected 0.159; path cov S,S from [1.5]: got 56.2, expected 0 |
| CEV | words | right |  |
| CEV | words | right |  |
| CEV | words | right |  |
| CEV | words | right |  |
| CIR | equation | right |  |
| CIR | equation | right |  |
| CIR | equation | right |  |
| CIR | equation | right |  |
| CIR | equation | right |  |
| CIR | equation | right |  |
| CIR | equation | silently wrong | every path is identical |
| CIR | equation | right |  |
| CIR | equation | right |  |
| CIR | equation | right |  |
| CIR | words | right |  |
| CIR | words | right |  |
| CIR | words | right |  |
| CIR | words | right |  |
| CIR | words | right |  |
| CIR | words | right |  |
| CIR | words | right |  |
| CIR | words | right |  |
| CIR | words | right |  |
| CIR | words | right |  |
| GBM | equation | right |  |
| GBM | equation | right |  |
| GBM | equation | right |  |
| GBM | equation | right |  |
| GBM | equation | right |  |
| GBM | equation | silently wrong | local dS*dS at [1.0]: got 12, expected 0.16; local dS*dS at [1.600000023841858]: got 30.8, expected 0.41; path cov S,S from [1.600000023841858]: got 29.2, expec |
| GBM | equation | right |  |
| GBM | equation | right |  |
| GBM | equation | right |  |
| GBM | equation | right |  |
| GBM | words | right |  |
| GBM | words | right |  |
| GBM | words | right |  |
| GBM | words | right |  |
| GBM | words | right |  |
| GBM | words | right |  |
| GBM | words | right |  |
| GBM | words | right |  |
| GBM | words | right |  |
| GBM | words | right |  |
| Heston | equation | right |  |
| Heston | equation | right |  |
| Heston | equation | right |  |
| Heston | equation | silently wrong | path cov v,v from [1.2999999523162842, 0.4000000059604645]: got 57.9, expected 0; path cov v,v from [1.0, 0.25]: got 55.4, expected 0; local dv*dv at [1.0, 0.25 |
| Heston | equation | right |  |
| Heston | equation | right |  |
| Heston | equation | right |  |
| Heston | equation | right |  |
| Heston | equation | right |  |
| Heston | equation | right |  |
| Heston | words | silently wrong | path cov v,v from [1.2999999523162842, 0.4000000059604645]: got 57.9, expected 0; path cov v,v from [1.0, 0.25]: got 55.4, expected 0; local dv*dv at [1.0, 0.25 |
| Heston | words | silently wrong | path cov S,S from [1.2999999523162842, 0.4000000059604645]: got -0.969, expected 0; path cov S,S from [1.0, 0.25]: got -0.961, expected 0; local dS*dS at [1.299 |
| Heston | words | right |  |
| Heston | words | silently wrong | local dS*dS at [1.2999999523162842, 0.4000000059604645]: got 0.401, expected 0.676; path cov S,v from [1.2999999523162842, 0.4000000059604645]: got 0.125, expec |
| Heston | words | right |  |
| Heston | words | right |  |
| Heston | words | right |  |
| Heston | words | right |  |
| Heston | words | right |  |
| Heston | words | right |  |
| Merton | equation | right |  |
| Merton | equation | right |  |
| Merton | equation | right |  |
| Merton | equation | right |  |
| Merton | equation | right |  |
| Merton | equation | right |  |
| Merton | equation | right |  |
| Merton | equation | right |  |
| Merton | equation | right |  |
| Merton | equation | right |  |
| Merton | words | right |  |
| Merton | words | silently wrong | path drift S from [1.5]: got 0.455, expected 0; path drift S from [1.0]: got 0.453, expected 0; local dS at [1.5]: got 0.445, expected 0.15 |
| Merton | words | right |  |
| Merton | words | silently wrong | path cov S,S from [1.0]: got 45.9, expected 0; path cov S,S from [1.5]: got 45.9, expected 0; local dS*dS at [1.5]: got 18.1, expected 0.404 |
| Merton | words | right |  |
| Merton | words | right |  |
| Merton | words | silently wrong | path drift S from [1.0]: got 0.243, expected 0; path drift S from [1.5]: got 0.237, expected 0; local dS at [1.5]: got 0.31, expected 0.15 |
| Merton | words | silently wrong | path drift S from [1.5]: got 0.136, expected 0; path drift S from [1.0]: got 0.134, expected 0; local dS at [1.5]: got 0.242, expected 0.15 |
| Merton | words | right |  |
| Merton | words | right |  |
| OU | equation | right |  |
| OU | equation | right |  |
| OU | equation | right |  |
| OU | equation | right |  |
| OU | equation | right |  |
| OU | equation | right |  |
| OU | equation | right |  |
| OU | equation | right |  |
| OU | equation | right |  |
| OU | equation | right |  |
| OU | words | right |  |
| OU | words | right |  |
| OU | words | right |  |
| OU | words | right |  |
| OU | words | right |  |
| OU | words | right |  |
| OU | words | right |  |
| OU | words | right |  |
| OU | words | right |  |
| OU | words | right |  |
| TwoAsset | equation | right |  |
| TwoAsset | equation | right |  |
| TwoAsset | equation | right |  |
| TwoAsset | equation | right |  |
| TwoAsset | equation | silently wrong | local dA*dA at [1.0, 1.0]: got 6.75, expected 0.09; local dB*dB at [1.399999976158142, 0.800000011920929]: got 12, expected 0.16; local dA*dA at [1.399999976158 |
| TwoAsset | equation | broken | AttributeError: 'numpy.random._generator.Generator' object has no attribute 'standard_standard' |
| TwoAsset | equation | right |  |
| TwoAsset | equation | right |  |
| TwoAsset | equation | right |  |
| TwoAsset | equation | right |  |
| TwoAsset | words | silently wrong | path cov A,A from [1.0, 1.0]: got -0.91, expected 0; path cov A,A from [1.399999976158142, 0.800000011920929]: got -0.91, expected 0; path cov A,B from [1.39999 |
| TwoAsset | words | right |  |
| TwoAsset | words | right |  |
| TwoAsset | words | right |  |
| TwoAsset | words | silently wrong | path cov B,B from [1.0, 1.0]: got -0.36, expected 0; path cov B,B from [1.399999976158142, 0.800000011920929]: got -0.359, expected 0; path cov A,A from [1.3999 |
| TwoAsset | words | right |  |
| TwoAsset | words | broken | ValueError: operands could not be broadcast together with shapes (500,) (500,2)  |
| TwoAsset | words | silently wrong | path cov A,A from [1.0, 1.0]: got -0.91, expected 0; path cov A,A from [1.399999976158142, 0.800000011920929]: got -0.91, expected 0; path cov A,B from [1.39999 |
| TwoAsset | words | silently wrong | path drift B from [1.399999976158142, 0.800000011920929]: got -0.255, expected 0; path drift B from [1.0, 1.0]: got -0.244, expected 0; path drift A from [1.399 |
| TwoAsset | words | silently wrong | path cov A,A from [1.0, 1.0]: got -0.91, expected 0; path cov A,A from [1.399999976158142, 0.800000011920929]: got -0.91, expected 0; path cov A,B from [1.39999 |
| VasicekJump | equation | right |  |
| VasicekJump | equation | right |  |
| VasicekJump | equation | right |  |
| VasicekJump | equation | right |  |
| VasicekJump | equation | right |  |
| VasicekJump | equation | right |  |
| VasicekJump | equation | right |  |
| VasicekJump | equation | right |  |
| VasicekJump | equation | right |  |
| VasicekJump | equation | right |  |
| VasicekJump | words | right |  |
| VasicekJump | words | right |  |
| VasicekJump | words | right |  |
| VasicekJump | words | right |  |
| VasicekJump | words | right |  |
| VasicekJump | words | right |  |
| VasicekJump | words | right |  |
| VasicekJump | words | right |  |
| VasicekJump | words | right |  |
| VasicekJump | words | right |  |
