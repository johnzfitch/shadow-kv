# The kernel test again: results

Run on 26 December 2026 on a CPU, forward passes only. The hypothesis, the rule and the reason for the new test are in [DESIGN.md](DESIGN.md). It was committed (1cc05ff) before the texts 100 to 199
and before SmolLM-135M and Qwen2.5-0.5B were seen. These results are in Section 8.1 of *Every Context Casts a Shadow* and in Section 7.1 of *Shadow KV*.

**In short.** All five models pass the rule, so the hypothesis is confirmed by it: the attention summed over all heads falls like a power of the distance with an exponent near 1. The exponents are 1.00 (GPT-2, Pythia), 1.01 (BLOOM), 0.94 (Qwen)
and 0.86 (SmolLM). SmolLM is only just inside the range from 0.85 to 1.15. The single heads have no common exponent, and they do not have the old form with `k = 3/2`.

## The rule, model by model

Exponent and error of the straight line, error of the three other forms (in `log K`, on the texts that the fit did not see), variance of the mean of `log d` between the heads, number of heads in
which the line is the best of six forms (first 50 texts), exponent before training. "Half of the heads" is the 95 % range of the exponent when a random half of the heads is left out.

| Model | heads | exponent | 95 % over texts | half of the heads | line | recency | exponential | two exp. | variance between heads | line best in | before training | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GPT-2 small | 144 | 1.000 | 0.996 to 1.003 | 0.93 to 1.07 | 0.195 | 0.516 | 0.423 | 0.325 | 2.28 | 1 | 0.000 | passes |
| Pythia-160m | 144 | 0.995 | 0.990 to 1.000 | 0.93 to 1.05 | 0.181 | 0.583 | 0.497 | 0.352 | 1.71 | 2 | 0.000 | passes |
| BLOOM-560m | 384 | 1.012 | 1.009 to 1.016 | 0.98 to 1.06 | 0.150 | 0.622 | 0.505 | 0.309 | 1.99 | 1 | 1.122 (not counted) | passes |
| SmolLM-135M | 270 | 0.859 | 0.856 to 0.863 | 0.82 to 0.89 | 0.117 | 0.496 | 0.421 | 0.234 | 1.39 | 9 | 0.000 | passes |
| Qwen2.5-0.5B | 336 | 0.943 | 0.939 to 0.948 | 0.90 to 0.98 | 0.100 | 0.521 | 0.436 | 0.268 | 1.92 | 9 | 0.001 | passes |

"Before training" means new random weights. For Pythia we also ran 20 texts with the published weights of step 0. The exponent there is 0.000 as well.

## Without a rule

`k`, `d0` and the errors for `C (d + d0)^(-k) + b`, with `k` free and with `k` held.

| Model | with value norms, new texts | shuffled | texts 0 to 99 | free `k`, `d0` | error, free | error at `k` = 1 | at 1.25 | at 1.5 |
|---|---|---|---|---|---|---|---|---|
| GPT-2 small | 0.928 | 0.906 | 0.999 | 1.317, 0.99 | 0.068 | 0.172 | 0.072 | 0.088 |
| Pythia-160m | 1.031 | 0.863 | 0.997 | 1.151, 0.23 | 0.134 | 0.167 | 0.143 | 0.188 |
| BLOOM-560m | 0.982 | 0.934 | 1.015 | 1.088, 0.93 | 0.117 | 0.147 | 0.152 | 0.209 |
| SmolLM-135M | 0.965 | 0.769 | – | 0.975, 0.0 | 0.046 | 0.050 | 0.119 | 0.174 |
| Qwen2.5-0.5B | 0.884 | 0.802 | – | 1.068, 0.26 | 0.047 | 0.056 | 0.085 | 0.147 |

With the exponent free, `k` is between 0.97 and 1.32. In GPT-2 `k = 3/2` fits better than `k = 1`, and in the four other models worse. The rule did not contain the stretched exponential `C exp(-a d^s)`. In BLOOM it is better
than the line, 0.086 against 0.150. In the four other models the fit goes to `s = 0`, where this form is the line (`analyze.py` stops at `s = 0.018`, `single.py` does not). The shuffled texts are the texts 0 to 49.

At long distances the profiles of GPT-2 and Pythia rise above the line. In Pythia the rise is there only for the queries 512 to 767, which can reach the first tokens of the text (`halves.json`).

## The old questions with the correct mean

Number of heads in which each form is the best of four, 50 texts (20 before training).

| Model, condition | recency kernel | power law | exponential | two exponentials | exponent in [1.2, 1.8], R² ≥ 0.5 |
|---|---|---|---|---|---|
| GPT-2 small, text | 2 | 16 | 68 | 58 | 9 of 144 |
| GPT-2 small, new | 4 | 18 | 66 | 56 | 8 of 144 |
| GPT-2 small, shuffled | 4 | 6 | 98 | 36 | 9 of 144 |
| GPT-2 small, untrained | 60 | 42 | 15 | 27 | 0 of 144 |
| Pythia-160m, text | 9 | 55 | 37 | 43 | 29 of 144 |
| Pythia-160m, new | 8 | 55 | 28 | 53 | 30 of 144 |
| Pythia-160m, shuffled | 12 | 42 | 33 | 57 | 25 of 144 |
| Pythia-160m, untrained | 72 | 27 | 31 | 14 | 0 of 144 |
| BLOOM-560m, text | 98 | 14 | 75 | 197 | 25 of 384 |
| BLOOM-560m, new | 95 | 18 | 69 | 202 | 27 of 384 |
| BLOOM-560m, shuffled | 81 | 10 | 93 | 200 | 29 of 384 |
| BLOOM-560m, untrained | 0 | 0 | 119 | 265 | 42 of 384 |
| SmolLM-135M, new | 7 | 81 | 0 | 182 | 72 of 270 |
| SmolLM-135M, shuffled | 10 | 64 | 10 | 186 | 47 of 270 |
| SmolLM-135M, untrained | 84 | 120 | 29 | 37 | 0 of 270 |
| Qwen2.5-0.5B, new | 13 | 113 | 6 | 204 | 73 of 336 |
| Qwen2.5-0.5B, shuffled | 33 | 103 | 13 | 187 | 57 of 336 |
| Qwen2.5-0.5B, untrained | 107 | 137 | 43 | 49 | 0 of 336 |

- **Q1**, the recency kernel in more than half of the heads: **fails** in all models.
- **Q2**, a power law with an exponent in [1.2, 1.8] in at least 1.5 times as many heads as on shuffled text: **fails** in GPT-2, Pythia and BLOOM. In SmolLM it is 72 and 47 heads, which is 1.53 times as many, so by the number alone it would pass. In Qwen it is 73 and 57, 1.28 times. We had not planned Q2 for these two models, and their heads have no common exponent.
- Before training GPT-2, Pythia, SmolLM and Qwen give every distance the same weight. There every form fits equally well, and the counts mean nothing.

## The new form in single heads

This was not part of the rule (`single.py`, first 50 new texts). The form `C (d + d0)^(-k) + b` takes the place of the power law among the four forms, with its own `k`, `d0` and `b` in every head, or with `k = 1` held.

| Model | heads | best of four, `k` free | middle half of `k` in these heads | best of four, `k` = 1 | exponent of the sum of exponential heads |
|---|---|---|---|---|---|
| GPT-2 small | 144 | 112 | 0.97 to 11.18 | 46 | 1.03 |
| Pythia-160m | 144 | 115 | 1.27 to 3.57 | 48 | 1.07 |
| BLOOM-560m | 384 | 57 | 0.47 to 2.80 | 21 | 1.04 |
| SmolLM-135M | 270 | 178 | 0.97 to 1.64 | 89 | 0.90 |
| Qwen2.5-0.5B | 336 | 257 | 1.16 to 2.50 | 117 | 0.99 |

So the form fits most single heads, except in BLOOM, but they have no common weight. In the last column every head is replaced by an exponential head with the same total weight and the same mean of `log d`. The measured spread of the heads is enough for an exponent near 1.
This does not show that each head has one rate: in SmolLM an exponential is the best form in no head.

## What was wrong before

The first test took the mean over all query positions, also those near the start of the text. `check.py` shows what this does to made-up heads (`results/check.json`): with equal attention to all keys the profile falls by a
factor of 4.1, and with the same queries at every distance it is flat. The conclusion for single heads did not change. What the old mean hid is the sum over the heads.

## Limits

- The second half of the third condition says little. The power law with a floor and the stretched exponential contain the line as a limit. Even before training, when every head of the models without ALiBi is a line with exponent 0, the line is the best of the six forms in fewer than half of the heads.
- `1/d` is what any family of heads without a preferred scale gives. It agrees with heads that are spread by `dt/t`. It is not a sign of modular forms.
- The hypothesis was chosen after a look at the texts 0 to 99 of three models. Only SmolLM and Qwen are models that we had not seen.
- All five models are small, and all texts are from the Brown corpus.
- The intervals are over texts. The models are five, and nothing here says how the exponent varies between models in general.

## What went wrong on the way

- Five BLOOM processes were killed for lack of memory (`b0`, `b1`, `b1b`, `b0c`, `n-bloom1`), and the Qwen run was stopped once by a time limit. The first version of `measure.py` held the attention of all layers in memory. The
  new one handles one layer at a time and gives the same numbers to the last bit. The missing texts ran again under new log names, with the same settings.
- [DESIGN.md](DESIGN.md) speaks of 25 classes of distances. The program has 24.

## Files

`analyze.py` makes the result files, `weight.py` the errors with `k` held, `halves.py` the two halves of the queries, `single.py` the new form in single heads, `figure.py` the data of the figure, `check.py` the test on made-up heads. The checksums of the weights are in
`results/weights.json`. The profiles of every text and head (1.8 GB for all models) are too large for git. They are in a private dataset of mine, and `measure.py` makes them again from the weights and the Brown corpus.
