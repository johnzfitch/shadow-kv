# The kernel test again: design

Written on 26 December 2026. The rule in "Confirmation" was committed before the program saw any of the texts 100 to 199 and before it saw SmolLM-135M or
Qwen2.5-0.5B at all.

## What was wrong before

The first test (Q1 and Q2 in [`../open-models/DESIGN.md`](../open-models/DESIGN.md), K1 in [`../gpt2-recency/DESIGN.md`](../gpt2-recency/DESIGN.md)) took, for each distance
`d`, the mean of `A[i, i-d]` over all query positions `i`. At a short distance this mean contains the queries near the start of the text. They have few keys, so each
key gets much. At a long distance they are missing. So the mean falls with `d` even if attention does not depend on the distance at all. With 512 tokens and
equal attention to all keys the profile falls by a factor of 4.2 between the distances 1 and 255. In a made-up head with the kernel, a slow rate
(`α = 0.01`) and no noise, the old measurement chooses two exponentials, and the new one chooses the kernel (`check.py`).

Now every distance has the same queries. The text has 1024 tokens, the queries are the positions 512 to 1023, and the distances go from 1 to 511, so position 0 never
occurs as a key. The distances are put in 25 classes of equal width in `log d`, and every class counts the same. Before, the distances from 128 to 255 had half of
the weight.

## The hypothesis, stated anew

The first form of the hypothesis put the kernel into each head, in the coordinate `y = exp(-αd)`. There the kernel is an exponential with a flat top. But the Laplace
form of the kernel says something else:

    (d + d0)^(-k) = 1/Γ(k) ∫ exp(-t(d + d0)) t^(k-1) dt.

One exponential is one term of this integral. The kernel itself is the sum over the rates `t`. A softmax head with rate `t` has total weight 1, so it gives `t exp(-td)`. If the
heads are spread over the rates by the Petersson measure `t^(k-2) dt`, their sum is `Γ(k) d^(-k)`. This holds for any profile `t φ(td)`, with another constant (proved
in `lean/ContextShadow/HeadSum.lean`). For `k = 1` the measure is `dt/t`: the heads have no preferred scale.

**Hypothesis.** The attention from a query to the key at distance `d`, summed over all heads of a trained model, is `C (d + d0)^(-k) + b`, with the age `d` in place of `exp(-αd)`.
A single head is not a power law. The weight is `k = 1`.

## Exploration

Texts 0 to 99, GPT-2 small, Pythia-160m, BLOOM-560m. Here we looked at the data first and then chose the hypothesis, so this part proves nothing. What we
knew when we wrote the rule: on text a straight line in log-log scale has the exponents 1.00, 1.00 and about 1.02. Its error on the other half of the texts is 0.14 to 0.20. The error of
two exponentials is 0.31 to 0.36, and that of one exponential or of the recency kernel is 0.42 to 0.62. With shuffled tokens the exponent of GPT-2 is 0.91. GPT-2 and Pythia before
training have a flat profile. With offset and floor the kernel in the ages gives `k` = 1.32, 1.15 and 1.10. The shuffled and the untrained BLOOM were still
running. We had also planned to divide by `1 - A[i, 0]`. In Pythia and BLOOM this is too noisy, because some heads give nearly everything to position 0. So `raw` is the main
measurement, and `val` (weighted with the norm of the value vector) is given beside it.

## Confirmation

Texts 100 to 199 of the same list. The three models above, and two that we never ran: **SmolLM-135M** (Llama architecture, RoPE, 270 heads) and **Qwen2.5-0.5B** (RoPE, 336 heads).
Everything is fitted in `log K` on the even texts and compared on the odd texts. A model *passes* if all four hold for `raw`:

1. *Form.* The straight line, with two parameters, has a smaller error than the recency kernel with a floor, the exponential with a floor (three parameters each) and two exponentials (four).
2. *Weight.* The exponent of the line lies in [0.85, 1.15].
3. *Heads.* The spread of `log d` between the heads is at least 1.0, and the line is the best of six forms in fewer than half of the heads.
4. *Training.* Before training the exponent is between -0.2 and 0.2. BLOOM is left out here, because ALiBi gives its heads slopes that are equally spaced in `log t`, and this
   is already `dt/t`.

The hypothesis is *confirmed* if both new models pass and at least two of the three old ones. If only the weight fails, we report the form as confirmed and the weight as
failed. The exponents on shuffled text, the free `k` with offset and floor, and the error at `k = 3/2` are reported without a rule.

## The old questions with the new measurement

- *Q1.* In how many heads is the recency kernel the best of four forms? It passes if this is more than half, and more than on shuffled text and before training.
- *Q2, and the first published form of Hypothesis 8.1.* How many heads have a power law with a floor, `R² ≥ 0.5` and an exponent in [1.2, 1.8]? It passes if there are at least 1.5 times as many as on shuffled text
  and before training. Fifty texts for text and shuffled text.

## What is kept

For each text and head three profiles over the distances 0 to 511 (`raw`, `ren`, `val`), the attention to position 0, the token ids and the log probabilities. For the first 12 texts
of each condition also `raw` for each half of the queries and the mean of `log A`. The full attention is not kept (150 to 400 MB for each text) and can be made again from the ids. The
first version of `measure.py` held the attention of all layers in memory, and two BLOOM processes were killed for lack of memory. The present version handles one layer at a time and
gives the same numbers to the last bit (text 0 of the three models). The files `meta.json` of the first three models have the checksum of the first version.
