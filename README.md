# Shadow KV

*Spectrally optimal cross-session state restoration for language models*

John Zachary Fitch (zack@internetuniverse.org) · ORCID [0009-0007-7953-1531](https://orcid.org/0009-0007-7953-1531)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25745556.svg)](https://doi.org/10.5281/zenodo.25745556)

**DOI:** [10.5281/zenodo.25745556](https://doi.org/10.5281/zenodo.25745556) (all versions; resolves to the latest). Release `v1.0.0` is archived as [10.5281/zenodo.25745558](https://doi.org/10.5281/zenodo.25745558).

The paper is [`02-shadow-kv.pdf`](02-shadow-kv.pdf), 29 pages. This repository also has the LaTeX source and the code.

## Abstract

Cross-session memory in language models lacks a mathematical theory of what to preserve. We derive one. Put the past sessions on a line by recency and reconstruct their content with a fixed kernel, the Eichler kernel. The kernel splits the history into modes, and its eigenvalues determine how well each mode is kept. The <em>subject</em>, what this context is about, is kept best. Next comes the <em>direction</em>, how it evolves, and then the <em>location</em>, specific detail. The order is strict: the kernel is strictly totally positive, so no two of its eigenvalues are equal. A single parameter λ controls how strong the order is.

We propose <em>shadow tokens</em>, a short record of the past sessions at the start of a new one. Each session leaves one stored vector, the mean of its hidden states, and one line of text. When a new session starts, the history of these vectors is projected onto the first r modes, and the sessions that carry most of each mode are named in the prompt. Computed tables of the fidelities at four compression levels are the design specification: pick λ, find the length of your history, and read off what survives. In a computed example three modes lose 2% of a topic that is in every session, 10% of a slow trend and 90% of an episode of one week. The pipeline has not yet been tested on a language model. All results are on the cross-session axis, and within-session attention is unchanged. Shadow tokens can be used together with KV cache methods that work within a session. They take the place of the heuristic weighting that memory across sessions uses now.

## Files

| Path | What it is |
|---|---|
| `02-shadow-kv.pdf` | the paper |
| `02-shadow-kv.tex` | its LaTeX source |
| `code/` | the programs, with their stored outputs |
| `experiments/` | the measurements on trained models: plan, programs, results |
| `shadow_series.bib` | the bibliography |

## Running the programs

`python code/shadow_kv_check.py` (numpy, about 20 seconds) and `python code/weight_one_tables.py` (mpmath, about one minute). The stored outputs are next to them.

## Lean proofs

Results of this paper are proved in Lean 4 with Mathlib, in [`lean/ShadowTokens`](https://github.com/johnzfitch/lean-proofs/tree/main/lean/ShadowTokens) of the repository [`lean-proofs`](https://github.com/johnzfitch/lean-proofs). The `README.md` there says which statements are proved, where the formal statement differs from the paper, and what is not formalized.

## The source

The LaTeX source uses Etch & Sketch, my own LaTeX style, which is not public. So the PDF in this repository is the reference copy, and the source is here to be read.

## Use of AI

The paper says in its text what language models did in this work.

## License

The paper, its figures, the stored outputs and the data are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); the code is under the MIT License. See [`LICENSE`](LICENSE).
