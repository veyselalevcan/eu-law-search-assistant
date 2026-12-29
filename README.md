# EU law search assistant

Ask questions about your own documents, or about public European cybersecurity and data laws, and get answers with citations. The repository also holds a study of one question: when someone asks about a law in everyday words, does one rewrite of the question by a language model find the right clause better than strong free fixes?

Technical report: [docs/report.md](docs/report.md)

![Diagram of the search with a rewrite. A cloud model rewrites the everyday question in legal words; keyword search uses both the question and its rewrite, a reranker scores 20 passages, and at most 10 are kept. Below, missed clauses: on 75 GDPR questions plain search missed 58, the best free search 50 and the rewrite 15; on 98 questions about five other laws 62, 55 and 23.](docs/overview.png)

- Indexes a folder of PDF and HTML files, or the public laws listed in [sources.yaml](sources.yaml). The texts themselves are not part of this repository.
- Search runs on your computer: keyword search plus a reranker model.
- Four ways to pick candidate passages, two of them with a question rewrite.
- Cited answers from a cloud model, through the Antigravity command line tool (`agy`).
- Per-question results of the study and a script that recomputes every published number.

## Who it is for

Engineers who build retrieval-augmented generation (search first, then answer from what was found) over legal or policy texts, and anyone who wants to check the study's numbers.

## Status

Research software. It is not legal advice, and it has not been reviewed by a lawyer.

## Quick start

Needs [uv](https://docs.astral.sh/uv/) and Python 3.13. Commands are for PowerShell and also work in a Unix shell.

Rough times for a first run on one Windows PC: install 38 s, fetch 22 s, index 54 s, first search 80 s.

1. Install.

```powershell
uv sync
```

2. Fetch three laws (GDPR, NIS2 and the Cyber Resilience Act) from their publishers and index them.

```powershell
uv run python scripts/fetch_sources.py --config sources-small.yaml
```

```powershell
uv run rag index
```

EUR-Lex may refuse a PDF download. The fetch script then takes the web page version of that law and says so. Citations of that law have no page numbers.

3. Search. The first run downloads the reranker model from Hugging Face. Add `--fast` to skip the reranker.

```powershell
uv run rag search "how long do we have to report a data breach"
```

4. Ask for a cited answer. This needs `agy`, the Antigravity command line tool from Google ([how to install it](https://antigravity.google/docs/cli-getting-started)). Install it and sign in first. The command sends the question and the passages to a cloud model.

```powershell
uv run rag ask "how long do we have to report a data breach"
```

Part of the output from one real run, shortened where you see `[...]`:

```text
> [!question] how long do we have to report a data breach
>
> A controller must notify the supervisory authority of a personal data breach without undue delay and, where feasible, not later than 72 hours after having become aware of it, [...] [^1][^2]. [...]

[^1]: [GDPR, Regulation (EU) 2016/679, p. 17]([...]) `src-eu-gdpr::C::00078`
[^2]: [GDPR, Regulation (EU) 2016/679, p. 52]([...]) `src-eu-gdpr::C::00218`
```

Your own documents go into their own collection. They are marked private unless you add `--public`.

```powershell
uv run rag index --docs path\to\folder -c mine
```

```powershell
uv run rag search "your question" -c mine
```

The full list of sources is used when `--config` is left out. Some entries have to be saved by hand; the fetch script says which.

## Search methods

Choose with `--method`. The reranker always scores passages against your original question.

| Method | Candidates | Sends the question to a cloud model |
|---|---|---|
| `plain` (default) | keyword search | no |
| `free` | keyword search with a word list, a Portuguese keyword list and a small embedding model | no |
| `rewrite` | keyword search with the question and with its rewrite | yes |
| `rewrite-free` | the `free` lists with the question and with its rewrite | yes |

The first use of `--method free` also downloads a small embedding model and embeds every passage. For the three laws this took about 6 minutes on one Windows PC.

## Main results

A question is missed when the labelled clause is not among the passages that would be given to the answering model (at most 10 passages, 2500 tokens). Lower is better.

| Questions | Plain keyword search | Best free search | Rewrite | Rewrite against best free search |
|---|---|---|---|---|
| 75 real public questions about the GDPR | 58 missed | 50 missed | 15 missed | 35 gains, 0 losses |
| 98 questions about five other laws | 62 missed | 55 missed | 23 missed | 33 gains, 1 loss |

## Main limits

- Only search was measured. Whether the answers get better was not tested.
- An answer can be correct but incomplete: asked how long there is to report a data breach, the assistant answered from the GDPR and did not mention the incident reporting deadlines in NIS2 and the Cyber Resilience Act.
- The free methods use small embedding models. A larger one might close part of the gap.
- In the second set, 83 of the 98 questions were written by a model, not by a person.
- No lawyer checked the labels. Models alone checked 31 of 75 labels in the first set and all 98 in the second.
- One rewrite model was used, at one time.
- The gain on the Portuguese laws is small: 11 missed against 15 of 40.

## Study

Recompute every count and p value from the per-question files in [study/results](study/results):

```powershell
uv run python study/recompute.py --check
```

The question texts are not included. See [docs/data-and-licences.md](docs/data-and-licences.md). To run the methods on your own questions, see the header of [study/run_study.py](study/run_study.py).

## Tests

```powershell
uv run pytest
```

## Cite

Veysel Alevcan. EU law search assistant: finding the right legal clause from an everyday question. Version 0.1.0, 2026. Zenodo. https://doi.org/10.5281/zenodo.25769071

The same details are in [CITATION.cff](CITATION.cff).

Copyright 2026 Veysel Alevcan. Licensed under the Apache License 2.0, see [LICENSE](LICENSE).
