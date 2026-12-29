# Finding the right legal clause from an everyday question

Veysel Alevcan

## Abstract

One rewrite of an everyday question by a language model, added to plain keyword search, missed the right clause far less often than the best free search method we built. On 75 real public questions about the General Data Protection Regulation it missed 15, against 50 for the free method. On 98 questions about five other European and Portuguese laws it missed 23, against 55. The free method added a word list, a Portuguese keyword list and a small embedding model to keyword search. Asking for the rewrite only when the first search looked weak saved few calls or lost most of the gain. The results are limited: most questions in the second set were written by a model, no lawyer checked the labels, one rewrite model was used, the gain on the Portuguese laws was small, and only search was measured, not answers.

## 1. Question

People ask about law in everyday words, and legal texts use other words. Keyword search then misses the clause. That much is known. The question here is narrower: does one rewrite by a language model beat strong free fixes on everyday questions about European cybersecurity and data law?

## 2. Related work

The last column says how much of each source was read for this report.

| Work | What it shows | What it does not cover | Read |
|---|---|---|---|
| [Vocabulary Gap](https://arxiv.org/abs/2609.01645) | On 25 needs about United States benefit rules, keyword recall among five results fell from 100% with formal wording to 44% with plain wording; a hand-made word list raised it to 80% on the same questions | Embedding search, rewriting by a model, reranking, other languages, European law | Main text |
| [eurag](https://github.com/muhammadshayan124/eurag) | On 67 questions about six European acts, embedding search beat keyword search | Rewriting, reranking, everyday against formal wording | Description page only |
| [rag-eval-aiact](https://github.com/Ricko12vPL/rag-eval-aiact) | On 100 questions about the AI Act, recall among five results was 0.647 for keyword search, 0.851 for a larger embedding model and 0.869 for both with a reranker | Rewriting, everyday against formal wording | Description page only |
| [AI Act benchmark](https://arxiv.org/abs/2603.09435) | 339 generated scenarios and one set-up that searches before answering | Comparison of search methods | In part |

As far as our short searches show, the comparison with strong free fixes on European cybersecurity and data law had not been made. It is an application study, not a new method.

## 3. Data

**Searched documents.** The public documents listed in [sources.yaml](../sources.yaml), cut into 8,219 passages of at most 256 tokens, together with 10,098 passages from 85 theses and papers in the author's own library. Those 85 are not listed in this repository. They could take a place in the results, so they acted as extra noise for all four methods. The keyword index also held 49 passages from another experiment. A filter kept them out of every result, but they were counted in the word statistics of keyword search. The questions concern the General Data Protection Regulation (GDPR), the NIS2 Directive, the Cyber Resilience Act (CRA), the AI Act, and two Portuguese texts, Decree-Law 125/2025 and Regulation 756/2026.

**First set.** There are 75 real public questions about the GDPR, in English, on 44 clauses: 69 from Law Stack Exchange and 6 from Information Security Stack Exchange. A person read 44 of the labels and models alone checked the other 31. Labels marked unsure: 31.

**Second set.** There are 98 questions: 19 on NIS2, 19 on the CRA, 20 on the AI Act and 40 on the Portuguese laws, the last in European Portuguese. People in the public [cra-hub](https://github.com/orcwg/cra-hub) project asked 15 questions, all about the CRA. The other 83 were written by a model: a model read a clause and wrote a neutral note about a situation, and a separate model call that saw only the notes wrote the question. All labels were checked by models only. Labels marked unsure: 38.

Each label names a phrase of 8 to 40 words in the law. Both test sets were fixed before any search was run on them.

## 4. Methods

All methods pick 20 candidate passages. A reranker (bge-reranker-base) then scores them against the original question, and at most 10 passages within 2500 tokens are kept. A question is missed when no kept passage holds the labelled phrase (all phrases for 3 questions of the first set).

- **Plain keyword search:** BM25, a standard keyword ranking, with English word stemming.
- **Best free search:** BM25 with a word list that maps everyday words to legal words, a Portuguese-stemmed keyword list for Portuguese questions, and a small multilingual embedding model (multilingual-e5-small), merged by rank.
- **Rewrite:** BM25 with the question and BM25 with one rewrite of it, merged by rank. This method decided the result.
- **Rewrite with free search:** the free lists for both the question and the rewrite.

The free method and the rewrite prompt were chosen on 135 development questions of our own, before the test questions were searched. The word list was not changed afterwards. The rewrite model was gemini-4-neon-medium, called through the Antigravity command line tool; it saw only the prompt and the question.

**Statistics.** Intervals for a share are exact Clopper-Pearson 95% intervals. Two methods are compared on the same questions with a one-sided exact McNemar test, and with a one-sided sign-flip test that treats all questions about one clause as one unit (100,000 random patterns). The interval of a difference is conditional on the number of questions on which the two methods disagree and ignores clauses, so it is narrower than the real uncertainty.

## 5. Results

### 5.1 First set, 75 GDPR questions

| Method | Missed | 95% interval | Right passage not among the 20 | Among the 20, lost later |
|---|---|---|---|---|
| Plain keyword search | 58 | 66.2 to 86.2% | 58 | 0 |
| Best free search | 50 | 54.8 to 77.1% | 49 | 1 |
| Rewrite | 15 | 11.6 to 30.8% | 4 | 11 |
| Rewrite with free search | 18 | 14.9 to 35.3% | 1 | 17 |

The rewrite against the best free search: 35 gains, 0 losses, a difference of 46.7 points (37.3 to 46.7), better on 22 clauses, worse on none, equal on 22. McNemar p below 0.0000001; sign-flip p 0.00001, the smallest value the number of patterns allows. The median rewrite call took 14.4 seconds.

### 5.2 Second set, 98 questions on five laws

| Method | Missed | 95% interval | Right passage not among the 20 | Among the 20, lost later |
|---|---|---|---|---|
| Plain keyword search | 62 | 52.9 to 72.8% | 60 | 2 |
| Best free search | 55 | 45.7 to 66.1% | 50 | 5 |
| Rewrite | 23 | 15.5 to 33.1% | 12 | 11 |
| Rewrite with free search | 27 | 19.0 to 37.5% | 9 | 18 |

The rewrite against the best free search: 33 gains, 1 loss, a difference of 32.7 points (24.1 to 34.6), better on 33 clauses, worse on 1, equal on 63. McNemar p below 0.0000001; sign-flip p 0.00001. The median rewrite call took 16.8 seconds.

### 5.3 By group, second set

These counts describe the data. No test was run on them.

| Group | Questions | Plain | Best free | Rewrite | Rewrite with free | Gains | Losses |
|---|---|---|---|---|---|---|---|
| NIS2 | 19 | 17 | 18 | 5 | 8 | 13 | 0 |
| CRA | 19 | 12 | 12 | 4 | 5 | 8 | 0 |
| AI Act | 20 | 11 | 10 | 3 | 4 | 7 | 0 |
| Portuguese laws | 40 | 22 | 15 | 11 | 10 | 5 | 1 |
| English | 58 | 40 | 40 | 12 | 17 | 28 | 0 |
| Asked by a person (CRA) | 15 | 8 | 9 | 3 | 4 | 6 | 0 |
| Written by a model | 83 | 54 | 46 | 20 | 23 | 27 | 1 |

Miss counts are under each method name; gains and losses are the rewrite against the best free search. Language and law go together in this set, so their effects cannot be told apart. Looking at the two Portuguese laws apart was not planned: Decree-Law 125/2025 (17 questions) 8 missed by the free search and 5 by the rewrite; Regulation 756/2026 (23 questions) 7 and 6.

### 5.4 Asking for the rewrite only when needed

On the first set, the rewrite was requested only when the reranker's best score after a first search fell below a threshold chosen on the development questions. After plain keyword search it missed 18 questions with 64 calls instead of 75. After the free search it made 19 calls but missed 35. Neither gave the gain of always rewriting at a much lower cost.

## 6. Limits

- Only search was measured. Better search may not give better answers.
- The free methods used small embedding models. A larger model might close much of the gap; that was not tested.
- Of the 98 questions in the second set, 83 were written by a model, by the same process that wrote their labels. They are not independent evidence of how people ask.
- No lawyer checked the labels, and models alone checked 31 of 75 in the first set and all 98 in the second. The sets have 31 and 38 labels marked unsure.
- One rewrite model, on one date. It may know well-known laws such as the GDPR by heart, so the gain could be smaller on documents it has not seen.
- On the Portuguese laws the gain is small: 11 missed against 15 of 40.
- A passage that answers a question but is not labelled counts as a miss.
- The searched collection held 85 theses and papers that are not listed here, so running the methods on the public laws alone will give somewhat different counts.
- The real questions come from few places: mostly one question site for the GDPR and one project for the CRA.
- The question texts are not published, so others can check the counts but cannot rerun the same questions from this repository alone. The links allow the person-asked questions to be read at their source.

## 7. Reproducing the numbers

```
uv run python study/recompute.py --check
```

The script reads [study/results](../study/results) and prints every count, interval and p value above, except the two call times. Terms for the sources are in [data-and-licences.md](data-and-licences.md).
