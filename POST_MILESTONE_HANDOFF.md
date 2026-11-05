# Post-milestone — Gap filling + cited answer generation (Dattathreya)

Branch: `stage4-set-selection` (uncommitted continuation after Stage 4) · Date: 2026-11-04

## 1. Scope and status

This implements the remaining work assigned to Dattathreya in the original proposal:

| Work | Implementation | Status |
|---|---|---|
| Gap detection | One cached Claude review of the selected top-5 evidence | **923-question val run complete** |
| Targeted follow-up | One bounded query, BM25+dense top-10, RRF merge | implemented |
| Candidate feedback | New candidates scored by pinned BGE; full union reselected with MMR | implemented |
| Answer prompt | Strict JSON, inline paragraph citations, explicit unanswerable behavior | implemented |
| Answer generation | Batch/sync runner with full paper/section/support provenance | **923 cited answers complete** |
| Answer evaluation | Official QASPER token F1, best annotator, breakdown by answer type | **complete** |
| Caching | Existing exact-request SQLite LLM cache plus Stage 3 BGE pair cache | reused |
| Cost tracking | Existing tags/usage summary; cost estimator now measures the real gap-review prompt | done |
| Tests | Parsers, candidate merge, official scoring, all prior tests | **61 passing** |

The three-question synchronous smoke test completed successfully before the full discounted Batch API runs. The full validation experiment generated gap decisions and cited answers for all 923 questions, with no missing predictions.

## 2. Files added or changed

| File | Purpose |
|---|---|
| `src/llm/prompts.py` | Production strict-JSON gap-review and cited-answer prompts |
| `src/llm/parsing.py` | JSON recovery, gap/citation validation, bounded formatting repair, citation stripping |
| `src/selection/gap_fill.py` | Deterministic follow-up RRF union while preserving original candidates |
| `src/eval/answers.py` | Official QASPER answer conversion, SQuAD normalization, token F1, annotator max, type breakdown |
| `scripts/run_gap_fill.py` | End-to-end bounded feedback retrieval and reselection |
| `scripts/generate_answers.py` | Cached/batched cited answer generation with complete support provenance |
| `scripts/evaluate_answers.py` | Answer F1 on the existing answerable evaluation subset |
| `scripts/estimate_cost.py` | Measures the actual gap-review prompt rather than treating gap filling as a second answer call |
| `tests/test_post_milestone.py` | Offline contract tests |
| `Makefile`, `README.md` | `gap-fill`, `answers`, and `answer-eval` targets |

## 3. Gap-filling design

The feedback loop is deliberately bounded to one step:

1. Review the system's selected top five paragraphs.
2. Return strict JSON: `missing`, one targeted `query` or null, and a short `reason`.
3. If there is a gap, retrieve top 10 from per-paper BM25 and MiniLM using only that follow-up query.
4. Fuse the two follow-up lists with the fixed Stage 3 RRF constant.
5. Append only candidates not already in Stage 3's full union.
6. Score only those new candidates with the pinned BGE cross-encoder against the original question.
7. Reselect the expanded union with the tune-selected MMR configuration (λ=1.0 by default).
8. Stop. The LLM cannot issue a second query.

This design preserves paper isolation, the final evidence budget, Stage 3's existing logits, exact-request LLM caching, and resumable BGE scoring. A `missing=false` response makes no retrieval call and reproduces the input BGE ordering at λ=1.0.

## 4. Answer-generation contract

The answer model receives the final five numbered paragraphs and must return:

```json
{"answer": "The method uses QASPER [1] and MuSiQue [3].", "citations": [1, 3]}
```

Validation requires:

- exactly the `answer` and `citations` fields;
- a nonempty answer;
- unique, in-range, one-based citations;
- exact agreement between inline markers and the citation array;
- no citations when the answer is `Unanswerable.`.

Malformed structured outputs are retried only for the affected questions at larger output budgets. If the final response contains a usable plain-text answer and in-range markers but still ignores the JSON contract, a deterministic formatter recovers it; this occurred for 3 of 923 answers. It never invents a paragraph number.

Each saved prediction contains the question and paper IDs, answer, citation numbers, cited chunk IDs, section names, and each supporting paragraph in full.

## 5. Evaluation

`scripts/evaluate_answers.py` implements the contract from AllenAI's [official QASPER evaluator](https://github.com/allenai/qasper-led-baseline/blob/main/scripts/evaluator.py):

- extractive spans are joined with `, `;
- free-form and boolean answers use the official representations;
- answers receive SQuAD-style normalized token F1;
- the maximum F1 over annotators is used;
- F1 is reported overall and for extractive, abstractive, boolean, and unanswerable answers.

Inline evidence citations are removed before answer scoring. Evaluation reads references directly from the official raw JSON and filters them to the same processed answerable question IDs, so the retrieval data contract does not change.

## 6. Reproduction commands

First validate a few synchronous calls after the project key is placed in `.env`:

```bash
.venv/bin/python -m scripts.run_gap_fill --split val --limit 3 --sync
.venv/bin/python -m scripts.generate_answers \
  --split val --run runs/gap_fill_val_first3.jsonl --limit 3 --sync
.venv/bin/python -m scripts.evaluate_answers --split val --partial \
  --predictions results/answers_gap_fill_val_first3.jsonl
make llm-usage
```

Then run the full discounted pipeline after confirming the shared budget:

```bash
make gap-fill       # Batch API gap reviews, targeted retrieval, BGE/MMR, retrieval metrics
make answers        # Batch API cited answers
make answer-eval    # official answer F1 overall and by type
make llm-usage      # calls, tokens, and actual cached cost by tag
```

Exact replay after the caches are shared:

```bash
LLM_OFFLINE=1 .venv/bin/python -m scripts.run_gap_fill \
  --split val --offline --rerank-cache-only
LLM_OFFLINE=1 .venv/bin/python -m scripts.generate_answers --split val --offline
make answer-eval
```

## 7. Outputs after execution

| Artifact | Contents |
|---|---|
| `runs/gap_fill_val.jsonl` | Expanded-union ranking in the standard run format |
| `results/gap_fill_feedback_val.jsonl` | Gap decision, query/reason, added candidates, final top five |
| `results/gap_fill_val_metadata.json` | Gap rate, new-candidate count, model/cache configuration and usage |
| `results/gap_fill_val.json` | Existing retrieval metrics after `scripts.evaluate` |
| `results/answers_gap_fill_val.jsonl` | Cited answers and complete support provenance |
| `results/answers_gap_fill_val_metadata.json` | Source run, evidence budget, LLM mode and usage |
| `results/answers_gap_fill_val_answer_eval.json` | Official answer F1 and answer-type breakdown |
| `cache/llm.sqlite` | Cached `gap-review` and `answer-generation` calls |
| `cache/rerank.sqlite` | Newly scored original-question/candidate pairs |

## 8. Full-validation results

### Gap filling and retrieval

- Claude flagged a missing information need for 446/923 questions (48.3%).
- Follow-up retrieval added 471 candidate occurrences; BGE scored 470 unique new pairs.
- 30 malformed/truncated gap reviews were retried successfully.
- Overall retrieval after gap filling: Complete Recall@5 0.566, Recall@5 0.637, Hit@5 0.736, and MRR 0.537.
- Multi-evidence: Complete Recall@5 0.161 and Recall@5 0.381.
- Compared with the Stage 3 reranker, top-5 performance is effectively unchanged; Complete Recall@10 changes from 0.702 to 0.703. The bounded feedback step therefore did not materially improve this validation ranking.

### Answer generation

| subset/type | Answer F1 |
|---|---:|
| overall (923) | **0.2794** |
| extractive | 0.3247 |
| abstractive | 0.2252 |
| boolean | 0.0574 |
| unanswerable/none | 0.5173 |

There were 27 first retries, 7 second retries, and 3 deterministic plain-text formatting recoveries. All 923 final rows retain validated, in-range evidence provenance.

### LLM use and cost

Across all full experiments and preliminary smoke calls, the cache records 1,952 calls, 2,514,283 input tokens, 430,426 output tokens, and **$0.2351 total cost**. The full answer batches and retries cost about $0.1017; the full gap-review batches and retries cost about $0.1260. Every response is now replayable from `cache/llm.sqlite` without new API calls.

## 9. Safety and reproducibility checks

- Every candidate remains within the question's paper.
- The LLM returns a query but cannot directly inject a paragraph ID.
- Only one feedback query is permitted.
- Existing Stage 3 logits are reused; only genuinely new candidates invoke BGE.
- Prompt/model/effort changes invalidate the LLM cache automatically.
- Model/input/configuration changes invalidate the BGE cache automatically.
- `--offline` forbids missing LLM requests; `--rerank-cache-only` independently forbids missing BGE scores.
- Batch calls retain input order. Malformed structured outputs are isolated and retried rather than rerunning successful calls.
- The final evidence budget remains five for QA and standard k-prefix rankings remain available for retrieval evaluation.

## 10. Remaining work

The QASPER post-milestone implementation and full validation runs are complete. Remaining integration work is to review the uncommitted branch changes, share the ignored SQLite caches if exact offline LLM/BGE replay is required, and incorporate the results above into the final report.

MuSiQue remains a separate benchmark integration and is not silently included in this QASPER post-milestone module.
