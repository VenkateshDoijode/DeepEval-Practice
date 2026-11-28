# 🚀 DeepEval Evaluation Results

## ❌ FAIL - free_checking_partial

<details><summary><b>View Test Case Data</b></summary>

- **Input:** Does the bank offer free checking?
- **Actual Output:** We offer free checking with direct deposit. Your account also earns 10% cashback on groceries.

</details>


### Metrics

| Status | Metric | Score | Threshold | Reason |
|:---:|:---|:---:|:---:|:---|
| ✅ | **relevancy** | 0.75 | 0.70 | [heuristic demo] covers 3/4 question terms |
| ❌ | **correctness** | 0.50 | 0.70 | [heuristic demo] token F1 vs expected output |
| ❌ | **hallucination** | 0.50 | 0.70 | [heuristic demo] 1/2 sentences supported |
| ❌ | **faithfulness** | 0.50 | 0.70 | [heuristic demo] 1/2 sentences supported |

---

## Aggregate Metrics

| Metric | Average Score | Pass Rate | Total |
|:---|:---:|:---:|:---:|
| **relevancy** | 0.75 | 100.00% | passed=1 | failed=0 | 1 |
| **correctness** | 0.50 | 0.00% | passed=0 | failed=1 | 1 |
| **hallucination** | 0.50 | 0.00% | passed=0 | failed=1 | 1 |
| **faithfulness** | 0.50 | 0.00% | passed=0 | failed=1 | 1 |

---
