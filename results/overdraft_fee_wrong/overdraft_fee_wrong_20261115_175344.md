# 🚀 DeepEval Evaluation Results

## ❌ FAIL - overdraft_fee_wrong

<details><summary><b>View Test Case Data</b></summary>

- **Input:** What is the overdraft fee?
- **Actual Output:** The overdraft fee is $5 per occurrence. Premium members get free annual trips to Hawaii.

</details>


### Metrics

| Status | Metric | Score | Threshold | Reason |
|:---:|:---|:---:|:---:|:---|
| ✅ | **relevancy** | 1.00 | 0.70 | [heuristic demo] covers 2/2 question terms |
| ❌ | **correctness** | 0.47 | 0.70 | [heuristic demo] token F1 vs expected output |
| ❌ | **hallucination** | 0.50 | 0.70 | [heuristic demo] 1/2 sentences supported |
| ❌ | **faithfulness** | 0.50 | 0.70 | [heuristic demo] 1/2 sentences supported |

---

## Aggregate Metrics

| Metric | Average Score | Pass Rate | Total |
|:---|:---:|:---:|:---:|
| **relevancy** | 1.00 | 100.00% | passed=1 | failed=0 | 1 |
| **correctness** | 0.47 | 0.00% | passed=0 | failed=1 | 1 |
| **hallucination** | 0.50 | 0.00% | passed=0 | failed=1 | 1 |
| **faithfulness** | 0.50 | 0.00% | passed=0 | failed=1 | 1 |

---
