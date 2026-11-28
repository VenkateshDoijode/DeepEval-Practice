# llm_testing

A minimal evaluation suite built on the
[deepeval](https://github.com/confident-ai/deepeval) framework. It scores
LLM answers (e.g. a banking chatbot) with four metrics — relevancy,
hallucination, correctness, and faithfulness — and prints a PASS/FAIL
report.

## Layout

```
deepeval_engine.py      runner: loads testdata, runs each case's metrics
metrics/
    relevancy.py        AnswerRelevancyMetric - does the answer address the question?
    hallucination.py    HallucinationMetric   - is it unsupported/contradicted by context?
    correctness.py      GEval "Correctness"   - vs expected_output
    faithfulness.py     FaithfulnessMetric    - grounded in retrieval_context?
test_cases/
    test_*.py           unittest suites (offline; live tests skip without a key)
    stub_judge.py       offline judge double for metric-construction tests
testdata/
    banking_llm_tests.json   10 banking-domain cases
requirements.txt        deepeval + anthropic
```

## Prerequisites

- Python 3.10+
- A judge API key: `ANTHROPIC_API_KEY` (default) or `OPENAI_API_KEY`
  (only needed for a real scoring run — `--check` and the unit tests
  work without any key)

## Setup

```bash
cd llm_testing
python -m venv ../.venv          # one-time: create the virtualenv
../.venv/bin/pip install -r requirements.txt
```

## Configuration

### 1. API key (required for live runs)

The key must come from the environment or a `.env` file — never hardcode it.

```bash
# option A: export it
export ANTHROPIC_API_KEY=sk-ant-...

# option B: put it in llm_testing/.env (gitignored, loaded at startup)
echo 'ANTHROPIC_API_KEY=sk-ant-...' > .env
```

A real environment variable always wins over `.env`. Missing key → the run
fails immediately with `KeyError: 'ANTHROPIC_API_KEY'`, before any case runs.

### 2. Engine settings

Constants at the top of `deepeval_engine.py`:

| Constant | Default | What it does |
|---|---|---|
| `JUDGE` | `"anthropic"` | Judge provider: `"anthropic"` (Claude) or `"openai"` (GPT). |
| `ANTHROPIC_MODEL` | `claude-sonnet-4-5-20250929` | Claude model used as judge. |
| `THRESHOLD` | `0.5` | Default pass/fail cutoff in [0, 1]; a case can override it. |
| `DATA_FILE` | `testdata/banking_llm_tests.json` | Test-data file evaluated by default. |

To switch to OpenAI: set `JUDGE = "openai"` and provide `OPENAI_API_KEY`.

### 3. Test data (`testdata/banking_llm_tests.json`)

A JSON list of cases. Each case:

```json
{
  "name": "balance_inquiry",                     // label for the report
  "input": "What is my checking balance?",       // the question asked
  "actual_output": "Your balance is $1,250.",    // the LLM answer under test
  "expected_output": "The balance is $1,250.",   // reference answer (correctness)
  "context": ["Balance: $1,250."],               // ground truth (hallucination)
  "retrieval_context": ["Balance: $1,250."],     // retrieved docs (faithfulness)
  "metrics": ["relevancy", "correctness", "hallucination", "faithfulness"],
  "threshold": 0.7,                              // optional, per-case
  "should_pass": true                            // expected case outcome
}
```

Rules:

- `input` and `actual_output` are required — every metric reads them.
- A metric only runs if its required fields exist:

  | Metric | Needs |
  |---|---|
  | `relevancy` | `input`, `actual_output` |
  | `correctness` | `expected_output` |
  | `hallucination` | `context` |
  | `faithfulness` | `retrieval_context` |

- `metrics` lists which metrics to run; omit it to run all applicable ones.
- A case **passes** when every metric that ran meets its threshold.
- Unknown metric names or missing `input`/`actual_output` → `ValueError`
  at load time.

## Running

### Dry run (no API key needed)

Shows which metrics would run for each case — a metric is `SKIP`ped when
the case lacks its fields:

```bash
../.venv/bin/python deepeval_engine.py --check
```

### Demo run (no API key, heuristic scores)

Runs the full pipeline offline — console tables plus JSON/HTML/MD
evidence under `results/` — using crude token-overlap scorers in
`offline_scorer.py`. Scores are NOT real judge verdicts (reasons are
labeled `[heuristic demo]`); use it to explore the flow without a key:

```bash
../.venv/bin/python deepeval_engine.py --demo
```

### Live run (calls the judge LLM)

```bash
../.venv/bin/python deepeval_engine.py                  # default data file
../.venv/bin/python deepeval_engine.py --data path/to/other.json
```

Per case, deepeval's `evaluate()` prints a per-metric PASS/FAIL table with
scores and reasons. Exit code: `0` when every case passed, `1` if any
failed (useful in CI).

### Where evidence lands

- `results/<case-name>/test_run_<YYYYMMDD_HHMMSS>.json` — deepeval writes
  the full run evidence here per case: scores, reasons, prompts, and
  hyperparameters. Gitignored.
- `results/<case-name>/<case-name>_<YYYYMMDD_HHMMSS>.html` and `.md` —
  the same per-metric report rendered as an HTML dashboard and a Markdown
  document, written next to the JSON. Gitignored.
- `.deepeval/.latest_run_full.json` — deepeval's rolling snapshot of the
  most recent `evaluate()` call (last case only). Gitignored.

### Unit tests (offline)

```bash
../.venv/bin/python -m unittest discover test_cases
```

Checks metric wiring, loader error paths, and data quality with a stub
judge — no API key needed. Three "live" tests run real judge calls, but
only when `ANTHROPIC_API_KEY` is set (otherwise they skip).

## Troubleshooting

- `KeyError: 'ANTHROPIC_API_KEY'` — set the env var or create `.env`
  (see Configuration). Or run `--check` / the unit tests, which need no key.
- `ValueError: ... unknown metrics` — fix the `metrics` list in the JSON;
  valid names are `relevancy`, `correctness`, `hallucination`, `faithfulness`.
- A metric shows `SKIP missing: context` — the case asks for a metric
  without providing that field; add `context`/`retrieval_context`/
  `expected_output` or remove the metric from the case's list.
