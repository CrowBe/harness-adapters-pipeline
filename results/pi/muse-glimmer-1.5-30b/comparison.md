# gBench Comparison Report (`pi`)

- **Generated:** `2026-12-21T11:46:02.896171+00:00`
- **Endpoint:** `http://169.254.188.150:8000/v1`
- **Baseline model:** `meta-models/Muse-Glimmer-1.5-30B`
- **Adapted model:** `CrowBe/Muse-Glimmer-1.5-30B-pi-GGUF-s06`
- **Publish Gate Recommendation:** **REVIEW_BEFORE_PUBLISH**

| Benchmark | Metric | Baseline | Adapted | Delta | Delta % | Status (Base / Adapted) |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `eval:golden_set` | `score` | 1.50 | 1.50 | +0.00 | +0.0% | failed / failed |
| `eval:gorilla_apibench` | `score` | 66.67 | 33.33 | -33.34 | -50.0% | ok / ok |
| `eval:t_eval` | `score` | 82.81 | 85.53 | +2.72 | +3.3% | ok / ok |
