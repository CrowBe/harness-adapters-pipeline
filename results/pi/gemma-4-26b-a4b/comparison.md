# gBench Comparison Report (`pi`)

- **Generated:** `2026-12-23T09:12:05.498480+00:00`
- **Endpoint:** `http://169.254.188.150:8000/v1`
- **Baseline model:** `google/gemma-4-26B-A4B-it`
- **Adapted model:** `CrowBe/Gemma-4-26B-A4B-it-pi-GGUF`
- **Publish Gate Recommendation:** **REVIEW_BEFORE_PUBLISH**

| Benchmark | Metric | Baseline | Adapted | Delta | Delta % | Status (Base / Adapted) |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `eval:golden_set` | `score` | 86.67 | 80.00 | -6.67 | -7.7% | failed / failed |
| `eval:gorilla_apibench` | `score` | 16.67 | 16.67 | +0.00 | +0.0% | ok / ok |
| `eval:t_eval` | `score` | 92.65 | 80.90 | -11.75 | -12.7% | ok / ok |
