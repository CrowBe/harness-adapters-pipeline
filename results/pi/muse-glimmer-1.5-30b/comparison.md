# gBench Comparison Report (`pi`)

- **Generated:** `2026-12-25T11:58:51.023293+00:00`
- **Endpoint:** `http://169.254.188.150:8000/v1`
- **Baseline model:** `meta-models/Muse-Glimmer-1.5-30B`
- **Adapted model:** `CrowBe/Muse-Glimmer-1.5-30B-pi-v2-GGUF`
- **Publish Gate Recommendation:** **PUBLISH**

| Benchmark | Metric | Baseline | Adapted | Delta | Delta % | Status (Base / Adapted) |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `eval:golden_set` | `score` | 1.50 | 1.50 | +0.00 | +0.0% | failed / failed |
| `eval:gorilla_apibench` | `score` | 66.67 | 66.67 | +0.00 | +0.0% | ok / ok |
| `eval:t_eval` | `score` | 82.81 | 86.49 | +3.68 | +4.4% | ok / ok |
