# `pi` Codemode Benchmark Comparison

| Metric | muse-glimmer-base-high | muse-glimmer-pi-v2 | muse-glimmer-base-low | muse-glimmer-pi-v2-low |
| :--- | :---: | :---: | :---: | :---: |
| Tasks Passed | 13/14 (92.9%) | 14/14 (100.0%) | 14/14 (100.0%) | 13/14 (92.9%) |
| Unseen MCP Pass Rate | 100.0% | 100.0% | 100.0% | 100.0% |
| Unseen Repo Pass Rate | 100.0% | 100.0% | 100.0% | 66.7% |
| Codemode Adoption | 71.4% | 71.4% | 71.4% | 71.4% |
| `api()` Discovery Rate | 71.4% | 71.4% | 71.4% | 71.4% |
| Parallel Batching Rate | 50.0% | 50.0% | 50.0% | 50.0% |
| Direct Hidden-MCP Violations (tasks) | 0 | 0 | 0 | 0 |
| Sandbox Errors (tasks / total) | 1 / 1 | 3 / 5 | 2 / 2 | 3 / 5 |
| Node-API Violations (tasks) | 0 | 0 | 0 | 0 |
| Median Turns (all / passed) | 6.0 / 6.0 | 5.0 / 5.0 | 4.5 / 4.5 | 5.0 / 5.0 |
| Median Output Tok (all / passed) | 1196.5 / 1205.0 | 1325.5 / 1325.5 | 795.0 / 795.0 | 835.5 / 895.0 |
| Median Wall Time s (all / passed) | 84.13 / 81.23 | 97.34 / 97.34 | 60.52 / 60.52 | 64.34 / 64.76 |

## Per-Category Pass Rate

| Category | muse-glimmer-base-high | muse-glimmer-pi-v2 | muse-glimmer-base-low | muse-glimmer-pi-v2-low |
| :--- | :---: | :---: | :---: | :---: |
| `failure_recovery` | 2/2 (100%) | 2/2 (100%) | 2/2 (100%) | 2/2 (100%) |
| `large_output_filter` | 2/2 (100%) | 2/2 (100%) | 2/2 (100%) | 2/2 (100%) |
| `mcp_fanout` | 3/3 (100%) | 3/3 (100%) | 3/3 (100%) | 3/3 (100%) |
| `repo_batch_edit` | 3/3 (100%) | 3/3 (100%) | 3/3 (100%) | 2/3 (67%) |
| `repo_mcp_synthesis` | 1/2 (50%) | 2/2 (100%) | 2/2 (100%) | 2/2 (100%) |
| `stateful_store` | 2/2 (100%) | 2/2 (100%) | 2/2 (100%) | 2/2 (100%) |
