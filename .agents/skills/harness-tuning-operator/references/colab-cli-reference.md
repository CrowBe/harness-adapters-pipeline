# Colab CLI (`google-colab-cli`) Operator Reference

Distilled from upstream [`googlecolab/google-colab-cli`](https://github.com/googlecolab/google-colab-cli) (`skills/colab-operator/SKILL.md` and `README.md`).

## Installation (macOS & Linux)
```bash
uv tool install google-colab-cli
# or: pip install google-colab-cli
```

## Mental Model
- **A session == a live Jupyter kernel on a rented VM.** `colab new` allocates a billable VM; `colab stop` releases it.
- **Kernel state persists across `colab exec` calls in the same session.** `colab stop` or `colab restart-kernel` resets it.
- **Default remote working directory is `/content`.** Prefer absolute paths (`/content/...`) for remote file operations.
- **`colab` is fire-and-forget.** Each invocation authenticates, executes one command, and exits.

## Authentication (Most Common Blocker)
- Global flag `--auth={oauth2,adc}` goes **before** the subcommand (default: `oauth2`).
- **Headless / Agent-friendly ADC (`--auth=adc`)**: Re-mint ADC with all four required scopes:
  ```bash
  gcloud auth application-default login \
      --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
  ```
  Then invoke as `colab --auth=adc sessions`, `colab --auth=adc run ...`.
- **Interactive OAuth2 (default)**: First `colab <cmd>` opens browser consent and caches credentials in OS keyring (macOS Keychain / Linux Secret Service).
- **Debug auth in one shot**:
  ```bash
  colab whoami        # Prints active email, scopes, audience, expiry
  colab sessions      # Read-only check of active server assignments
  ```
- **CRITICAL**: Never run `colab auth` to fix CLI 401/403 errors. `colab auth` injects *VM-side* GCP credentials into a running kernel (for BigQuery/GCS) and requires an interactive TTY.

## Ephemeral One-Shot Jobs (`colab run`) — Preferred for This Pipeline
```bash
# CPU runtime (default when --gpu / --tpu is omitted; there is NO --cpu flag!)
colab run script.py [args...]

# GPU runtime (supported --gpu: T4, L4, G4, H100, A100; optional --high-mem)
colab run --gpu A100 script.py [args...]

# Keep VM alive after exit for debugging (remember to `colab stop` afterward!)
colab run --gpu A100 --keep -s debug-run script.py [args...]
```
- **Lifecycle**: `colab run` = `new` + `exec` + `stop` in one command. Tears down the VM automatically even if the script raises an exception (unless `--keep` is set).
- **Exit codes propagate**: `sys.exit(0)` -> `0`, `sys.exit(N)` -> `N`, uncaught exception -> non-zero.
- **Stream separation**: `[colab] ...` status chatter goes to **stderr**; script output goes to **stdout**.
- **Pre-allocation check**: Nonexistent script paths fail before allocating any VM.
- **Passing secrets/env vars**: Store `HF_TOKEN` in Colab Secrets (`google.colab.userdata`) or pass via `--env HF_TOKEN="$HF_TOKEN"` on `colab exec` / environment wrapper; never hardcode tokens in tracked scripts.

## Named Session Management (If Debugging)
```bash
colab new -s <name> [--gpu A100] [--high-mem]
colab exec -s <name> -f script.py
colab ssh -s <name> -- 'nvidia-smi'
colab status -s <name>
colab log -s <name> -n 30
colab log -s <name> -o run_summary.ipynb
colab url -s <name> --open
colab stop -s <name>       # ALWAYS stop named sessions when done!
```

## Critical Pitfalls & Recovery
1. **Unrecognized `--gpu` silently falls back to `A100`.** Double-check spelling (`T4`, `L4`, `G4`, `H100`, `A100`). A `400` error on `colab new`/`run` with a GPU means no quota/entitlement for that accelerator tier.
2. **Never run interactive commands from an agent**: `colab repl`, bare `colab ssh` (without `-- CMD`), `colab auth`, and `colab drivemount` require a TTY and will hang or allocate an idle billable VM.
3. **Parallel agent isolation**: Pass global `--config /tmp/agent.json` before the subcommand so local session state (`~/.config/colab-cli/sessions.json`) doesn't collide.
4. **Orphan/pruned VMs**: Run `colab sessions` to list active server assignments and auto-prune stale local records (`[?]` indicates server-side orphans — stop them if unused).
5. **Wedged kernel**: `colab restart-kernel -s <name>` resets the kernel while keeping the VM, or `colab stop -s <name>` to release completely.
6. **Self-discovery**: `colab skill` and `colab readme` print the installed CLI's latest bundled instructions.
