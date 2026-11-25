"""Hugging Face Hub dataset fetchers for harness-hub manifests and public harness traces."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download


def _resolve_token() -> str | None:
    return os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN") or None


def fetch_harness_hub_manifest_files(
    manifest_repo: str,
    manifest_file: str,
    allowed_repos: list[str],
    cache_dir: Path,
    max_files: int | None = None,
) -> list[Path]:
    """
    Download `sources.json` from a harness-hub dataset (e.g. `harness-hub/traj2envs-rl`),
    filter to trace files belonging to `allowed_repos`, and download them locally.
    """
    token = _resolve_token()
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(
        hf_hub_download(
            repo_id=manifest_repo,
            filename=manifest_file,
            repo_type="dataset",
            token=token,
        )
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    allowed = set(allowed_repos)

    targets: list[tuple[str, str]] = []
    for uri in manifest.get("files", []):
        if not isinstance(uri, str) or not uri.startswith("hf://datasets/"):
            continue
        rel = uri[len("hf://datasets/") :]
        parts = rel.split("/")
        if len(parts) < 3:
            continue
        repo_id = f"{parts[0]}/{parts[1]}"
        file_path = "/".join(parts[2:])
        if allowed and repo_id not in allowed:
            continue
        if not file_path.endswith(".jsonl"):
            continue
        targets.append((repo_id, file_path))

    if max_files is not None and max_files > 0:
        targets = targets[:max_files]

    print(
        f"[hf] Fetching {len(targets)} trace file(s) referenced by {manifest_repo}/{manifest_file} "
        f"(repos: {sorted({r for r, _ in targets})})",
        flush=True,
    )

    downloaded: list[Path] = []
    for idx, (repo_id, file_path) in enumerate(targets, start=1):
        local_dest = cache_dir / repo_id.replace("/", "__") / file_path
        if local_dest.exists() and local_dest.stat().st_size > 0:
            downloaded.append(local_dest)
            continue
        local_dest.parent.mkdir(parents=True, exist_ok=True)
        cached = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=file_path,
                repo_type="dataset",
                token=token,
            )
        )
        # Copy/symlink into deterministic raw cache path so source attribution stays clean
        local_dest.write_bytes(cached.read_bytes())
        downloaded.append(local_dest)
        if idx % 25 == 0 or idx == len(targets):
            print(f"[hf] Downloaded {idx}/{len(targets)} files ...", flush=True)

    return downloaded


def fetch_hf_dataset_jsonl_files(
    repo_id: str,
    cache_dir: Path,
    max_files: int | None = None,
) -> list[Path]:
    """Download `.jsonl` trace files directly from a public HF dataset repository."""
    token = _resolve_token()
    api = HfApi(token=token)
    all_files = sorted(
        f for f in api.list_repo_files(repo_id=repo_id, repo_type="dataset") if f.endswith(".jsonl")
    )
    if max_files is not None and max_files > 0:
        all_files = all_files[:max_files]

    print(f"[hf] Fetching {len(all_files)} JSONL file(s) from dataset repo {repo_id} ...", flush=True)
    downloaded: list[Path] = []
    repo_cache = cache_dir / repo_id.replace("/", "__")
    repo_cache.mkdir(parents=True, exist_ok=True)

    for idx, file_path in enumerate(all_files, start=1):
        local_dest = repo_cache / file_path
        if local_dest.exists() and local_dest.stat().st_size > 0:
            downloaded.append(local_dest)
            continue
        local_dest.parent.mkdir(parents=True, exist_ok=True)
        cached = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=file_path,
                repo_type="dataset",
                token=token,
            )
        )
        local_dest.write_bytes(cached.read_bytes())
        downloaded.append(local_dest)
        if idx % 25 == 0 or idx == len(all_files):
            print(f"[hf] Downloaded {idx}/{len(all_files)} files from {repo_id} ...", flush=True)

    return downloaded


def fetch_configured_hf_sources(
    harness_cfg: dict[str, Any],
    cache_dir: Path,
    max_files: int | None = None,
) -> list[Path]:
    """Fetch default harness-hub manifest traces configured in `configs/harnesses/<name>.yaml`."""
    hf_cfg = harness_cfg.get("dataset", {}).get("hf_sources", {})
    manifest_cfg = hf_cfg.get("harness_hub_manifest")
    if not manifest_cfg:
        raise ValueError("No `dataset.hf_sources.harness_hub_manifest` configured in harness YAML.")

    return fetch_harness_hub_manifest_files(
        manifest_repo=manifest_cfg["repo_id"],
        manifest_file=manifest_cfg.get("manifest_file", "sources.json"),
        allowed_repos=manifest_cfg.get("allowed_repos", []),
        cache_dir=cache_dir,
        max_files=max_files,
    )
