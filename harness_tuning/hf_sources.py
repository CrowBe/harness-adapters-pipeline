"""Hugging Face Hub dataset fetchers for harness-hub manifests and public harness traces."""

from __future__ import annotations

import json
import os
import random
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
    max_file_bytes: int | None = None,
    sample_seed: int | None = None,
) -> list[Path]:
    """Download `.jsonl` trace files directly from a public HF dataset repository."""
    token = _resolve_token()
    api = HfApi(token=token)
    total_jsonl = 0
    try:
        info = api.repo_info(repo_id=repo_id, repo_type="dataset", files_metadata=True)
        jsonl_siblings = [
            s for s in (info.siblings or []) if s.rfilename.endswith(".jsonl")
        ]
        total_jsonl = len(jsonl_siblings)
        all_files = sorted(
            s.rfilename
            for s in jsonl_siblings
            if (s.size is None or s.size > 0)
            and (max_file_bytes is None or (s.size or 0) <= max_file_bytes)
        )
    except Exception as exc:  # noqa: BLE001
        print(
            f"[warn] repo_info(files_metadata=True) failed for {repo_id} ({exc}); "
            "falling back to list_repo_files without size filtering.",
            flush=True,
        )
        all_files = sorted(
            f for f in api.list_repo_files(repo_id=repo_id, repo_type="dataset") if f.endswith(".jsonl")
        )
        total_jsonl = len(all_files)

    if max_file_bytes is not None:
        print(
            f"[hf] {repo_id}: {len(all_files)}/{total_jsonl} .jsonl file(s) matched "
            f"max_file_bytes={max_file_bytes} ({max_file_bytes // 1024} KiB).",
            flush=True,
        )
    else:
        print(f"[hf] {repo_id}: {len(all_files)} .jsonl file(s) available.", flush=True)

    if max_files is not None and max_files > 0 and len(all_files) > max_files:
        if sample_seed is not None:
            all_files = sorted(random.Random(sample_seed).sample(all_files, max_files))
            print(
                f"[hf] Sampled {len(all_files)} file(s) deterministically from {repo_id} (seed={sample_seed}).",
                flush=True,
            )
        else:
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
