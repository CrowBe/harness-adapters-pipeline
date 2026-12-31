from __future__ import annotations

import datetime as dt
import importlib.util
import json
import random
import re
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "dispatch_minicpm5_colab.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("dispatch_minicpm5_colab", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _cp(args: list[str], returncode: int = 0, stdout: str = "", stderr: str = ""):
    return subprocess.CompletedProcess(args=args, returncode=returncode, stdout=stdout, stderr=stderr)


USAGE_OK = (
    "Current balance: 120.50 compute units\n"
    "Usage rate: 0.00/hr\n"
    "Active assignments: 0\n"
)
SESSIONS_EMPTY = "[colab] No active sessions found on server.\n"


def test_already_complete_exits_0_without_allocating(tmp_path: Path, capsys):
    mod = _load_module()
    status_file = tmp_path / "status.json"
    mock_api = MagicMock()
    mock_api.file_exists.return_value = True

    with (
        patch("huggingface_hub.HfApi", return_value=mock_api),
        patch("subprocess.run") as mock_run,
    ):
        rc = mod.main(["--status-json", str(status_file)])

    assert rc == 0
    assert "[ALREADY_COMPLETE]" in capsys.readouterr().out
    mock_run.assert_not_called()
    data = json.loads(status_file.read_text(encoding="utf-8"))
    assert data["status"] == "ALREADY_COMPLETE"
    assert data["exit_code"] == 0


def test_active_session_exits_74_without_allocating(monkeypatch, tmp_path: Path):
    mod = _load_module()
    monkeypatch.setenv("HF_TOKEN", "hf_super_secret_test_token")
    status_file = tmp_path / "status.json"
    mock_api = MagicMock()
    mock_api.file_exists.return_value = False

    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        if cmd[:2] == ["colab", "usage"]:
            return _cp(
                cmd,
                stdout=(
                    "Current balance: 99.00 compute units\n"
                    "Usage rate: 10.00/hr\n"
                    "Active assignments: 1\n"
                ),
            )
        if cmd[:2] == ["colab", "sessions"]:
            return _cp(
                cmd,
                stdout="[other-job] m-s-abc | Hardware: A100 | Shape: Standard | Variant: GPU\n",
            )
        raise AssertionError(f"Unexpected command: {cmd}")

    with (
        patch("huggingface_hub.HfApi", return_value=mock_api),
        patch("subprocess.run", side_effect=fake_run),
    ):
        rc = mod.main(["--status-json", str(status_file)])

    assert rc == 74
    assert not any(c[:2] == ["colab", "new"] for c in calls)
    data = json.loads(status_file.read_text(encoding="utf-8"))
    assert data["status"] == "ACTIVE_SESSION_EXISTS"
    assert data["exit_code"] == 74


def test_capacity_503_exits_75_single_shot(monkeypatch, tmp_path: Path, capsys):
    mod = _load_module()
    monkeypatch.setenv("HF_TOKEN", "hf_super_secret_test_token")
    status_file = tmp_path / "status.json"
    mock_api = MagicMock()
    mock_api.file_exists.return_value = False

    new_calls: list[tuple[list[str], dict | None]] = []

    def fake_run(cmd, **kwargs):
        if cmd[:2] == ["colab", "usage"]:
            return _cp(cmd, stdout=USAGE_OK)
        if cmd[:2] == ["colab", "sessions"]:
            return _cp(cmd, stdout=SESSIONS_EMPTY)
        if cmd[:2] == ["colab", "new"]:
            new_calls.append((list(cmd), kwargs.get("env")))
            return _cp(cmd, returncode=1, stderr="HTTP 503 Service Unavailable: Cannot connect to GPU")
        raise AssertionError(f"Unexpected command: {cmd}")

    with (
        patch("huggingface_hub.HfApi", return_value=mock_api),
        patch("subprocess.run", side_effect=fake_run),
    ):
        rc = mod.main(["--status-json", str(status_file)])

    assert rc == 75
    assert len(new_calls) == 1
    cmd, env = new_calls[0]
    assert "--gpu" in cmd and "A100" in cmd
    assert env is not None and env.get("COLAB_CLI_ASSIGN_RETRIES") == "1"
    assert "[CAPACITY_503]" in capsys.readouterr().err
    data = json.loads(status_file.read_text(encoding="utf-8"))
    assert data["status"] == "CAPACITY_503"
    assert data["exit_code"] == 75


def test_cpu_dry_run_omits_gpu_no_token_leak_and_stops_on_ssh_failure(monkeypatch, tmp_path: Path):
    mod = _load_module()
    secret = "hf_do_not_leak_this_token_987654"
    monkeypatch.setenv("HF_TOKEN", secret)
    status_file = tmp_path / "status.json"

    calls: list[list[str]] = []
    uploaded_token_mode: int | None = None

    def fake_run(cmd, **kwargs):
        nonlocal uploaded_token_mode
        calls.append(list(cmd))
        # Ensure the raw HF token never leaks into any subprocess argv.
        assert all(secret not in str(arg) for arg in cmd), f"Token leaked in argv: {cmd}"

        if cmd[:2] == ["colab", "usage"]:
            return _cp(cmd, stdout=USAGE_OK)
        if cmd[:2] == ["colab", "sessions"]:
            return _cp(cmd, stdout=SESSIONS_EMPTY)
        if cmd[:2] == ["colab", "new"]:
            assert "--gpu" not in cmd
            return _cp(cmd, stdout="created")
        if cmd[:2] == ["colab", "upload"] and cmd[-1] == mod.REMOTE_TEMP_TOKEN_PATH:
            local_tok = Path(cmd[4])
            uploaded_token_mode = local_tok.stat().st_mode & 0o777
            assert local_tok.read_text(encoding="utf-8").strip() == secret
            return _cp(cmd, stdout="uploaded")
        if cmd[:2] == ["colab", "upload"]:
            return _cp(cmd, stdout="uploaded")
        if cmd[:2] == ["colab", "ssh"] and "03_train_unsloth_colab.py" in " ".join(cmd):
            joined = " ".join(cmd)
            assert "--dry-run-preflight" in joined
            assert "--skip-gguf" in joined
            raise RuntimeError("simulated ssh disconnect")
        if cmd[:2] == ["colab", "ssh"]:
            return _cp(cmd, stdout="ok")
        if cmd[:2] == ["colab", "stop"]:
            return _cp(cmd, stdout="stopped")
        raise AssertionError(f"Unexpected command: {cmd}")

    with (
        patch("huggingface_hub.HfApi") as mock_api_cls,
        patch("subprocess.run", side_effect=fake_run),
    ):
        rc = mod.main(["--cpu-dry-run", "--status-json", str(status_file)])

    mock_api_cls.assert_not_called()
    assert rc == 1
    assert uploaded_token_mode == 0o600
    assert any(c[:2] == ["colab", "stop"] for c in calls)
    # Last command should be `colab sessions` verification after stop.
    assert calls[-1][:2] == ["colab", "sessions"]
    raw_status = status_file.read_text(encoding="utf-8")
    assert secret not in raw_status
    data = json.loads(raw_status)
    assert data["active_sessions_after_stop"] == []


def test_local_dry_run_passes_without_allocating(monkeypatch, tmp_path: Path):
    mod = _load_module()
    monkeypatch.setenv("HF_TOKEN", "hf_local_dry_run_token")
    status_file = tmp_path / "status.json"
    mock_api = MagicMock()
    mock_api.file_exists.return_value = False

    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        if cmd[:2] == ["colab", "usage"]:
            return _cp(cmd, stdout=USAGE_OK)
        if cmd[:2] == ["colab", "sessions"]:
            return _cp(cmd, stdout=SESSIONS_EMPTY)
        raise AssertionError(f"Unexpected command: {cmd}")

    with (
        patch("huggingface_hub.HfApi", return_value=mock_api),
        patch("subprocess.run", side_effect=fake_run),
    ):
        rc = mod.main(["--local-dry-run", "--status-json", str(status_file)])

    assert rc == 0
    assert not any(c[:2] == ["colab", "new"] for c in calls)
    data = json.loads(status_file.read_text(encoding="utf-8"))
    assert data["status"] == "DRY_RUN_OK"
    assert data["skip_gguf"] is True
    assert "--skip-gguf" in data["remote_command"]
    assert "--save-best-lora" in data["remote_command"]


def test_unrecognized_gpu_rejected_by_argparse():
    mod = _load_module()
    with pytest.raises(SystemExit) as exc_info:
        mod.parse_args(["--gpu", "V100"])
    assert exc_info.value.code == 2


def test_include_gguf_drops_skip_flag():
    mod = _load_module()
    args = mod.parse_args(["--include-gguf"])
    assert args.skip_gguf is False
    remote = mod.build_remote_train_args(args, cpu_dry_run=False)
    assert "--skip-gguf" not in remote
    assert "--output-dir" in remote and mod.REMOTE_GPU_OUTPUT_DIR in remote


def test_insufficient_cu_exits_3_without_allocating(monkeypatch):
    mod = _load_module()
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    mock_api = MagicMock()
    mock_api.file_exists.return_value = False

    def fake_run(cmd, **kwargs):
        if cmd[:2] == ["colab", "usage"]:
            return _cp(
                cmd,
                stdout=(
                    "Current balance: 4.25 compute units\n"
                    "Usage rate: 0.00/hr\n"
                    "Active assignments: 0\n"
                ),
            )
        raise AssertionError(f"Unexpected command: {cmd}")

    with (
        patch("huggingface_hub.HfApi", return_value=mock_api),
        patch("subprocess.run", side_effect=fake_run),
    ):
        rc = mod.main([])

    assert rc == 3


def test_missing_hf_token_exits_2(monkeypatch, tmp_path: Path):
    mod = _load_module()
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    mock_api = MagicMock()
    mock_api.file_exists.return_value = False

    with (
        patch("huggingface_hub.HfApi", return_value=mock_api),
        patch("subprocess.run") as mock_run,
    ):
        rc = mod.main([])

    assert rc == 2
    mock_run.assert_not_called()


def test_remote_args_parse_cleanly_in_train_script():
    """Ensure dispatcher remote argv stays 100% compatible with 03_train_unsloth_colab.parse_args."""
    dispatch_mod = _load_module()
    train_path = Path(__file__).resolve().parents[1] / "scripts" / "03_train_unsloth_colab.py"
    spec = importlib.util.spec_from_file_location("train_unsloth_colab_mod", train_path)
    assert spec and spec.loader
    train_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_mod)

    for extra, cpu_dry_run in [([], False), (["--include-gguf"], False), (["--cpu-dry-run"], True)]:
        d_args = dispatch_mod.parse_args(extra)
        remote_argv = dispatch_mod.build_remote_train_args(d_args, cpu_dry_run=cpu_dry_run)
        assert remote_argv[:3] == ["python3", "-u", dispatch_mod.REMOTE_TRAIN_SCRIPT]
        parsed = train_mod.parse_args(remote_argv[3:])
        assert parsed.model_preset == "minicpm5"
        assert parsed.output_dir == (
            dispatch_mod.REMOTE_PREFLIGHT_OUTPUT_DIR if cpu_dry_run else dispatch_mod.REMOTE_GPU_OUTPUT_DIR
        )
        assert parsed.dry_run_preflight is cpu_dry_run


def test_pick_random_window_time_bounds_and_avoids_quarter_hours():
    mod = _load_module()
    rng = random.Random(42)
    now = dt.datetime(2026, 6, 1, 8, 0)
    for _ in range(200):
        t = mod.pick_random_window_time("13:05-15:55", now_local=now, rng=rng)
        assert re.fullmatch(r"\d{2}:\d{2}", t)
        hh, mm = (int(part) for part in t.split(":"))
        total = hh * 60 + mm
        assert (13 * 60 + 5) <= total <= (15 * 60 + 55)
        assert mm % 15 != 0


def test_pick_random_window_time_late_window_prefers_earlier_for_tomorrow():
    mod = _load_module()
    rng = random.Random(123)
    now = dt.datetime(2026, 6, 1, 15, 10)
    now_min = 15 * 60 + 10
    for _ in range(100):
        t = mod.pick_random_window_time("13:05-15:55", now_local=now, rng=rng)
        hh, mm = (int(part) for part in t.split(":"))
        total = hh * 60 + mm
        assert (13 * 60 + 5) <= total < now_min
        assert mm % 15 != 0


def test_pick_random_window_time_early_window_respects_forward_gap():
    mod = _load_module()
    rng = random.Random(999)
    now = dt.datetime(2026, 6, 1, 13, 10)
    now_min = 13 * 60 + 10
    gap_end = now_min + 90  # 14:40
    for _ in range(100):
        t = mod.pick_random_window_time(
            "13:05-15:55",
            now_local=now,
            min_forward_gap_minutes=90,
            rng=rng,
        )
        hh, mm = (int(part) for part in t.split(":"))
        total = hh * 60 + mm
        assert not (now_min <= total < gap_end)
        assert (13 * 60 + 5) <= total <= (15 * 60 + 55)
        assert mm % 15 != 0


@pytest.mark.parametrize(
    "bad_window",
    [
        "",
        "13:05",
        "13:5-15:55",
        "25:00-26:00",
        "13:60-15:00",
        "15:55-13:05",
        "13:05-13:05",
    ],
)
def test_pick_random_window_time_invalid_raises(bad_window: str):
    mod = _load_module()
    with pytest.raises(ValueError):
        mod.pick_random_window_time(bad_window)


def test_jitter_seconds_sleeps_in_gpu_mode_only(monkeypatch, tmp_path: Path, capsys):
    mod = _load_module()
    monkeypatch.setenv("HF_TOKEN", "hf_super_secret_test_token")
    status_file = tmp_path / "status.json"
    mock_api = MagicMock()
    mock_api.file_exists.return_value = False

    def fake_run(cmd, **kwargs):
        if cmd[:2] == ["colab", "usage"]:
            return _cp(cmd, stdout=USAGE_OK)
        if cmd[:2] == ["colab", "sessions"]:
            return _cp(cmd, stdout=SESSIONS_EMPTY)
        if cmd[:2] == ["colab", "new"]:
            return _cp(cmd, returncode=1, stderr="HTTP 503 Service Unavailable")
        raise AssertionError(f"Unexpected command: {cmd}")

    with (
        patch("huggingface_hub.HfApi", return_value=mock_api),
        patch("subprocess.run", side_effect=fake_run),
        patch("time.sleep") as mock_sleep,
    ):
        rc = mod.main(["--jitter-seconds", "55", "--status-json", str(status_file)])

    assert rc == 75
    mock_sleep.assert_called_once()
    slept = mock_sleep.call_args.args[0]
    assert 5.0 <= slept <= 55.0
    assert "[jitter] Sleeping" in capsys.readouterr().out
    data = json.loads(status_file.read_text(encoding="utf-8"))
    assert data["jitter_seconds_applied"] == round(slept, 2)


def test_jitter_seconds_not_applied_in_local_dry_run_or_already_complete(monkeypatch, tmp_path: Path):
    mod = _load_module()
    monkeypatch.setenv("HF_TOKEN", "hf_super_secret_test_token")

    # local-dry-run
    status_dry = tmp_path / "dry.json"
    mock_api = MagicMock()
    mock_api.file_exists.return_value = False

    def fake_run(cmd, **kwargs):
        if cmd[:2] == ["colab", "usage"]:
            return _cp(cmd, stdout=USAGE_OK)
        if cmd[:2] == ["colab", "sessions"]:
            return _cp(cmd, stdout=SESSIONS_EMPTY)
        raise AssertionError(f"Unexpected command: {cmd}")

    with (
        patch("huggingface_hub.HfApi", return_value=mock_api),
        patch("subprocess.run", side_effect=fake_run),
        patch("time.sleep") as mock_sleep,
    ):
        rc_dry = mod.main(["--local-dry-run", "--jitter-seconds", "55", "--status-json", str(status_dry)])

    assert rc_dry == 0
    mock_sleep.assert_not_called()
    assert json.loads(status_dry.read_text(encoding="utf-8"))["jitter_seconds_applied"] == 0.0

    # ALREADY_COMPLETE
    status_done = tmp_path / "done.json"
    mock_api_done = MagicMock()
    mock_api_done.file_exists.return_value = True

    with (
        patch("huggingface_hub.HfApi", return_value=mock_api_done),
        patch("subprocess.run") as mock_run,
        patch("time.sleep") as mock_sleep,
    ):
        rc_done = mod.main(["--jitter-seconds", "55", "--status-json", str(status_done)])

    assert rc_done == 0
    mock_run.assert_not_called()
    mock_sleep.assert_not_called()
    assert json.loads(status_done.read_text(encoding="utf-8"))["jitter_seconds_applied"] == 0.0


def test_next_window_populated_on_capacity_503_and_local_dry_run(monkeypatch, tmp_path: Path, capsys):
    mod = _load_module()
    monkeypatch.setenv("HF_TOKEN", "hf_super_secret_test_token")
    mock_api = MagicMock()
    mock_api.file_exists.return_value = False

    # CAPACITY_503 (75)
    status_503 = tmp_path / "s503.json"

    def fake_run_503(cmd, **kwargs):
        if cmd[:2] == ["colab", "usage"]:
            return _cp(cmd, stdout=USAGE_OK)
        if cmd[:2] == ["colab", "sessions"]:
            return _cp(cmd, stdout=SESSIONS_EMPTY)
        if cmd[:2] == ["colab", "new"]:
            return _cp(cmd, returncode=1, stderr="HTTP 503 Service Unavailable")
        raise AssertionError(f"Unexpected command: {cmd}")

    with (
        patch("huggingface_hub.HfApi", return_value=mock_api),
        patch("subprocess.run", side_effect=fake_run_503),
    ):
        rc_503 = mod.main(["--next-window", "13:05-15:55", "--status-json", str(status_503)])

    assert rc_503 == 75
    out_503 = capsys.readouterr().out
    d_503 = json.loads(status_503.read_text(encoding="utf-8"))
    suggested_503 = d_503["suggested_next_time_of_day"]
    assert re.fullmatch(r"\d{2}:\d{2}", suggested_503)
    assert int(suggested_503.split(":")[1]) % 15 != 0
    assert f"timeOfDay={suggested_503}" in out_503
    assert "window=13:05-15:55" in out_503

    # --local-dry-run (0)
    status_dry = tmp_path / "sdry.json"

    def fake_run_dry(cmd, **kwargs):
        if cmd[:2] == ["colab", "usage"]:
            return _cp(cmd, stdout=USAGE_OK)
        if cmd[:2] == ["colab", "sessions"]:
            return _cp(cmd, stdout=SESSIONS_EMPTY)
        raise AssertionError(f"Unexpected command: {cmd}")

    with (
        patch("huggingface_hub.HfApi", return_value=mock_api),
        patch("subprocess.run", side_effect=fake_run_dry),
    ):
        rc_dry = mod.main(
            ["--local-dry-run", "--next-window", "13:05-15:55", "--status-json", str(status_dry)]
        )

    assert rc_dry == 0
    out_dry = capsys.readouterr().out
    d_dry = json.loads(status_dry.read_text(encoding="utf-8"))
    suggested_dry = d_dry["suggested_next_time_of_day"]
    assert re.fullmatch(r"\d{2}:\d{2}", suggested_dry)
    assert int(suggested_dry.split(":")[1]) % 15 != 0
    assert f"timeOfDay={suggested_dry}" in out_dry


def test_invalid_next_window_and_jitter_exit_2(tmp_path: Path):
    mod = _load_module()
    status_bad_win = tmp_path / "bad_win.json"
    rc_win = mod.main(["--next-window", "25:00-10:00", "--status-json", str(status_bad_win)])
    assert rc_win == 2
    assert json.loads(status_bad_win.read_text(encoding="utf-8"))["status"] == "CONFIG_ERROR"

    status_bad_jit = tmp_path / "bad_jit.json"
    rc_jit = mod.main(["--jitter-seconds", "601", "--status-json", str(status_bad_jit)])
    assert rc_jit == 2
    assert json.loads(status_bad_jit.read_text(encoding="utf-8"))["status"] == "CONFIG_ERROR"
