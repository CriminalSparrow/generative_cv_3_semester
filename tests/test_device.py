"""Device priority and overrides without requiring accelerator hardware."""

import json
import sys

import pytest
import torch

from diffdistill import baseline, cli, metrics, runtime


def availability(monkeypatch, *, cuda=False, mps=False, cuda_count=2):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: cuda_count)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [
        (True, True, "cuda:0"),
        (True, False, "cuda:0"),
        (False, True, "mps"),
        (False, False, "cpu"),
    ],
)
@pytest.mark.parametrize("requested", [None, "auto"])
def test_automatic_device_priority(
    monkeypatch, cuda, mps, expected, requested
):
    availability(monkeypatch, cuda=cuda, mps=mps)
    assert str(runtime.device(requested)) == expected
    assert str(runtime.device()) == expected


@pytest.mark.parametrize(
    ("requested", "expected"),
    [
        ("cpu", "cpu"),
        ("cpu:0", "cpu"),
        ("mps", "mps"),
        ("mps:0", "mps"),
        ("cuda", "cuda:0"),
        ("cuda:1", "cuda:1"),
        (torch.device("cpu"), "cpu"),
    ],
)
def test_explicit_device_is_honored(monkeypatch, requested, expected):
    availability(monkeypatch, cuda=True, mps=True)
    assert str(runtime.device(requested)) == expected


@pytest.mark.parametrize("requested", ["cuda", "cuda:1", "mps"])
def test_unavailable_explicit_device_does_not_silently_change(
    monkeypatch, requested
):
    availability(monkeypatch)
    with pytest.raises(RuntimeError, match="unavailable"):
        runtime.device(requested)


@pytest.mark.parametrize("requested", ["cuda:2", "mps:1", "cpu:1", "meta"])
def test_invalid_backend_or_index_rejected(monkeypatch, requested):
    availability(monkeypatch, cuda=True, mps=True)
    with pytest.raises(ValueError):
        runtime.device(requested)


def test_mps_fallback_environment_does_not_block_selection(monkeypatch):
    availability(monkeypatch, mps=True)
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    assert runtime.device().type == "mps"


def test_cpu_only_selection_supports_real_tensor_operations(monkeypatch):
    availability(monkeypatch)
    target = runtime.device()
    values = torch.tensor([1.0, 2.0], device=target)
    assert values.square().sum().item() == 5
    runtime.synchronize(target)


def test_cuda_synchronization_uses_selected_device_index(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "synchronize", calls.append)
    runtime.synchronize(torch.device("cuda:1"))
    assert calls == [torch.device("cuda:1")]


@pytest.fixture
def cli_config(tmp_path):
    path = tmp_path / "config.json"
    config = {
        "device": "auto",
        "num_samples": 32,
        "timing_batch_size": 32,
        "batch_size": 8,
        "output": "unused-output",
    }
    path.write_text(json.dumps(config))
    return path


def test_cli_generator_override_reaches_sampling_config(
    monkeypatch, cli_config
):
    configs = []
    monkeypatch.setattr(baseline, "run", configs.append)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "diffdistill",
            "baseline",
            "--config",
            str(cli_config),
            "--device",
            "cuda:1",
        ],
    )
    cli.main()
    assert configs[0]["device"] == "cuda:1"


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ([], "auto"),
        (["--device", "cpu"], "cpu"),
        (["--device", "cpu", "--metric-device", "cuda:1"], "cuda:1"),
    ],
)
def test_cli_metric_default_and_override(
    monkeypatch, cli_config, arguments, expected
):
    calls = []
    monkeypatch.setattr(metrics, "evaluate", lambda *args: calls.append(args))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "diffdistill",
            "fid",
            "--config",
            str(cli_config),
            *arguments,
        ],
    )
    cli.main()
    assert calls == [("unused-output", "data/cifar10-test", expected)]
