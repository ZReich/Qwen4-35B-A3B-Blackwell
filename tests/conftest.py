#!/usr/bin/env python3
"""Pytest CLI option registration and fixtures for offline mock or live TensorFold runs."""
from __future__ import annotations

import pathlib
import sys

import pytest

_TESTS_DIR = str(pathlib.Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import runtime_ctx  # noqa: E402
from e2e_client import E2EConfig, TensorFoldClient, normalize_base_url  # noqa: E402
from mock_server import EphemeralMockServer, MockConfig  # noqa: E402


def pytest_addoption(parser: pytest.Parser) -> None:
    grp = parser.getgroup("qwen4-e2e", "Qwen4-35B-A3B-Blackwell E2E options")
    grp.addoption("--base-url", action="store", default="", help="Control A base URL (optional /v1)")
    grp.addoption("--candidate-url", action="store", default="", help="Candidate B base URL for A-B-B-A")
    grp.addoption("--fresh-url", action="store", default="", help="Cache-disabled endpoint URL")
    grp.addoption("--model", action="store", default="", help="Served model ID (auto-discovers if empty)")
    grp.addoption("--api-key", action="store", default="", help="Optional Bearer API key")
    grp.addoption("--platform", action="store", default="", help="Target platform: mock | sm120 | sm121")
    grp.addoption("--power-limit-w", action="store", type=float, default=None, help="GPU power cap in watts")
    grp.addoption("--max-context", action="store", type=int, default=None, help="Override max_model_len")
    grp.addoption("--ssh-host", action="store", default="", help="Optional remote telemetry host alias")
    grp.addoption("--mock-server", action="store_true", default=False, help="Force in-process loopback mock server")


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "live_server: requires a live GPU TensorFold server (--base-url)")
    base = E2EConfig.from_env()
    cli_url = config.getoption("--base-url")
    cli_cand = config.getoption("--candidate-url")
    cli_fresh = config.getoption("--fresh-url")
    cli_model = config.getoption("--model")
    cli_key = config.getoption("--api-key")
    cli_plat = config.getoption("--platform")
    cli_pw = config.getoption("--power-limit-w")
    cli_ctx = config.getoption("--max-context")
    cli_ssh = config.getoption("--ssh-host")
    cli_mock = bool(config.getoption("--mock-server"))

    use_mock = True if cli_mock else (False if cli_url else base.mock_server)
    cfg = E2EConfig(
        base_url=normalize_base_url(cli_url or base.base_url),
        candidate_url=normalize_base_url(cli_cand or base.candidate_url),
        fresh_url=normalize_base_url(cli_fresh or base.fresh_url),
        model=cli_model or base.model,
        api_key=cli_key or base.api_key,
        platform=cli_plat or ("mock" if use_mock else base.platform),
        power_limit_w=cli_pw if cli_pw is not None else base.power_limit_w,
        max_context=cli_ctx if cli_ctx is not None else base.max_context,
        ssh_host=cli_ssh or base.ssh_host,
        mock_server=use_mock,
    )
    runtime_ctx.set_override_config(cfg)


@pytest.fixture(scope="session")
def e2e_config() -> E2EConfig:
    return runtime_ctx.get_config()


@pytest.fixture(scope="session")
def mock_server():
    with EphemeralMockServer(MockConfig()) as srv:
        yield srv


@pytest.fixture(scope="session")
def e2e_client() -> TensorFoldClient:
    client, _, _ = runtime_ctx.get_client()
    return client
