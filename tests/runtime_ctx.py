#!/usr/bin/env python3
"""Shared runtime context bridging pytest CLI options and unittest.TestCase execution."""
from __future__ import annotations

import atexit
import pathlib
import sys
import threading

_TESTS_DIR = str(pathlib.Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from e2e_client import E2EConfig, TensorFoldClient, normalize_base_url
from mock_server import EphemeralMockServer, MockConfig

_LOCK = threading.Lock()
_OVERRIDE_CFG: E2EConfig | None = None
_MOCK_A: EphemeralMockServer | None = None
_MOCK_B: EphemeralMockServer | None = None


def set_override_config(cfg: E2EConfig) -> None:
    global _OVERRIDE_CFG
    with _LOCK:
        _OVERRIDE_CFG = cfg


def get_config() -> E2EConfig:
    with _LOCK:
        return _OVERRIDE_CFG if _OVERRIDE_CFG is not None else E2EConfig.from_env()


def _shutdown_mocks() -> None:
    global _MOCK_A, _MOCK_B
    for srv in (_MOCK_A, _MOCK_B):
        if srv is not None:
            try:
                srv.__exit__(None, None, None)
            except Exception:
                pass
    _MOCK_A = None
    _MOCK_B = None


atexit.register(_shutdown_mocks)


def get_primary_url_and_model() -> tuple[str, str, E2EConfig]:
    """Return (base_url, model_id, cfg), starting EphemeralMockServer when mock mode is active."""
    global _MOCK_A
    cfg = get_config()
    if cfg.mock_server:
        with _LOCK:
            if _MOCK_A is None:
                _MOCK_A = EphemeralMockServer(MockConfig(platform=cfg.platform or "mock", api_key=cfg.api_key))
                _MOCK_A.__enter__()
            url = _MOCK_A.base_url
    else:
        url = normalize_base_url(cfg.base_url)

    model = cfg.model
    if not model:
        client = TensorFoldClient(url, api_key=cfg.api_key)
        model, _ = client.discover_model()
    return url, model, cfg


def get_client() -> tuple[TensorFoldClient, str, E2EConfig]:
    url, model, cfg = get_primary_url_and_model()
    return TensorFoldClient(url, api_key=cfg.api_key), model, cfg


def get_candidate_url() -> str:
    global _MOCK_B
    cfg = get_config()
    if cfg.mock_server:
        with _LOCK:
            if _MOCK_B is None:
                _MOCK_B = EphemeralMockServer(MockConfig(platform=cfg.platform or "mock", api_key=cfg.api_key, speed_scale=4.5))
                _MOCK_B.__enter__()
            return _MOCK_B.base_url
    return normalize_base_url(cfg.candidate_url)
