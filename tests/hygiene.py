#!/usr/bin/env python3
"""Hygiene, ledger schema, ptxas spill, lean_check, and GPU telemetry validators."""
from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys
from typing import Any

SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "zig-cache", ".zig-cache", "zig-out"}
TEXT_EXTS = {
    ".md", ".json", ".jsonl", ".html", ".py", ".sh", ".yml", ".yaml",
    ".zig", ".cu", ".cuh", ".patch", ".txt", ".csv",
}
EXACT_NAMES = {".gitattributes", ".gitignore", "LICENSE"}

# Build privacy patterns dynamically so this file never contains literal forbidden strings.
_LIN_HOME = "/" + "home" + "/" + r"[^/\s\"'<>]+"
_MAC_HOME = "/" + "Users" + "/" + r"[^/\s\"'<>]+"
_ROOT_HOME = "/" + "root" + r"(?:/|$)"
_WIN_HOME = r"[A-Za-z]:[\\/]" + "Users" + r"[\\/][^\\/\s\"'<>]+"
_PORT_8890 = ":" + "8890" + r"\b"
_PORT_8888 = ":" + "8888" + r"\b"
_PATCH_PATH = r"\.\./[^\s\"'<>]*\.patch"
_IPV4_ANY = r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\d.])"
_ANY_MAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b", re.I)
_ALLOWED_MAIL_DOMAINS = {
    "users.noreply.github.com",
    "noreply.github.com",
    "example.com",
    "example.org",
    "example.net",
    "localhost.localdomain",
    "test.local",
}

HOME_OR_HOST_RE = re.compile(
    "|".join([_LIN_HOME, _MAC_HOME, _ROOT_HOME, _WIN_HOME, _PORT_8890, _PORT_8888, _PATCH_PATH]),
    re.I,
)
IPV4_RE = re.compile(_IPV4_ANY)
ALLOWED_IPS = {"127.0.0.1", "0.0.0.0"}

REQUIRED_LEDGER_FIELDS = {
    "id", "parent", "timestamp", "model", "hardware", "kind", "status",
    "hypothesis", "metrics", "kill_criterion", "notes",
}
ALLOWED_LEDGER_STATUS = {"BASELINE", "KEPT", "KILLED", "REVERTED", "MEASURED", "FAILED", "RUNNING", "QUEUED"}
ALLOWED_LEDGER_KIND = {"baseline", "speed_climb", "quant_port", "moonshot", "experiment"}
REQUIRED_METRICS_KEYS = {
    "decode_1x_code", "decode_3x_code", "decode_geo", "prefill_16k",
    "exact_pass", "math_acc", "code_pass1", "tokens_per_solve",
}


def iter_text_files(root: pathlib.Path) -> list[pathlib.Path]:
    if root.is_file():
        return [root]
    out: list[pathlib.Path] = []
    for path in sorted(root.rglob("*")):
        if any(part in SKIP_DIRS for part in path.parts) or not path.is_file():
            continue
        if path.suffix.lower() in TEXT_EXTS or path.name in EXACT_NAMES:
            out.append(path)
    return out


def check_pure_lf(root: pathlib.Path) -> list[str]:
    """Verify every text file under root uses pure LF (0 CRLF / 0 bare CR)."""
    errors: list[str] = []
    for path in iter_text_files(root):
        raw = path.read_bytes()
        if b"\r\n" in raw or b"\r" in raw:
            errors.append(f"CRLF/CR detected in {path}")
    return errors


def scan_privacy_leaks(root: pathlib.Path) -> list[str]:
    """Scan text files for personal home paths, private/non-loopback IPv4, ports, or emails."""
    errors: list[str] = []
    for path in iter_text_files(root):
        text = path.read_text(encoding="utf-8", errors="replace")
        m = HOME_OR_HOST_RE.search(text)
        if m:
            errors.append(f"Privacy leak in {path}: matched {m.group(0)!r}")
        for em_m in _ANY_MAIL_RE.finditer(text):
            dom = em_m.group(1).lower()
            if dom in _ALLOWED_MAIL_DOMAINS or dom.endswith((".example", ".invalid", ".localhost", ".test")):
                continue
            errors.append(f"Email leak in {path}: matched {em_m.group(0)!r}")
        for ip_m in IPV4_RE.finditer(text):
            ip = ip_m.group(0)
            if ip not in ALLOWED_IPS and not ip.startswith("127.") and not ip.startswith("0."):
                # Allow semantic version-like dotted quads only after non-word 'v' or 'version'
                prefix = text[max(0, ip_m.start() - 16):ip_m.start()].lower()
                if re.search(r"(?:^|[^a-z0-9_])v$", prefix) or re.search(r"\bversion[\s:=_-]*$", prefix):
                    continue
                errors.append(f"Non-loopback IPv4 in {path}: {ip}")
    return errors


def check_line_limits_and_comments(
    paths: list[pathlib.Path],
    max_lines: int = 600,
    max_comment_cols: int = 120,
) -> list[str]:
    """Check file line limit <= max_lines and single-line comments <= max_comment_cols."""
    errors: list[str] = []
    for path in paths:
        if not path.is_file():
            continue
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        if len(lines) > max_lines:
            errors.append(f"{path}: {len(lines)} lines exceeds max {max_lines}")
        for idx, line in enumerate(lines, start=1):
            stripped = line.lstrip()
            if stripped.startswith("#") and len(line) > max_comment_cols:
                errors.append(f"{path}:{idx}: comment length {len(line)} > {max_comment_cols}")
    return errors


def validate_ledger_entry(entry: Any) -> list[str]:
    """Validate a single ledger.jsonl JSON object against the strict schema."""
    errors: list[str] = []
    if not isinstance(entry, dict):
        return ["Entry is not a JSON object"]
    missing = REQUIRED_LEDGER_FIELDS - set(entry.keys())
    if missing:
        errors.append(f"Missing required fields: {sorted(missing)}")
    if entry.get("status") not in ALLOWED_LEDGER_STATUS:
        errors.append(f"Invalid status: {entry.get('status')!r}")
    if entry.get("kind") not in ALLOWED_LEDGER_KIND:
        errors.append(f"Invalid kind: {entry.get('kind')!r}")
    metrics = entry.get("metrics")
    if not isinstance(metrics, dict):
        errors.append("metrics must be a JSON object")
    else:
        m_missing = REQUIRED_METRICS_KEYS - set(metrics.keys())
        if m_missing:
            errors.append(f"Missing metrics keys: {sorted(m_missing)}")
    return errors


def validate_ledger_file(path: pathlib.Path) -> list[str]:
    errors: list[str] = []
    entries = 0
    for idx, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        entries += 1
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"Line {idx}: invalid JSON ({exc})")
            continue
        for err in validate_ledger_entry(obj):
            errors.append(f"Line {idx}: {err}")
    if entries == 0:
        errors.append(f"Empty ledger file (0 entries): {path}")
    return errors


_PTXAS_STACK_RE = re.compile(r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads", re.I)
_PTXAS_ARCH_RE = re.compile(r"sm_(\d+a?)", re.I)


def parse_ptxas_log(text: str) -> dict[str, Any]:
    """Parse ptxas output and verify 0 B stack frame and 0 B spill stores/loads."""
    violations: list[str] = []
    arches: set[str] = set()
    max_stack = 0
    max_spill = 0
    matches = 0
    for line in text.splitlines():
        am = _PTXAS_ARCH_RE.search(line)
        if am:
            arches.add(f"sm_{am.group(1).lower()}")
        sm = _PTXAS_STACK_RE.search(line)
        if sm:
            matches += 1
            stack_b, spill_s, spill_l = int(sm.group(1)), int(sm.group(2)), int(sm.group(3))
            max_stack = max(max_stack, stack_b)
            max_spill = max(max_spill, spill_s, spill_l)
            if stack_b > 0 or spill_s > 0 or spill_l > 0:
                violations.append(line.strip())
    return {
        "passed": matches > 0 and len(violations) == 0,
        "entries_checked": matches,
        "arches": sorted(arches),
        "max_stack_bytes": max_stack,
        "max_spill_bytes": max_spill,
        "violations": violations,
    }


def parse_nvidia_smi_csv(text: str, power_limit_w: float = 300.0, max_temp_c: float = 70.0) -> dict[str, Any]:
    """Parse nvidia-smi --format=csv,noheader,nounits lines: index, power.draw, power.limit, temperature.gpu."""
    rows: list[dict[str, float]] = []
    violations: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            violations.append(f"Malformed telemetry row: {line}")
            continue
        try:
            gpu_idx = int(parts[0])
            draw_w = float(parts[1])
            lim_w = float(parts[2])
            temp_c = float(parts[3])
        except ValueError:
            violations.append(f"Non-numeric telemetry row: {line}")
            continue
        rows.append({"gpu": gpu_idx, "power_draw_w": draw_w, "power_limit_w": lim_w, "temp_c": temp_c})
        if lim_w > power_limit_w + 1e-6:
            violations.append(f"GPU {gpu_idx} power_limit_w={lim_w:.2f} > {power_limit_w:.2f}")
        if draw_w > power_limit_w + 1e-6:
            violations.append(f"GPU {gpu_idx} power_draw_w={draw_w:.2f} > {power_limit_w:.2f}")
        if temp_c > max_temp_c + 1e-6:
            violations.append(f"GPU {gpu_idx} temp_c={temp_c:.1f} > {max_temp_c:.1f}")
    return {
        "passed": len(rows) > 0 and len(violations) == 0,
        "samples": len(rows),
        "max_draw_w": max((r["power_draw_w"] for r in rows), default=0.0),
        "max_limit_w": max((r["power_limit_w"] for r in rows), default=0.0),
        "max_temp_c": max((r["temp_c"] for r in rows), default=0.0),
        "violations": violations,
    }


def parse_lean_check_output(text: str, returncode: int) -> dict[str, Any]:
    problems: list[str] = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s:
            continue
        low = s.lower()
        if re.search(r"\b0\s+(?:violations?|problems?|errors?)\b", low):
            continue
        if "error" in low or "violation" in low:
            problems.append(s)
    return {"passed": returncode == 0 and len(problems) == 0, "returncode": returncode, "problems": problems}


def run_roofline_check(
    roofline_script: pathlib.Path,
    config_path: pathlib.Path,
    gpu_key: str = "sm120-300w",
) -> dict[str, Any]:
    cmd = [sys.executable, str(roofline_script), "--config", str(config_path), "--gpu", gpu_key, "--json"]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"roofline.py failed ({proc.returncode}): {proc.stderr}")
    return json.loads(proc.stdout)
