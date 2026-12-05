#!/usr/bin/env python3
"""Unit tests for scripts/privacy_check.py."""
from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import privacy_check  # noqa: E402

# Construct synthetic test tokens dynamically so this test file remains clean under repo scans.
_Z_LC = "z" + "reich"
_Z_WIN = "Z" + "ach"


class TestPrivacyCheck(unittest.TestCase):
    def _run_in_temp(self, files: dict[str, bytes]) -> list[str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            for rel, content in files.items():
                target = root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
            return privacy_check.check_repo(root)

    def test_catches_single_backslash_windows_home(self) -> None:
        leak = ("Path: C:" + "\\" + "Users" + "\\" + _Z_WIN + "\\" + "secret\n").encode("utf-8")
        errs = self._run_in_temp({"notes.md": leak})
        self.assertEqual(len(errs), 1)
        self.assertIn("Privacy leak in notes.md", errs[0])

    def test_catches_double_backslash_and_forward_slash_windows_home(self) -> None:
        dbl = ("Path: C:" + "\\\\" + "Users" + "\\\\" + _Z_WIN + "\\\\" + "secret\n").encode("utf-8")
        fwd = ("Path: C:/Users/" + _Z_WIN + "/secret\n").encode("utf-8")
        errs_dbl = self._run_in_temp({"a.md": dbl})
        errs_fwd = self._run_in_temp({"b.md": fwd})
        self.assertEqual(len(errs_dbl), 1)
        self.assertIn("Privacy leak in a.md", errs_dbl[0])
        self.assertEqual(len(errs_fwd), 1)
        self.assertIn("Privacy leak in b.md", errs_fwd[0])

    def test_catches_linux_home_and_standalone_lowercase_username(self) -> None:
        lin = ("model_dir = '/" + "home" + "/" + _Z_LC + "/models/qwen4'\n").encode("utf-8")
        ssh_cmd = ("ssh " + _Z_LC + "@sm120-host\n").encode("utf-8")
        errs_lin = self._run_in_temp({"cfg.yaml": lin})
        errs_ssh = self._run_in_temp({"run.sh": ssh_cmd})
        self.assertEqual(len(errs_lin), 1)
        self.assertIn("Privacy leak in cfg.yaml", errs_lin[0])
        self.assertEqual(len(errs_ssh), 1)
        self.assertIn("Privacy leak in run.sh", errs_ssh[0])

    def test_catches_toml_and_dockerfile_leaks(self) -> None:
        toml_leak = ("user = '" + _Z_LC + "'\n").encode("utf-8")
        df_leak = ("ENV MODEL_DIR=/" + "home" + "/" + _Z_LC + "/models\n").encode("utf-8")
        errs = self._run_in_temp({
            "pyproject.toml": toml_leak,
            "Dockerfile": df_leak,
        })
        self.assertEqual(len(errs), 2)
        self.assertTrue(any("Privacy leak in Dockerfile" in e for e in errs))
        self.assertTrue(any("Privacy leak in pyproject.toml" in e for e in errs))

    def test_catches_crlf_bytes(self) -> None:
        errs = self._run_in_temp({"crlf.txt": b"line1\r\nline2\n"})
        self.assertEqual(errs, ["CRLF/CR detected in crlf.txt"])

    def test_allows_github_handle_and_noreply_email(self) -> None:
        clean = (
            "Repo: ZReich/local-ai-lab\n"
            "Author: Zach Reichert <ZReich@users.noreply.github.com>\n"
        ).encode("utf-8")
        errs = self._run_in_temp({"CREDITS.md": clean})
        self.assertEqual(errs, [])


if __name__ == "__main__":
    unittest.main()
