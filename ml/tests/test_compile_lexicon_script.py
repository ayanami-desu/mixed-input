"""Offline security and functional tests for scripts/compile_lexicon.sh."""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
COMPILE_SCRIPT = REPO_ROOT / "scripts" / "compile_lexicon.sh"

REQUIRED_DICT_FILES: dict[str, str] = {
    "dicts/zi.dict.yaml": "---\nname: zi\n...\n测\tce\t500000\n试\tshi\t500000\n",
    "dicts/jichu.dict.yaml": "---\nname: jichu\n...\n测试\tce shi\t500000\n",
    "dicts/duoyin.dict.yaml": "---\nname: duoyin\n...\n",
    "dicts/diming.dict.yaml": "---\nname: diming\n...\n",
    "dicts/mingren.dict.yaml": "---\nname: mingren\n...\n",
    "dicts/yiren.dict.yaml": "---\nname: yiren\n...\n",
    "dicts/en.dict.yaml": "---\nname: en\n...\npython\t1000\n",
    "dicts/mixed.dict.yaml": "---\nname: mixed\n...\n",
}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_zip(
    zip_path: Path,
    entries: dict[str, str | bytes],
    *,
    extra_infos: list[tuple[zipfile.ZipInfo, bytes]] | None = None,
) -> str:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content in entries.items():
            data = content.encode("utf-8") if isinstance(content, str) else content
            zf.writestr(name, data)
        if extra_infos:
            for info, data in extra_infos:
                zf.writestr(info, data)
    return _sha256_file(zip_path)


class TestCompileLexiconScript(unittest.TestCase):
    def _prepare_isolated_repo(self, tmp: Path, zip_fixture: Path) -> tuple[Path, Path, Path]:
        """Create an isolated repo layout with symlinks to ml/src & config and a mock curl."""
        repo_copy = tmp / "repo"
        (repo_copy / "scripts").mkdir(parents=True)
        shutil.copy2(COMPILE_SCRIPT, repo_copy / "scripts" / "compile_lexicon.sh")
        (repo_copy / "ml").mkdir()
        os.symlink(REPO_ROOT / "ml" / "src", repo_copy / "ml" / "src")
        os.symlink(REPO_ROOT / "config", repo_copy / "config")

        mock_bin = tmp / "mock_bin"
        mock_bin.mkdir()
        curl_log = tmp / "curl_calls.log"
        mock_curl = mock_bin / "curl"
        mock_curl.write_text(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            f'echo "$*" >> "{curl_log}"\n'
            'OUT=""\n'
            'while [ "$#" -gt 0 ]; do\n'
            '  if [ "$1" = "-o" ]; then\n'
            '    OUT="$2"\n'
            "    shift 2\n"
            "  else\n"
            "    shift\n"
            "  fi\n"
            "done\n"
            f'cp "{zip_fixture}" "$OUT"\n',
            encoding="utf-8",
        )
        mock_curl.chmod(0o755)
        return repo_copy, mock_bin, curl_log

    def _run_script(
        self,
        repo_copy: Path,
        mock_bin: Path,
        out_bin: Path,
        extra_env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env.pop("MIXEDINPUT_WANXIANG_TAG", None)
        env.pop("MIXEDINPUT_WANXIANG_SHA256", None)
        env["PATH"] = f"{mock_bin}:{env.get('PATH', '')}"
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            ["bash", str(repo_copy / "scripts" / "compile_lexicon.sh"), "--output", str(out_bin)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_rejects_tampered_zip_sha256_mismatch_and_preserves_existing_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            tampered_entries = dict(REQUIRED_DICT_FILES)
            tampered_entries["dicts/en.dict.yaml"] = "---\nname: en\n...\ntamperedcanary\t999999\n"
            zip_path = tmp / "tampered.zip"
            actual_sha = _build_zip(zip_path, tampered_entries)

            repo_copy, mock_bin, _ = self._prepare_isolated_repo(tmp, zip_path)
            out_bin = tmp / "out" / "lexicon.bin"

            # First: clean workspace must reject tampered zip and produce neither dicts/ nor lexicon.bin.
            proc = self._run_script(repo_copy, mock_bin, out_bin)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("SHA-256 verification failed", proc.stderr)
            self.assertIn(actual_sha, proc.stderr)
            self.assertFalse((repo_copy / "ml" / "build" / "rime-wanxiang" / "dicts").exists())
            self.assertFalse(out_bin.exists())

            # Second: existing cache must remain intact if a subsequent download fails verification.
            dicts_dir = repo_copy / "ml" / "build" / "rime-wanxiang" / "dicts"
            dicts_dir.mkdir(parents=True, exist_ok=True)
            sentinel = dicts_dir / "jichu.dict.yaml"
            sentinel.write_text("existing-valid-cache\n", encoding="utf-8")
            (dicts_dir / "zi.dict.yaml").write_text("existing-zi\n", encoding="utf-8")
            (repo_copy / "ml" / "build" / "rime-wanxiang" / ".version").write_text(
                "v18.4.1\n", encoding="utf-8"
            )

            proc2 = self._run_script(repo_copy, mock_bin, out_bin)
            self.assertNotEqual(proc2.returncode, 0)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "existing-valid-cache\n")
            self.assertFalse(out_bin.exists())

    def test_rejects_custom_tag_without_sha256_before_download(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            zip_path = tmp / "valid.zip"
            _build_zip(zip_path, REQUIRED_DICT_FILES)

            repo_copy, mock_bin, curl_log = self._prepare_isolated_repo(tmp, zip_path)
            out_bin = tmp / "out" / "lexicon.bin"

            proc = self._run_script(
                repo_copy,
                mock_bin,
                out_bin,
                extra_env={"MIXEDINPUT_WANXIANG_TAG": "v18.9.9"},
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("MIXEDINPUT_WANXIANG_SHA256 is not set", proc.stderr)
            self.assertFalse(curl_log.exists(), "curl must not be invoked when SHA-256 is missing")
            self.assertFalse(out_bin.exists())

    def test_rejects_path_traversal_absolute_path_and_symlink_entries(self) -> None:
        cases = [
            ("traversal", zipfile.ZipInfo("dicts/../evil.dict.yaml"), b"evil\n"),
            ("absolute", zipfile.ZipInfo("/tmp/evil.dict.yaml"), b"evil\n"),
        ]
        symlink_info = zipfile.ZipInfo("dicts/evil_link.dict.yaml")
        symlink_info.external_attr = (stat.S_IFLNK | 0o777) << 16
        cases.append(("symlink", symlink_info, b"/etc/passwd"))

        for label, bad_info, bad_data in cases:
            with self.subTest(case=label):
                with tempfile.TemporaryDirectory() as tmpdir:
                    tmp = Path(tmpdir)
                    zip_path = tmp / f"{label}.zip"
                    zip_sha = _build_zip(
                        zip_path,
                        REQUIRED_DICT_FILES,
                        extra_infos=[(bad_info, bad_data)],
                    )
                    repo_copy, mock_bin, _ = self._prepare_isolated_repo(tmp, zip_path)
                    out_bin = tmp / "out" / "lexicon.bin"

                    proc = self._run_script(
                        repo_copy,
                        mock_bin,
                        out_bin,
                        extra_env={
                            "MIXEDINPUT_WANXIANG_TAG": "v-test-bad-archive",
                            "MIXEDINPUT_WANXIANG_SHA256": zip_sha,
                        },
                    )
                    self.assertNotEqual(proc.returncode, 0, f"Expected failure for {label}: {proc.stdout} {proc.stderr}")
                    self.assertFalse((repo_copy / "ml" / "build" / "rime-wanxiang" / "dicts").exists())
                    self.assertFalse(out_bin.exists())

    def test_valid_zip_extracts_only_dict_yaml_compiles_and_uses_version_sha_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            entries = dict(REQUIRED_DICT_FILES)
            entries["dicts/README.txt"] = "should not be extracted\n"
            entries["other/file.txt"] = "also ignored\n"
            zip_path = tmp / "valid.zip"
            zip_sha = _build_zip(zip_path, entries)

            repo_copy, mock_bin, curl_log = self._prepare_isolated_repo(tmp, zip_path)
            out_bin = tmp / "out" / "lexicon.bin"
            env = {
                "MIXEDINPUT_WANXIANG_TAG": "v18.4.1-test",
                # Pass uppercase to verify case-insensitive normalization.
                "MIXEDINPUT_WANXIANG_SHA256": zip_sha.upper(),
            }

            proc1 = self._run_script(repo_copy, mock_bin, out_bin, extra_env=env)
            self.assertEqual(proc1.returncode, 0, msg=f"stdout:\n{proc1.stdout}\nstderr:\n{proc1.stderr}")
            self.assertTrue(out_bin.is_file() and out_bin.stat().st_size > 0)

            wanxiang_dir = repo_copy / "ml" / "build" / "rime-wanxiang"
            self.assertTrue((wanxiang_dir / "dicts" / "jichu.dict.yaml").is_file())
            self.assertFalse((wanxiang_dir / "dicts" / "README.txt").exists())
            self.assertEqual(
                (wanxiang_dir / ".version").read_text(encoding="utf-8").strip(),
                f"v18.4.1-test:{zip_sha}",
            )
            self.assertEqual(len(curl_log.read_text(encoding="utf-8").splitlines()), 1)

            # Second run with same tag + sha256 must hit cache without calling curl again.
            out_bin2 = tmp / "out" / "lexicon2.bin"
            proc2 = self._run_script(repo_copy, mock_bin, out_bin2, extra_env=env)
            self.assertEqual(proc2.returncode, 0, msg=f"stdout:\n{proc2.stdout}\nstderr:\n{proc2.stderr}")
            self.assertTrue(out_bin2.is_file() and out_bin2.stat().st_size > 0)
            self.assertEqual(len(curl_log.read_text(encoding="utf-8").splitlines()), 1)

            # Legacy .version without :sha256 must invalidate cache and re-download.
            (wanxiang_dir / ".version").write_text("v18.4.1-test\n", encoding="utf-8")
            out_bin3 = tmp / "out" / "lexicon3.bin"
            proc3 = self._run_script(repo_copy, mock_bin, out_bin3, extra_env=env)
            self.assertEqual(proc3.returncode, 0, msg=f"stdout:\n{proc3.stdout}\nstderr:\n{proc3.stderr}")
            self.assertEqual(len(curl_log.read_text(encoding="utf-8").splitlines()), 2)
            self.assertEqual(
                (wanxiang_dir / ".version").read_text(encoding="utf-8").strip(),
                f"v18.4.1-test:{zip_sha}",
            )


if __name__ == "__main__":
    unittest.main()
