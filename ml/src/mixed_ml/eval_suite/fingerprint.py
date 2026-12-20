"""Reproducibility fingerprints (Git, model/lexicon/dataset SHA-256, hardware & runtime)."""

from __future__ import annotations

import hashlib
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple


def _run_short_cmd(cmd: Sequence[str], cwd: Optional[Path] = None) -> Optional[str]:
    try:
        proc = subprocess.run(
            list(cmd),
            cwd=str(cwd) if cwd else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0:
            return None
        out = (proc.stdout or "").strip()
        return out or None
    except Exception:
        return None


def sha256_file(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def fingerprint_path(path: Optional[Path]) -> Optional[Dict[str, Any]]:
    if path is None or not path.exists():
        return None
    if path.is_file():
        digest = sha256_file(path)
        return {
            "path": str(path),
            "kind": "file",
            "size_bytes": path.stat().st_size,
            "sha256": digest,
        }
    if path.is_dir():
        h = hashlib.sha256()
        total_bytes = 0
        file_count = 0
        for child in sorted(p for p in path.rglob("*") if p.is_file()):
            rel = child.relative_to(path).as_posix()
            h.update(rel.encode("utf-8"))
            h.update(b"\0")
            total_bytes += child.stat().st_size
            file_count += 1
            with child.open("rb") as fh:
                while True:
                    chunk = fh.read(1024 * 1024)
                    if not chunk:
                        break
                    h.update(chunk)
            h.update(b"\0")
        return {
            "path": str(path),
            "kind": "directory",
            "files": file_count,
            "size_bytes": total_bytes,
            "sha256": h.hexdigest(),
        }
    return None


def collect_fingerprint(
    *,
    repo_root: Path,
    profile: str,
    lexicon_bin_path: Path,
    scheme_path: Path,
    models_dir: Optional[Path],
    hotwords_path: Optional[Path],
    noise_path: Optional[Path],
    datasets: Sequence[Tuple[str, Path, int]],
    config: Dict[str, Any],
    engine_diagnostics: Optional[Dict[str, Any]] = None,
    hotwords_audit: Optional[Dict[str, Any]] = None,
    external_repos: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    git_commit = _run_short_cmd(["git", "rev-parse", "HEAD"], cwd=repo_root)
    git_status = _run_short_cmd(["git", "status", "--porcelain"], cwd=repo_root)
    git_dirty = bool(git_status) if git_commit else None

    hw_model = _run_short_cmd(["sysctl", "-n", "hw.model"]) or platform.machine()
    cpu_brand = _run_short_cmd(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor()
    macos_ver = _run_short_cmd(["sw_vers", "-productVersion"]) or platform.mac_ver()[0]
    swift_raw = _run_short_cmd(["swift", "--version"])
    swift_ver = swift_raw.splitlines()[0] if swift_raw else None

    assets: Dict[str, Any] = {}
    for key, p in (
        ("lexicon_bin", lexicon_bin_path),
        ("scheme", scheme_path),
        ("hotwords", hotwords_path),
        ("workspace_noise", noise_path),
    ):
        fp = fingerprint_path(p)
        if fp is not None:
            assets[key] = fp

    if models_dir is not None and models_dir.exists():
        for name in (
            "decoder.mlmodelc",
            "rescorer.mlmodelc",
            "rescorer_embed.bin",
            "decoder_vocab.json",
            "decoder_lexicon.bin",
            "rescorer_tokenizer.json",
        ):
            fp = fingerprint_path(models_dir / name)
            if fp is not None:
                assets[f"neural/{name}"] = fp

    dataset_fps: Dict[str, Any] = {}
    for name, ds_path, case_count in datasets:
        if not ds_path.exists():
            continue
        fp = fingerprint_path(ds_path)
        if fp is not None:
            fp["cases"] = case_count
            dataset_fps[name] = fp

    return {
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "profile": profile,
        "environment": {
            "hardware_model": hw_model,
            "cpu_brand": cpu_brand,
            "macos_version": macos_ver,
            "swift_version": swift_ver,
            "python_version": sys.version.split()[0],
        },
        "config": config,
        "engine_diagnostics": engine_diagnostics,
        "hotwords_audit": hotwords_audit,
        "assets": assets,
        "datasets": dataset_fps,
        "external_repos": dict(external_repos) if external_repos else {},
    }
