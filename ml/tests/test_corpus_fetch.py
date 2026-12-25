"""Offline unit tests for shared HTTP retry and COIG-CQIA JSONL helpers in corpus_fetch."""

from __future__ import annotations

import email.message
import io
import json
import sys
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mixed_ml import build_sealed_ood, build_wild_blind, corpus_fetch


class _FakeResponse:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def read(self) -> bytes:
        return self._payload

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


def _http_error(code: int, headers: dict[str, str] | None = None, url: str = "https://example.com/data") -> urllib.error.HTTPError:
    msg = email.message.Message()
    for key, val in (headers or {}).items():
        msg[key] = val
    return urllib.error.HTTPError(url, code, f"HTTP {code}", msg, io.BytesIO(b""))


class CorpusFetchHttpTests(unittest.TestCase):
    def test_http_get_text_success_sends_user_agent_and_timeout(self) -> None:
        seen: list[tuple[str, str | None, float]] = []

        def _fake_urlopen(req, timeout=0.0):
            seen.append((req.full_url, req.get_header("User-agent"), timeout))
            return _FakeResponse("你好世界".encode("utf-8"))

        with patch("mixed_ml.corpus_fetch.urllib.request.urlopen", side_effect=_fake_urlopen):
            text = corpus_fetch.http_get_text(
                "https://example.com/hello",
                user_agent="TestAgent/1.0",
                timeout=12.5,
            )

        self.assertEqual(text, "你好世界")
        self.assertEqual(seen, [("https://example.com/hello", "TestAgent/1.0", 12.5)])

    def test_http_get_text_retries_429_with_retry_after_cap_and_fallback(self) -> None:
        outcomes = [
            _http_error(429, {"Retry-After": "30"}),  # capped at 15.0
            _http_error(429, {}),  # fallback 4.0 * (1 + 1) = 8.0
            _FakeResponse(b"ok-after-429"),
        ]
        sleeps: list[float] = []

        def _fake_urlopen(req, timeout=0.0):
            nxt = outcomes.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt

        with (
            patch("mixed_ml.corpus_fetch.urllib.request.urlopen", side_effect=_fake_urlopen),
            patch("mixed_ml.corpus_fetch.time.sleep", side_effect=sleeps.append),
        ):
            text = corpus_fetch.http_get_text(
                "https://example.com/rate-limited",
                user_agent="TestAgent/1.0",
                retries=3,
            )

        self.assertEqual(text, "ok-after-429")
        self.assertEqual(sleeps, [15.0, 8.0])

    def test_http_get_text_retries_5xx_and_generic_exceptions(self) -> None:
        outcomes = [
            _http_error(503),  # 1.0 * (0 + 1) = 1.0
            RuntimeError("connection reset"),  # 0.8 * (1 + 1) = 1.6
            _FakeResponse(b"recovered"),
        ]
        sleeps: list[float] = []

        def _fake_urlopen(req, timeout=0.0):
            nxt = outcomes.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt

        with (
            patch("mixed_ml.corpus_fetch.urllib.request.urlopen", side_effect=_fake_urlopen),
            patch("mixed_ml.corpus_fetch.time.sleep", side_effect=sleeps.append),
        ):
            text = corpus_fetch.http_get_text(
                "https://example.com/flaky",
                user_agent="TestAgent/1.0",
                retries=3,
            )

        self.assertEqual(text, "recovered")
        self.assertEqual(sleeps, [1.0, 1.6])

    def test_http_get_text_non_retryable_4xx_and_zero_retry_warnings(self) -> None:
        sleeps: list[float] = []
        stderr_buf = io.StringIO()

        with (
            patch("mixed_ml.corpus_fetch.urllib.request.urlopen", side_effect=_http_error(404)),
            patch("mixed_ml.corpus_fetch.time.sleep", side_effect=sleeps.append),
            patch("sys.stderr", stderr_buf),
        ):
            res_with_url = corpus_fetch.http_get_text(
                "https://example.com/missing-resource",
                user_agent="TestAgent/1.0",
                retries=3,
                warn_url_limit=24,
            )
            res_without_url = corpus_fetch.http_get_text(
                "https://example.com/missing-resource",
                user_agent="TestAgent/1.0",
                retries=0,
                warn_url_limit=0,
            )

        self.assertIsNone(res_with_url)
        self.assertIsNone(res_without_url)
        self.assertEqual(sleeps, [])
        lines = stderr_buf.getvalue().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertIn("[warn] GET failed https://example.com/miss:", lines[0])
        self.assertEqual(lines[1], "  [warn] GET failed HTTPError")

    def test_http_get_json_parses_valid_and_warns_on_invalid_json(self) -> None:
        with patch(
            "mixed_ml.corpus_fetch.urllib.request.urlopen",
            return_value=_FakeResponse(json.dumps({"ok": True, "n": 3}).encode("utf-8")),
        ):
            data = corpus_fetch.http_get_json("https://example.com/api", user_agent="TestAgent/1.0")
        self.assertEqual(data, {"ok": True, "n": 3})

        stderr_buf = io.StringIO()
        sleeps: list[float] = []
        with (
            patch("mixed_ml.corpus_fetch.urllib.request.urlopen", return_value=_FakeResponse(b"{not-json")),
            patch("mixed_ml.corpus_fetch.time.sleep", side_effect=sleeps.append),
            patch("sys.stderr", stderr_buf),
        ):
            bad = corpus_fetch.http_get_json(
                "https://example.com/broken-json",
                user_agent="TestAgent/1.0",
                retries=2,
                warn_url_limit=95,
            )
        self.assertIsNone(bad)
        self.assertEqual(sleeps, [])
        self.assertIn("[warn] JSON parse failed https://example.com/broken-json:", stderr_buf.getvalue())


class CorpusFetchCoigJsonlTests(unittest.TestCase):
    def test_parse_coig_jsonl_text_recovers_from_malformed_lines_and_joins_fields(self) -> None:
        raw = "\n".join(
            [
                '{"instruction": " 提问一 ", "input": "", "output": "回答一"}',
                '{"instruction": "broken json line',
                '["non-dict-entry"]',
                '{"instruction": "含换行\n控制字符", "input": "补充信息", "output": "最终输出"}',
                '{"instruction": "   ", "input": null, "output": ""}',
                "trailing-garbage-without-newline",
            ]
        )

        blobs = corpus_fetch.parse_coig_jsonl_text(raw)
        self.assertEqual(
            blobs,
            [
                "提问一\n回答一",
                "含换行\n控制字符\n补充信息\n最终输出",
            ],
        )

    def test_fetch_hf_coig_jsonl_builds_urls_forwards_options_and_skips_failures(self) -> None:
        calls: list[tuple[str, str, float, int, int]] = []

        def _fake_http_get_text(
            url: str,
            *,
            user_agent: str,
            timeout: float = 15.0,
            retries: int = 0,
            warn_url_limit: int = 90,
        ) -> str | None:
            calls.append((url, user_agent, timeout, retries, warn_url_limit))
            if url.endswith("a.jsonl"):
                return '{"instruction": "甲", "output": "乙"}\n'
            return None

        with patch("mixed_ml.corpus_fetch.http_get_text", side_effect=_fake_http_get_text):
            blobs = corpus_fetch.fetch_hf_coig_jsonl(
                ("dir/a.jsonl", "/dir/b.jsonl"),
                user_agent="CoigTest/1.0",
                timeout=30.0,
                retries=2,
                warn_url_limit=95,
            )

        self.assertEqual(blobs, ["甲\n乙"])
        self.assertEqual(
            calls,
            [
                ("https://huggingface.co/datasets/m-a-p/COIG-CQIA/resolve/main/dir/a.jsonl", "CoigTest/1.0", 30.0, 2, 95),
                ("https://huggingface.co/datasets/m-a-p/COIG-CQIA/resolve/main/dir/b.jsonl", "CoigTest/1.0", 30.0, 2, 95),
            ],
        )

    def test_build_sealed_ood_and_build_wild_blind_wrappers_preserve_contracts(self) -> None:
        with patch("mixed_ml.build_sealed_ood._shared_http_get_text", return_value="ok") as mock_text:
            self.assertEqual(build_sealed_ood.http_get_text("https://example.com/t"), "ok")
        mock_text.assert_called_once_with(
            "https://example.com/t",
            user_agent=build_sealed_ood.USER_AGENT,
            timeout=25.0,
            retries=3,
            warn_url_limit=95,
        )

        with patch("mixed_ml.build_sealed_ood._shared_http_get_json", return_value={"a": 1}) as mock_json:
            self.assertEqual(build_sealed_ood.http_get_json("https://example.com/j", timeout=10.0, retries=1), {"a": 1})
        mock_json.assert_called_once_with(
            "https://example.com/j",
            user_agent=build_sealed_ood.USER_AGENT,
            timeout=10.0,
            retries=1,
            warn_url_limit=95,
        )

        with patch("mixed_ml.build_sealed_ood._shared_fetch_hf_coig_jsonl", return_value=["fin"]) as mock_fin:
            self.assertEqual(build_sealed_ood.fetch_coig_finance_direct(), ["fin"])
        mock_fin.assert_called_once_with(
            ("finance/finance_coig_pc.jsonl",),
            user_agent=build_sealed_ood.USER_AGENT,
            timeout=30.0,
            retries=3,
            warn_url_limit=95,
        )

        stderr_buf = io.StringIO()
        with (
            patch("mixed_ml.build_wild_blind._shared_fetch_hf_coig_jsonl", return_value=["r1", "r2"]) as mock_wild,
            patch("sys.stderr", stderr_buf),
        ):
            rows = build_wild_blind.fetch_hf_coig_jsonl("xhs", ("xhs/xhs.jsonl",))
        self.assertEqual(rows, ["r1", "r2"])
        mock_wild.assert_called_once_with(
            ("xhs/xhs.jsonl",),
            user_agent=build_wild_blind.USER_AGENT,
            timeout=30.0,
        )
        self.assertIn("[hf:xhs] fetched 2 rows from 1 JSONL file(s)", stderr_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
