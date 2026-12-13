import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import train_ranking_calibrator as trc  # noqa: E402


def _make_cand(
    text: str,
    *,
    p1: float,
    p2: float,
    lex: float = 0.0,
    lex_prior: float | None = None,
    has_en: bool = False,
    n_switches: int = 0,
    n_spaces: int = 0,
    cn_ratio: float = 1.0,
    lang_prior: float = 0.5,
    is_ver_lex: bool = False,
    is_clean_en: bool = False,
    cjk_ctx: bool = False,
    app_prior_delta: float = 0.0,
    fixed_pers: float = 0.0,
    safety: float = 0.0,
    mode: str = "rescored",
    empty_uni: bool = False,
    unver_splice: bool = False,
    cjk_short_en: bool = False,
    cjk_len_delta: int = 0,
    tier: int = 1,
    orig_idx: int = 0,
    baseline_theta: list[float] | None = None,
) -> dict:
    cand = {
        "text": text,
        "resolvedText": text,
        "tier": tier,
        "origIdx": orig_idx,
        "forgotten": False,
        "incompleteTail": False,
        "scoreMode": mode,
        "emptyCtxUnigramActive": empty_uni,
        "p1Score": p1,
        "p2Score": p2,
        "lexScore": lex,
        "lexiconPrior": lex_prior,
        "hasEn": has_en,
        "nSwitches": n_switches,
        "nSpaces": n_spaces,
        "charLen": len(text),
        "cnRatio": cn_ratio,
        "languagePrior": lang_prior,
        "isVerifiedLex": is_ver_lex,
        "isKnownCleanEn": is_clean_en,
        "precedingEndsWithCJK": cjk_ctx,
        "appPriorDelta": app_prior_delta,
        "fixedPersonalizationDelta": fixed_pers,
        "safetyPenalty": safety,
        "unverifiedSplicePenaltyActive": unver_splice,
        "cjkShortEnNeutralizeActive": cjk_short_en,
        "cjkShortEnLenDelta": cjk_len_delta,
        "stage1EnMargin": None,
        "currentFinalScore": 0.0,
    }
    if baseline_theta is not None:
        sc, _ = trc.candidate_score_and_grad(cand, baseline_theta, baseline_theta)
        cand["currentFinalScore"] = sc
    return cand


class TrainRankingCalibratorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.base_theta = [0.65, 0.75, 0.0, 0.60, 0.0, -0.12, 0.02, -0.80] + [
            trc.DEFAULT_EXTRA_WEIGHTS[k] for k in trc.EXTRA_FEATURE_NAMES
        ]

    def test_strict_v2_calibrator_roundtrip_and_rejects_v1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "v1.json"
            p1.write_text(
                json.dumps(
                    {
                        "feature_names": trc.BASE_FEATURE_NAMES,
                        "weights": [0.65, 0.75, 0.0, 0.60, 0.0, -0.12, 0.02, -0.80],
                        "cn_hijack_margin": -1.0,
                        "model": "test-model",
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                trc.load_calibrator_theta(p1)

            tpl = {
                "feature_names": trc.BASE_FEATURE_NAMES,
                "weights": [0.65, 0.75, 0.0, 0.60, 0.0, -0.12, 0.02, -0.80],
                "cn_hijack_margin": -1.0,
                "model": "test-model",
            }
            theta = list(self.base_theta)
            theta[8] = 1.25
            out_obj = trc.theta_to_calibrator_json(theta, tpl, metadata={"mode": "joint"})
            p2 = Path(tmp) / "v2.json"
            p2.write_text(json.dumps(out_obj), encoding="utf-8")
            theta2, _ = trc.load_calibrator_theta(p2)
            self.assertEqual(len(theta2), 16)
            self.assertAlmostEqual(theta2[8], 1.25, places=6)
            self.assertAlmostEqual(theta2[13], 0.20, places=6)
            self.assertAlmostEqual(theta2[14], 0.70, places=6)
            self.assertAlmostEqual(theta2[15], 1.0, places=6)

    def test_analytical_gradient_matches_finite_differences(self) -> None:
        theta = list(self.base_theta)
        theta[8] = 0.4
        theta[9] = -0.2
        theta[10] = 0.3
        theta[11] = 0.15
        theta[12] = -0.35

        test_cands = [
            _make_cand(
                "code",
                p1=-4.2,
                p2=-7.5,
                lex=0.5,
                has_en=True,
                n_switches=1,
                n_spaces=1,
                cn_ratio=0.25,
                lang_prior=0.82,
                is_ver_lex=True,
                is_clean_en=True,
                cjk_ctx=True,
                app_prior_delta=1.15,
                safety=-0.6,
                unver_splice=True,
                cjk_short_en=True,
                cjk_len_delta=2,
            ),
            _make_cand(
                "知道",
                p1=-3.1,
                p2=-8.2,
                lex=0.2,
                lex_prior=-4.8,
                has_en=False,
                cn_ratio=1.0,
                lang_prior=0.12,
                is_ver_lex=True,
                empty_uni=True,
            ),
            _make_cand("测试", p1=-2.5, p2=-6.0, mode="early_exit", is_ver_lex=True),
            _make_cand("备用", p1=-5.0, p2=-12.0, mode="unrescored"),
        ]
        eps = 1e-6
        for cand in test_cands:
            _, grad = trc.candidate_score_and_grad(cand, theta, self.base_theta)
            for j in range(len(theta)):
                t_plus = list(theta)
                t_minus = list(theta)
                t_plus[j] += eps
                t_minus[j] -= eps
                s_plus, _ = trc.candidate_score_and_grad(cand, t_plus, self.base_theta)
                s_minus, _ = trc.candidate_score_and_grad(cand, t_minus, self.base_theta)
                fd = (s_plus - s_minus) / (2.0 * eps)
                self.assertAlmostEqual(grad[j], fd, places=5, msg=f"mode={cand['scoreMode']} param={trc.PARAM_NAMES[j]}")

    def test_verify_zero_skew_detects_mismatch(self) -> None:
        c = _make_cand("知道", p1=-2.0, p2=-4.0, baseline_theta=self.base_theta)
        q = {"id": "q1", "expected": "知道", "is_pure_cn_target": True, "candidates": [c]}
        max_diff, checked = trc.verify_zero_skew([q], self.base_theta)
        self.assertEqual(checked, 1)
        self.assertLess(max_diff, 1e-9)

        c["currentFinalScore"] += 0.25
        with self.assertRaises(RuntimeError):
            trc.verify_zero_skew([q], self.base_theta)

    def test_fit_calibrator_learns_language_prior_and_blocks_cn_hijack(self) -> None:
        # Synthetic dataset where `lang_prior_en` cleanly separates CN vs EN queries
        queries = []
        for i in range(40):
            # Pure CN query with low languagePrior where baseline EN static bias causes CN hijack
            cn_c = _make_cand(
                "可是",
                p1=-3.0,
                p2=-5.0,
                has_en=False,
                cn_ratio=1.0,
                lang_prior=0.08,
                is_ver_lex=True,
                cjk_ctx=True,
                orig_idx=0,
                baseline_theta=self.base_theta,
            )
            en_c = _make_cand(
                "case",
                p1=-3.2,
                p2=-5.1,
                has_en=True,
                cn_ratio=0.0,
                lang_prior=0.08,
                is_ver_lex=True,
                is_clean_en=True,
                cjk_ctx=True,
                orig_idx=1,
                baseline_theta=self.base_theta,
            )
            queries.append(
                {
                    "id": f"cn_{i}",
                    "expected": "可是",
                    "is_pure_cn_target": True,
                    "candidates": [cn_c, en_c],
                }
            )

            # Pure EN query with high languagePrior where EN should win
            cn_c2 = _make_cand(
                "可是",
                p1=-3.0,
                p2=-4.8,
                has_en=False,
                cn_ratio=1.0,
                lang_prior=0.92,
                is_ver_lex=True,
                cjk_ctx=False,
                orig_idx=0,
                baseline_theta=self.base_theta,
            )
            en_c2 = _make_cand(
                "case",
                p1=-3.4,
                p2=-5.3,
                has_en=True,
                cn_ratio=0.0,
                lang_prior=0.92,
                is_ver_lex=True,
                is_clean_en=True,
                cjk_ctx=False,
                orig_idx=1,
                baseline_theta=self.base_theta,
            )
            queries.append(
                {
                    "id": f"en_{i}",
                    "expected": "case",
                    "is_pure_cn_target": False,
                    "candidates": [cn_c2, en_c2],
                }
            )

        base_m = trc.evaluate_queries(queries, self.base_theta, self.base_theta)
        self.assertGreater(base_m.cn_hijack_fp, 0)

        fitted = trc.fit_calibrator(
            queries,
            self.base_theta,
            mode="extra_only",
            l2_anchor=0.01,
            hijack_penalty_weight=10.0,
            lr=0.1,
            epochs=80,
            seed=7,
        )
        fit_m = trc.evaluate_queries(queries, fitted, self.base_theta)
        self.assertEqual(fit_m.cn_hijack_fp, 0)
        self.assertGreater(fit_m.top1_exact, base_m.top1_exact)
        self.assertGreater(fitted[8], 0.5)  # positive lang_prior_en weight learned


if __name__ == "__main__":
    unittest.main()
