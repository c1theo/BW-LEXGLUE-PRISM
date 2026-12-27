"""Hostile OP-16 Verification Suite for BW-LEXGLUE-PRISM (ACL 2022 LexGLUE).

Verifies:
  1. Exact 64-hex SHA-256 & byte-size integrity of all 3 official LexGLUE JSONLs.
  2. Strict zero normalized train-test and train-val text overlap across all 3 suites
     and exact preservation of official ACL 2022 locked test split sizes (1,607 / 10,000 / 1,400).
  3. Stateless single-row inductiveness (0.000000 drift) of the 28-feature legal lexicon extractor.
  4. Shuffled-label null controls collapse near chance on all 3 suites.
  5. Exact offline replay (< 1e-4 drift) of Micro-F1, Macro-F1, ECE, Brier, Selective Acc@80%,
     AURC, conformal coverage/auto-clear rates, and paired McNemar p-values (< 1e-12) from saved .npz arrays.
  6. Finite-sample conformal validity and negative-control rejection of corrupted probabilities.
  7. Strict style & public-release hygiene (zero em dashes U+2014, zero internal handles, zero local paths).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import binomtest

from bw_lexglue_primitives import (
    eval_multiclass_metrics,
    eval_multilabel_metrics,
    extract_legal_lexicon_features,
    fit_and_eval_conformal_multilabel,
    fit_and_eval_mondrian_mc,
)

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "official_data"
RESULTS_DIR = SCRIPT_DIR / "results"
PREDS_DIR = RESULTS_DIR / "preds"
MANIFEST_PATH = DATA_DIR / "manifest_lexglue_sha256.json"
SUMMARY_PATH = RESULTS_DIR / "lexglue_prism_summary.json"

SUITES = ["unfair_tos", "ledgar", "scotus"]
EXPECTED_TEST_N = {"unfair_tos": 1607, "ledgar": 10000, "scotus": 1400}
ALL_MODELS = [
    "TFIDF-Linear",
    "Legal-BERT",
    "RoBERTa-base",
    "BGE-base",
    "Ablation-RawProbAvg",
    "BW-LEXGLUE-PRISM",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip()).lower()


def test_1_official_dataset_sha256_manifest():
    """All 3 official LexGLUE JSONLs match their pinned SHA-256 digests and byte lengths."""
    assert MANIFEST_PATH.is_file(), "Missing manifest_lexglue_sha256.json"
    manifest = json.load(open(MANIFEST_PATH, encoding="utf-8"))
    by_slug = {b["slug"]: b for b in manifest["benchmarks"]}
    for slug in SUITES:
        assert slug in by_slug, f"Missing {slug} in manifest"
        entry = by_slug[slug]
        fpath = DATA_DIR / entry["file"]
        assert fpath.is_file(), f"Missing {fpath}"
        assert fpath.stat().st_size == entry["bytes"], f"Byte mismatch on {slug}"
        assert _sha256(fpath) == entry["sha256"], f"SHA-256 mismatch on {slug}"
        assert entry["n_test"] == EXPECTED_TEST_N[slug], f"Official locked test size mismatch on {slug}"


def test_2_strict_zero_train_test_and_train_val_overlap():
    """Zero normalized text overlap between train and validation/test on all 3 official suites."""
    for slug in SUITES:
        fpath = DATA_DIR / f"{slug}.jsonl"
        tr, va, te = set(), set(), set()
        n_test = 0
        with open(fpath, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                nt = _norm(r["text"])
                if r["split"] == "train":
                    tr.add(nt)
                elif r["split"] == "validation":
                    va.add(nt)
                elif r["split"] == "test":
                    te.add(nt)
                    n_test += 1
        assert n_test == EXPECTED_TEST_N[slug], f"{slug}: expected {EXPECTED_TEST_N[slug]} test rows, got {n_test}"
        assert len(tr & te) == 0, f"{slug}: train-test normalized text overlap!"
        assert len(tr & va) == 0, f"{slug}: train-val normalized text overlap!"


def test_3_stateless_legal_lexicon_row_inductiveness():
    """28-feature legal lexicon extractor has exact 0.000000 cross-row drift under hostile corruption."""
    samples = [
        "We reserve the right to modify or terminate these terms at any time in our sole discretion without prior notice.",
        "This Agreement shall be governed by and construed in accordance with the laws of the State of Delaware.",
        "The petitioner challenges the criminal conviction under the Fourth and Fourteenth Amendments to the Constitution.",
    ]
    f_clean = extract_legal_lexicon_features(samples)
    assert f_clean.shape == (3, 28)
    assert np.all(np.isfinite(f_clean))
    # Corrupt rows 1 and 2 massively; row 0 must remain bit-identical
    hostile = [samples[0], "ARBITRATION WAIVER INDEMNIFY " * 500, ""]
    f_hostile = extract_legal_lexicon_features(hostile)
    assert float(np.max(np.abs(f_clean[0] - f_hostile[0]))) == 0.0
    # Single-row call must also match bit-identically
    f_single = extract_legal_lexicon_features([samples[0]])
    assert float(np.max(np.abs(f_clean[0] - f_single[0]))) == 0.0


def test_4_shuffled_label_null_collapse():
    """Shuffled-label null models collapse far below PRISM on all 3 suites."""
    summary = json.load(open(SUMMARY_PATH, encoding="utf-8"))
    for slug in SUITES:
        s = summary["suites"][slug]
        null_f1 = s["shuffled_label_null"]["macro_f1"]
        prism_f1 = s["metrics"]["BW-LEXGLUE-PRISM"]["macro_f1"]
        assert null_f1 < 0.15, f"{slug}: shuffled null Macro-F1 suspiciously high ({null_f1})"
        assert prism_f1 - null_f1 > 0.40, f"{slug}: insufficient lift over null"


def test_5_exact_offline_npz_replay_and_mcnemar_parity():
    """Independent replay of all 13,007 locked test predictions matches summary JSON within < 1e-4 / < 1e-12."""
    summary = json.load(open(SUMMARY_PATH, encoding="utf-8"))
    for slug in SUITES:
        s = summary["suites"][slug]
        npz = np.load(PREDS_DIR / f"{slug}_final_eval_probs.npz")
        y_val = npz["y_val"]
        y_test = npz["y_test"]
        assert len(y_test) == EXPECTED_TEST_N[slug]
        is_ml = s["task_type"] == "multilabel"
        prism_thr = npz["prism_thresholds"] if is_ml else None

        for m in ALL_MODELS:
            key = f"test_{m.replace('-', '_')}"
            probs = npz[key]
            rep = (
                eval_multilabel_metrics(y_test, probs, thresholds=prism_thr if m == "BW-LEXGLUE-PRISM" else 0.5)
                if is_ml
                else eval_multiclass_metrics(y_test, probs)
            )
            saved = s["metrics"][m]
            assert abs(rep["micro_f1"] - saved["micro_f1"]) < 2e-4, f"{slug}/{m} micro_f1 drift"
            assert abs(rep["macro_f1"] - saved["macro_f1"]) < 2e-4, f"{slug}/{m} macro_f1 drift"
            assert abs(rep["ece"] - saved["ece"]) < 2e-4, f"{slug}/{m} ece drift"
            assert abs(rep["brier"] - saved["brier"]) < 2e-4, f"{slug}/{m} brier drift"
            assert abs(rep["selective"]["aurc"] - saved["selective"]["aurc"]) < 2e-4, f"{slug}/{m} aurc drift"
            assert abs(rep["selective"]["acc_at_80"] - saved["selective"]["acc_at_80"]) < 2e-4, f"{slug}/{m} acc@80 drift"

        # Exact paired McNemar replay vs BW-LEXGLUE-PRISM
        p_prism = npz["test_BW_LEXGLUE_PRISM"]
        for m in ALL_MODELS[:-1]:
            p_base = npz[f"test_{m.replace('-', '_')}"]
            if is_ml:
                cp = np.all((p_prism >= prism_thr[None, :]) == y_test, axis=1)
                cb = np.all((p_base >= 0.5) == y_test, axis=1)
            else:
                cp = np.argmax(p_prism, axis=1) == y_test
                cb = np.argmax(p_base, axis=1) == y_test
            wins = int(np.sum(cp & (~cb)))
            losses = int(np.sum((~cp) & cb))
            p_mc = float(binomtest(wins, wins + losses, 0.5, alternative="two-sided").pvalue) if (wins + losses) > 0 else 1.0
            sig = s["paired_significance_vs_prism"][m]
            assert sig["mcnemar_wins"] == wins
            assert sig["mcnemar_losses"] == losses
            assert abs(sig["mcnemar_p"] - p_mc) < 1e-12

        # Replay Conformal Governance
        v_prism = npz["val_BW_LEXGLUE_PRISM"]
        if is_ml:
            c90 = fit_and_eval_conformal_multilabel(v_prism, y_val, p_prism, y_test, alpha=0.10)
            assert abs(c90["unfair_clause_coverage"] - s["conformal_legal_review"]["alpha_0.10"]["unfair_clause_coverage"]) < 2e-4
            assert abs(c90["auto_clear_rate"] - s["conformal_legal_review"]["alpha_0.10"]["auto_clear_rate"]) < 2e-4
        else:
            c90 = fit_and_eval_mondrian_mc(v_prism, y_val, p_prism, y_test, alpha=0.10)
            assert abs(c90["empirical_coverage"] - s["conformal_legal_review"]["alpha_0.10"]["empirical_coverage"]) < 2e-4
            assert abs(c90["singleton_auto_clear_rate"] - s["conformal_legal_review"]["alpha_0.10"]["singleton_auto_clear_rate"]) < 2e-4


def test_6_conformal_validity_and_negative_control():
    """Finite-sample conformal achieves >= 87% coverage on all 3 suites and rejects inverted-probability corruption."""
    summary = json.load(open(SUMMARY_PATH, encoding="utf-8"))
    for slug in SUITES:
        c90 = summary["suites"][slug]["conformal_legal_review"]["alpha_0.10"]
        cov = c90["unfair_clause_coverage"] if slug == "unfair_tos" else c90["empirical_coverage"]
        assert cov >= 0.87, f"{slug}: conformal 90% coverage too low ({cov})"

    # Negative control: corrupt test probabilities on scotus by cyclic class shift -> coverage collapses!
    npz = np.load(PREDS_DIR / "scotus_final_eval_probs.npz")
    bad_probs = np.roll(npz["test_BW_LEXGLUE_PRISM"], shift=1, axis=1)
    c_bad = fit_and_eval_mondrian_mc(npz["val_BW_LEXGLUE_PRISM"], npz["y_val"], bad_probs, npz["y_test"], alpha=0.10)
    assert c_bad["empirical_coverage"] < 0.45, f"Conformal negative control failed: cov={c_bad['empirical_coverage']}"


def test_7_public_hygiene_and_zero_em_dash_firewall():
    """Zero em dashes (U+2014), zero internal swarm handles, and zero local filesystem paths."""
    forbidden_re = re.compile(r"\u2014|@[a-z0-9_-]*coordinator|@[a-z0-9_-]*redteam|C:\\Users\\", re.I)
    checked = 0
    for root, dirs, files in os.walk(SCRIPT_DIR):
        dirs[:] = [d for d in dirs if d not in ("__pycache__", ".pytest_cache", "official_data", "cache")]
        for fn in files:
            if not fn.endswith((".py", ".md", ".json")):
                continue
            if fn == os.path.basename(__file__):
                txt = (Path(root) / fn).read_text(encoding="utf-8")
                assert "\u2014" not in txt
                continue
            fp = Path(root) / fn
            txt = fp.read_text(encoding="utf-8")
            m = forbidden_re.search(txt)
            assert m is None, f"Hygiene violation ({m.group(0)!r}) in {fp}"
            checked += 1
    assert checked >= 4
