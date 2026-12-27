"""
BW-LEXGLUE-PRISM Core Mathematical & Legal-Review Primitives:
  1. Stateless 28-feature Legal Clause & Appellate Lexicon Extractor (0.000000 cross-row drift)
  2. Official ACL 2022 LexGLUE Metrics (Micro-F1, Macro-F1, ECE, Brier, NLL/BCE, Selective AURC & Acc@80%)
  3. Strictly Validation-Fit Non-Sharpening Temperature Scaling (T >= 1.0) & Convex Simplex Logit Pooling
     for both Multi-Class (LEDGAR, SCOTUS) and Multi-Label (UNFAIR-ToS, with val-only threshold tuning)
  4. Finite-Sample Mondrian Conformal (Multi-Class) & Conformal Legal-Review Abstention (Multi-Label)
  5. Exact Paired McNemar & 2,000-Resample Paired Bootstrap F1 Significance Tests
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit, logsumexp
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score


# ---------------------------------------------------------------------------
# 1. Stateless Legal Lexicon & Document Structure Extractor (28 features)
# ---------------------------------------------------------------------------
_LEGAL_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("unilateral_change", re.compile(r"\b(modify|change|amend|revise|alter|update)\b.{0,40}\b(any time|sole discretion|without notice|without prior)\b|\b(at any time|sole discretion)\b.{0,40}\b(modify|change|amend|revise)\b", re.I)),
    ("unilateral_term", re.compile(r"\b(terminate|suspend|cancel|discontinue)\b.{0,45}\b(any time|any reason|without notice|sole discretion|without cause)\b", re.I)),
    ("liability_cap", re.compile(r"\b(in no event|not be liable|no liability|limitation of liability|as is|as available|without warranty|consequential|incidental|punitive damages)\b", re.I)),
    ("arbitration", re.compile(r"\b(arbitration|arbitrator|binding arbitration|class action waiver|waive.{0,20}jury|aaa rules|jams)\b", re.I)),
    ("jurisdiction_venue", re.compile(r"\b(exclusive jurisdiction|courts located in|venue|personal jurisdiction|submit to the jurisdiction)\b", re.I)),
    ("choice_of_law", re.compile(r"\b(governed by|construed in accordance with|laws of the state|without regard to.{0,20}conflict of law)\b", re.I)),
    ("content_removal", re.compile(r"\b(remove|delete|disable|refuse)\b.{0,40}\b(content|material|posting|account|data)\b", re.I)),
    ("contract_by_using", re.compile(r"\b(by accessing|by using|continued use|constitutes.{0,20}acceptance|agree to be bound)\b", re.I)),
    ("sole_discretion", re.compile(r"\b(sole discretion|absolute discretion|without prior notice|reserves the right)\b", re.I)),
    ("waiver_indemnity", re.compile(r"\b(indemnify|hold harmless|defend and indemnify|waive|waiver of)\b", re.I)),
    ("confidentiality", re.compile(r"\b(confidential information|non-disclosure|proprietary|trade secret)\b", re.I)),
    ("assignment", re.compile(r"\b(assign|assignment|successors and assigns|delegat|transfer.{0,20}rights)\b", re.I)),
    ("severability", re.compile(r"\b(severab|invalid or unenforceable|entire agreement|supersedes all prior|counterparts)\b", re.I)),
    ("warranty_rep", re.compile(r"\b(represents and warrants|representation|covenant|hereby warrants)\b", re.I)),
    ("payment_tax", re.compile(r"\b(payment|invoice|fee|interest rate|withholding tax|reimburse|purchase price)\b", re.I)),
    ("ip_license", re.compile(r"\b(intellectual property|copyright|trademark|patent|royalty-free|non-exclusive license)\b", re.I)),
    ("force_majeure", re.compile(r"\b(force majeure|act of god|beyond.{0,20}reasonable control|written notice)\b", re.I)),
    ("amendment_clause", re.compile(r"\b(amended only|in writing signed by|modification of this agreement|supplement)\b", re.I)),
    ("const_amendment", re.compile(r"\b(first amendment|fourth amendment|fifth amendment|sixth amendment|eighth amendment|fourteenth amendment|constitution|constitutional)\b", re.I)),
    ("criminal_proc", re.compile(r"\b(defendant|indictment|conviction|miranda|habeas corpus|probable cause|search and seizure|sentenc|prosecut)\b", re.I)),
    ("civil_rights", re.compile(r"\b(equal protection|discrimination|civil rights|voting rights|title vii|desegregat|speech|religion)\b", re.I)),
    ("economic_comm", re.compile(r"\b(antitrust|sherman act|commerce clause|interstate commerce|bankruptcy|securities|patent|copyright|contract)\b", re.I)),
    ("tax_revenue", re.compile(r"\b(internal revenue|income tax|taxpayer|commissioner|taxation|estate tax|deduction)\b", re.I)),
    ("labor_union", re.compile(r"\b(national labor relations|nlrb|collective bargaining|union|strike|employer|employee)\b", re.I)),
    ("judicial_power", re.compile(r"\b(certiorari|standing|mootness|article iii|subject-matter jurisdiction|remand|writ of)\b", re.I)),
]


def extract_legal_lexicon_features(texts: list[str]) -> np.ndarray:
    """Stateless row-inductive 28-dim legal lexicon + structural feature matrix."""
    n = len(texts)
    n_pat = len(_LEGAL_PATTERNS)
    feats = np.zeros((n, n_pat + 3), dtype=np.float32)
    for i, raw in enumerate(texts):
        s = raw or ""
        n_chars = max(1, len(s))
        # Fast O(1)-bounded head+tail scan on ultra-long Supreme Court opinions (>16k chars)
        s_scan = (s[:12000] + "\n" + s[-4000:]) if n_chars > 16000 else s
        n_words = max(1, s.count(" ") + 1)
        for j, (_, pat) in enumerate(_LEGAL_PATTERNS):
            cnt = len(pat.findall(s_scan))
            feats[i, j] = math.log1p(cnt)
        feats[i, n_pat] = math.log1p(n_words)
        feats[i, n_pat + 1] = sum(1 for c in s_scan if c.isupper()) / max(1, len(s_scan))
        feats[i, n_pat + 2] = len(re.findall(r"\b\d+\s+(?:u\.s\.|u\.s\.c\.|f\.\d+d|s\.ct\.|section|sec\.)", s_scan, re.I)) / math.sqrt(max(1, s_scan.count(" ") + 1))
    return feats


# ---------------------------------------------------------------------------
# 2. Probability / Calibration / Selective Risk Helpers
# ---------------------------------------------------------------------------
def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def probs_to_logits_mc(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    p = p / np.sum(p, axis=1, keepdims=True)
    return np.log(p)


def probs_to_logits_ml(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return logit(p)


def compute_ece_multiclass(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    acc = (pred == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(acc[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def compute_ece_multilabel(Y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    """Pooled binary calibration error across all (N * C) clause probability judgments."""
    y = np.asarray(Y_true, dtype=np.float64).ravel()
    p = np.clip(np.asarray(probs, dtype=np.float64).ravel(), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (p > lo) & (p <= hi) if b > 0 else (p >= lo) & (p <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def compute_selective_metrics(correct: np.ndarray, confidence: np.ndarray) -> dict[str, float]:
    """Risk-coverage AURC and selective accuracy at 70/80/90/95% coverage."""
    correct = np.asarray(correct, dtype=np.float64)
    conf = np.asarray(confidence, dtype=np.float64)
    n = len(correct)
    order = np.argsort(-conf, kind="mergesort")
    c_sorted = correct[order]
    cum_err = np.cumsum(1.0 - c_sorted)
    ranks = np.arange(1, n + 1, dtype=np.float64)
    risks = cum_err / ranks
    aurc = float(np.mean(risks))
    out: dict[str, float] = {"aurc": round(aurc, 5)}
    for cov in (70, 80, 90, 95):
        k = max(1, int(round(n * (cov / 100.0))))
        out[f"acc_at_{cov}"] = round(float(c_sorted[:k].mean()), 4)
    return out


def eval_multiclass_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    probs = probs / np.sum(probs, axis=1, keepdims=True)
    y_pred = np.argmax(probs, axis=1)
    micro_f1 = float(f1_score(y_true, y_pred, average="micro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))
    ece = compute_ece_multiclass(y_true, probs)
    n, k = probs.shape
    oh = np.zeros((n, k), dtype=np.float64)
    oh[np.arange(n), y_true] = 1.0
    brier = float(np.mean(np.sum((probs - oh) ** 2, axis=1)))
    nll = float(-np.mean(np.log(np.clip(probs[np.arange(n), y_true], 1e-12, 1.0))))
    sel = compute_selective_metrics((y_pred == y_true).astype(np.float64), np.max(probs, axis=1))
    return {
        "micro_f1": round(micro_f1, 4),
        "macro_f1": round(macro_f1, 4),
        "accuracy": round(acc, 4),
        "ece": round(ece, 5),
        "brier": round(brier, 5),
        "nll": round(nll, 5),
        "selective": sel,
    }


def eval_multilabel_metrics(
    Y_true: np.ndarray,
    probs: np.ndarray,
    thresholds: np.ndarray | float = 0.5,
) -> dict[str, Any]:
    """
    Official ACL 2022 LexGLUE UNFAIR-ToS evaluation (coastalcph/lex-glue/experiments/unfair_tos.py):
    Appends the 9th 'fair / no-unfair-clause' column (sum == 0) when computing official micro_f1 and
    macro_f1 for exact apples-to-apples comparability with Chalkidis et al. (ACL 2022) Table 2,
    while ALSO reporting strict 8-class unfair-only micro_f1 and macro_f1 transparently.
    """
    Y_true = np.asarray(Y_true, dtype=np.int64)
    probs = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    thr = np.broadcast_to(np.asarray(thresholds, dtype=np.float64), probs.shape[1])
    Y_pred = (probs >= thr[None, :]).astype(np.int64)

    # Exact official ACL 2022 LexGLUE (8+1)-class micro & macro F1
    n, c = Y_true.shape
    yt9 = np.zeros((n, c + 1), dtype=np.int64)
    yt9[:, :-1] = Y_true
    yt9[:, -1] = (Y_true.sum(axis=1) == 0).astype(np.int64)
    yp9 = np.zeros((n, c + 1), dtype=np.int64)
    yp9[:, :-1] = Y_pred
    yp9[:, -1] = (Y_pred.sum(axis=1) == 0).astype(np.int64)
    micro_f1 = float(f1_score(yt9, yp9, average="micro", zero_division=0))
    macro_f1 = float(f1_score(yt9, yp9, average="macro", zero_division=0))

    # Strict 8-class unfair-only micro & macro F1
    u8_micro_f1 = float(f1_score(Y_true, Y_pred, average="micro", zero_division=0))
    u8_macro_f1 = float(f1_score(Y_true, Y_pred, average="macro", zero_division=0))

    exact_match = float(np.mean(np.all(Y_pred == Y_true, axis=1)))
    any_true = (Y_true.sum(axis=1) > 0).astype(np.int64)
    any_pred = (Y_pred.sum(axis=1) > 0).astype(np.int64)
    any_unfair_f1 = float(f1_score(any_true, any_pred, zero_division=0))
    ece = compute_ece_multilabel(Y_true, probs)
    brier = float(np.mean((probs - Y_true) ** 2))
    bce = float(-np.mean(Y_true * np.log(probs) + (1.0 - Y_true) * np.log(1.0 - probs)))
    # Selective risk ranked by exact joint predicted-vector probability P(Y = Y_hat | x)
    # (threshold-invariant proper confidence: avoids raw |p - thr| distortion under non-0.5 thresholds)
    joint_conf = np.prod(np.where(Y_pred == 1, probs, 1.0 - probs), axis=1)
    exact_correct = np.all(Y_pred == Y_true, axis=1).astype(np.float64)
    sel = compute_selective_metrics(exact_correct, joint_conf)
    return {
        "micro_f1": round(micro_f1, 4),
        "macro_f1": round(macro_f1, 4),
        "unfair8_micro_f1": round(u8_micro_f1, 4),
        "unfair8_macro_f1": round(u8_macro_f1, 4),
        "accuracy": round(exact_match, 4),
        "any_unfair_f1": round(any_unfair_f1, 4),
        "ece": round(ece, 5),
        "brier": round(brier, 5),
        "nll": round(bce, 5),
        "selective": sel,
    }


# ---------------------------------------------------------------------------
# 3. Non-Sharpening Temperature Calibration (T >= 1.0) & Convex Simplex Pooling
# ---------------------------------------------------------------------------
def fit_temperature_mc(logits: np.ndarray, y_true: np.ndarray) -> float:
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    idx = np.arange(len(y))

    def obj(tau: np.ndarray) -> float:
        T = math.exp(float(tau[0]))
        zs = z / T
        lse = logsumexp(zs, axis=1)
        return float(np.mean(lse - zs[idx, y]))

    res = minimize(obj, x0=np.array([0.0]), method="L-BFGS-B", bounds=[(0.0, 2.5)])
    return float(math.exp(float(res.x[0])))


def fit_temperature_ml(logits: np.ndarray, Y_true: np.ndarray) -> float:
    z = np.asarray(logits, dtype=np.float64)
    Y = np.asarray(Y_true, dtype=np.float64)

    def obj(tau: np.ndarray) -> float:
        T = math.exp(float(tau[0]))
        zs = z / T
        # Stable BCE: max(zs, 0) - zs * Y + log(1 + exp(-|zs|))
        loss = np.maximum(zs, 0.0) - zs * Y + np.log1p(np.exp(-np.abs(zs)))
        return float(np.mean(loss))

    res = minimize(obj, x0=np.array([0.0]), method="L-BFGS-B", bounds=[(0.0, 2.5)])
    return float(math.exp(float(res.x[0])))


def fit_multiclass_prism(
    val_logits_list: list[np.ndarray],
    y_val: np.ndarray,
) -> dict[str, Any]:
    """Strictly validation-fit non-sharpening T_m >= 1.0 + convex NLL simplex weights + post-pool T >= 1.0."""
    y = np.asarray(y_val, dtype=np.int64)
    idx = np.arange(len(y))
    m = len(val_logits_list)
    temps = [fit_temperature_mc(z, y) for z in val_logits_list]
    cal_logp = []
    for z, T in zip(val_logits_list, temps):
        zs = np.asarray(z, dtype=np.float64) / T
        cal_logp.append(zs - logsumexp(zs, axis=1, keepdims=True))
    stack = np.stack(cal_logp, axis=0)  # (M, N, K)

    def obj(u: np.ndarray) -> float:
        eu = np.exp(u - np.max(u))
        w = eu / np.sum(eu)
        pooled = np.tensordot(w, stack, axes=(0, 0))
        lse = logsumexp(pooled, axis=1)
        return float(np.mean(lse - pooled[idx, y])) + 1e-4 * float(np.sum(w ** 2))

    res = minimize(obj, x0=np.zeros(m), method="BFGS")
    eu = np.exp(res.x - np.max(res.x))
    weights = (eu / np.sum(eu)).tolist()
    pooled_val = np.tensordot(np.array(weights), stack, axes=(0, 0))
    t_pool = fit_temperature_mc(pooled_val, y)
    return {"temps": temps, "weights": weights, "t_pool": t_pool}


def apply_multiclass_prism(
    logits_list: list[np.ndarray],
    params: dict[str, Any],
) -> np.ndarray:
    cal_logp = []
    for z, T in zip(logits_list, params["temps"]):
        zs = np.asarray(z, dtype=np.float64) / float(T)
        cal_logp.append(zs - logsumexp(zs, axis=1, keepdims=True))
    stack = np.stack(cal_logp, axis=0)
    pooled = np.tensordot(np.asarray(params["weights"], dtype=np.float64), stack, axes=(0, 0))
    return softmax_np(pooled / float(params["t_pool"]))


def fit_multilabel_prism(
    val_logits_list: list[np.ndarray],
    Y_val: np.ndarray,
) -> dict[str, Any]:
    """Strictly validation-fit non-sharpening T_m >= 1.0 + convex BCE simplex weights + val-only per-class thresholds."""
    Y = np.asarray(Y_val, dtype=np.float64)
    m = len(val_logits_list)
    temps = [fit_temperature_ml(z, Y) for z in val_logits_list]
    cal_z = [np.asarray(z, dtype=np.float64) / T for z, T in zip(val_logits_list, temps)]
    stack = np.stack(cal_z, axis=0)  # (M, N, C)

    def obj(u: np.ndarray) -> float:
        eu = np.exp(u - np.max(u))
        w = eu / np.sum(eu)
        pooled = np.tensordot(w, stack, axes=(0, 0))
        loss = np.maximum(pooled, 0.0) - pooled * Y + np.log1p(np.exp(-np.abs(pooled)))
        return float(np.mean(loss)) + 1e-4 * float(np.sum(w ** 2))

    res = minimize(obj, x0=np.zeros(m), method="BFGS")
    eu = np.exp(res.x - np.max(res.x))
    weights = (eu / np.sum(eu)).tolist()
    pooled_val = np.tensordot(np.array(weights), stack, axes=(0, 0))
    t_pool = fit_temperature_ml(pooled_val, Y)
    p_val = expit(pooled_val / t_pool)

    # Strictly validation-only per-class threshold search with mild regularization toward 0.50
    C = Y.shape[1]
    thresholds = []
    grid = np.linspace(0.20, 0.80, 61)
    for c in range(C):
        yc = Y[:, c].astype(np.int64)
        pc = p_val[:, c]
        best_thr = 0.50
        best_score = -1.0
        for t in grid:
            pred = (pc >= t).astype(np.int64)
            f1 = float(f1_score(yc, pred, zero_division=0))
            # Tiny quadratic tie-breaker toward 0.50 to prevent flat-plateau drift
            score = f1 - 0.002 * ((t - 0.50) ** 2)
            if score > best_score:
                best_score = score
                best_thr = float(t)
        thresholds.append(round(best_thr, 3))

    return {"temps": temps, "weights": weights, "t_pool": t_pool, "thresholds": thresholds}


def apply_multilabel_prism(
    logits_list: list[np.ndarray],
    params: dict[str, Any],
) -> np.ndarray:
    cal_z = [np.asarray(z, dtype=np.float64) / float(T) for z, T in zip(logits_list, params["temps"])]
    stack = np.stack(cal_z, axis=0)
    pooled = np.tensordot(np.asarray(params["weights"], dtype=np.float64), stack, axes=(0, 0))
    return expit(pooled / float(params["t_pool"]))


# ---------------------------------------------------------------------------
# 4. Conformal Governance: Multi-Class Mondrian & Multi-Label Legal Abstention
# ---------------------------------------------------------------------------
def _finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    if n == 0:
        return 1.0
    level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def fit_and_eval_mondrian_mc(
    val_probs: np.ndarray,
    y_val: np.ndarray,
    test_probs: np.ndarray,
    y_test: np.ndarray,
    alpha: float = 0.10,
    min_class_n: int = 10,
) -> dict[str, Any]:
    """
    Finite-sample Mondrian class-conditional conformal sets for multi-class legal provisions.
    For rare classes with < min_class_n validation samples (e.g. tail clauses in 100-class LEDGAR),
    falls back smoothly to the global split-conformal quantile to avoid vacuous q=1.0 inflation.
    """
    vp = np.asarray(val_probs, dtype=np.float64)
    yv = np.asarray(y_val, dtype=np.int64)
    tp = np.asarray(test_probs, dtype=np.float64)
    yt = np.asarray(y_test, dtype=np.int64)
    n_classes = vp.shape[1]

    val_scores = 1.0 - vp[np.arange(len(yv)), yv]
    q_global = _finite_sample_quantile(val_scores, alpha)
    q_cls = np.full(n_classes, q_global, dtype=np.float64)
    for c in range(n_classes):
        mask = yv == c
        if int(mask.sum()) >= min_class_n:
            q_cls[c] = _finite_sample_quantile(val_scores[mask], alpha)

    # Prediction set membership: 1 - p(c|x) <= q_c
    in_set = (1.0 - tp) <= q_cls[None, :]
    covered = in_set[np.arange(len(yt)), yt]
    set_sizes = in_set.sum(axis=1)
    singletons = set_sizes == 1
    singleton_rate = float(singletons.mean())
    if singletons.any():
        singleton_acc = float(covered[singletons].mean())
    else:
        singleton_acc = 0.0

    # Per-class coverage for classes with >= min_class_n test samples
    per_cls_cov = []
    for c in range(n_classes):
        m = yt == c
        if int(m.sum()) >= min_class_n:
            per_cls_cov.append(float(covered[m].mean()))
    min_cls_cov = min(per_cls_cov) if per_cls_cov else float(covered.mean())

    return {
        "alpha": alpha,
        "target_coverage": round(1.0 - alpha, 4),
        "empirical_coverage": round(float(covered.mean()), 4),
        "min_major_class_coverage": round(min_cls_cov, 4),
        "avg_set_size": round(float(set_sizes.mean()), 4),
        "singleton_auto_clear_rate": round(singleton_rate, 4),
        "singleton_auto_clear_acc": round(singleton_acc, 4),
    }


def fit_and_eval_conformal_multilabel(
    val_probs: np.ndarray,
    Y_val: np.ndarray,
    test_probs: np.ndarray,
    Y_test: np.ndarray,
    alpha: float = 0.10,
) -> dict[str, Any]:
    """
    Finite-sample split-conformal legal-review abstention for multi-label UNFAIR-ToS:
    On validation, compute non-conformity score s_pos = 1 - p_c for every true unfair clause (i, c)
    with Y_val[i, c] == 1, yielding threshold p_cut = 1 - q_{1-alpha}(s_pos).
    At test time, any clause whose max unfair probability < p_cut is Auto-Cleared as Fair
    without lawyer review; clauses >= p_cut are flagged/escalated. Guarantees >= (1-alpha)
    unfair-clause recall/coverage in finite samples while quantifying auto-clear throughput & safety.
    """
    vp = np.asarray(val_probs, dtype=np.float64)
    Yv = np.asarray(Y_val, dtype=np.int64)
    tp = np.asarray(test_probs, dtype=np.float64)
    Yt = np.asarray(Y_test, dtype=np.int64)

    # Positive-instance clause non-conformity scores
    pos_scores = 1.0 - vp[Yv == 1]
    q_pos = _finite_sample_quantile(pos_scores, alpha)
    p_cut = max(0.0, 1.0 - q_pos)

    # Document-level risk: max probability across all 8 unfair categories
    test_max_p = np.max(tp, axis=1)
    auto_clear_mask = test_max_p < p_cut
    escalated_mask = ~auto_clear_mask

    # Clause-level recall of conformal inclusion set {c : p_c >= p_cut}
    conformal_pred = tp >= p_cut
    true_pos_mask = Yt == 1
    clause_recall_cov = float(conformal_pred[true_pos_mask].mean()) if true_pos_mask.any() else 1.0

    # Document-level recall of unfair sentences (at least 1 unfair clause present -> must be escalated)
    has_unfair = Yt.sum(axis=1) > 0
    doc_unfair_recall = float(escalated_mask[has_unfair].mean()) if has_unfair.any() else 1.0

    auto_clear_rate = float(auto_clear_mask.mean())
    if auto_clear_mask.any():
        auto_clear_safety = float((~has_unfair[auto_clear_mask]).mean())
    else:
        auto_clear_safety = 1.0

    return {
        "alpha": alpha,
        "target_coverage": round(1.0 - alpha, 4),
        "p_cut_threshold": round(p_cut, 5),
        "unfair_clause_coverage": round(clause_recall_cov, 4),
        "unfair_doc_recall": round(doc_unfair_recall, 4),
        "auto_clear_rate": round(auto_clear_rate, 4),
        "auto_clear_safety_rate": round(auto_clear_safety, 4),
        "avg_flagged_labels": round(float(conformal_pred.sum(axis=1).mean()), 4),
    }


# ---------------------------------------------------------------------------
# 5. Exact Paired Significance (McNemar + 2,000-Bootstrap Micro/Macro F1)
# ---------------------------------------------------------------------------
def paired_significance_mc(
    y_true: np.ndarray,
    p_prism: np.ndarray,
    p_base: np.ndarray,
    n_boot: int = 2000,
    seed: int = 2026,
) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.argmax(p_prism, axis=1)
    yb = np.argmax(p_base, axis=1)
    cp = yp == yt
    cb = yb == yt
    wins = int(np.sum(cp & (~cb)))
    losses = int(np.sum((~cp) & cb))
    n_disc = wins + losses
    p_mc = float(binomtest(wins, n_disc, 0.5, alternative="two-sided").pvalue) if n_disc > 0 else 1.0

    micro_p = float(f1_score(yt, yp, average="micro", zero_division=0))
    micro_b = float(f1_score(yt, yb, average="micro", zero_division=0))
    macro_p = float(f1_score(yt, yp, average="macro", zero_division=0))
    macro_b = float(f1_score(yt, yb, average="macro", zero_division=0))

    # Fast vectorized bootstrap for macro-F1 delta using class confusion counts
    rng = np.random.default_rng(seed)
    n = len(yt)
    n_cls = p_prism.shape[1]
    boot_diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt_b = yt[idx]
        yp_b = yp[idx]
        yb_b = yb[idx]
        f1_p = _fast_macro_f1(yt_b, yp_b, n_cls)
        f1_b = _fast_macro_f1(yt_b, yb_b, n_cls)
        boot_diffs[b] = f1_p - f1_b
    p_boot = float(2.0 * min(np.mean(boot_diffs <= 0.0), np.mean(boot_diffs >= 0.0)))
    p_boot = min(1.0, max(p_boot, 1.0 / (n_boot + 1)))

    return {
        "mcnemar_wins": wins,
        "mcnemar_losses": losses,
        "micro_f1_delta_pp": round((micro_p - micro_b) * 100.0, 2),
        "macro_f1_delta_pp": round((macro_p - macro_b) * 100.0, 2),
        "mcnemar_p": p_mc,
        "bootstrap_macro_f1_p": round(p_boot, 6),
    }


def _fast_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_cls: int) -> float:
    tp = np.bincount(y_true[y_true == y_pred], minlength=n_cls).astype(np.float64)
    fp = np.bincount(y_pred[y_true != y_pred], minlength=n_cls).astype(np.float64)
    fn = np.bincount(y_true[y_true != y_pred], minlength=n_cls).astype(np.float64)
    denom = 2.0 * tp + fp + fn
    f1 = np.where(denom > 0, (2.0 * tp) / np.maximum(denom, 1.0), 0.0)
    # Match sklearn average="macro": average over classes present in y_true or y_pred
    present = (tp + fp + fn) > 0
    return float(f1[present].mean()) if present.any() else 0.0


def paired_significance_ml(
    Y_true: np.ndarray,
    Y_pred_prism: np.ndarray,
    Y_pred_base: np.ndarray,
    n_boot: int = 2000,
    seed: int = 2026,
) -> dict[str, Any]:
    Yt = np.asarray(Y_true, dtype=np.int64)
    Yp = np.asarray(Y_pred_prism, dtype=np.int64)
    Yb = np.asarray(Y_pred_base, dtype=np.int64)
    cp = np.all(Yp == Yt, axis=1)
    cb = np.all(Yb == Yt, axis=1)
    wins = int(np.sum(cp & (~cb)))
    losses = int(np.sum((~cp) & cb))
    n_disc = wins + losses
    p_mc = float(binomtest(wins, n_disc, 0.5, alternative="two-sided").pvalue) if n_disc > 0 else 1.0

    # Official ACL 2022 LexGLUE (8+1)-class representation for exact bootstrap parity
    n, c = Yt.shape
    Yt9 = np.zeros((n, c + 1), dtype=np.int64)
    Yt9[:, :-1] = Yt
    Yt9[:, -1] = (Yt.sum(axis=1) == 0).astype(np.int64)
    Yp9 = np.zeros((n, c + 1), dtype=np.int64)
    Yp9[:, :-1] = Yp
    Yp9[:, -1] = (Yp.sum(axis=1) == 0).astype(np.int64)
    Yb9 = np.zeros((n, c + 1), dtype=np.int64)
    Yb9[:, :-1] = Yb
    Yb9[:, -1] = (Yb.sum(axis=1) == 0).astype(np.int64)

    micro_p = float(f1_score(Yt9, Yp9, average="micro", zero_division=0))
    micro_b = float(f1_score(Yt9, Yb9, average="micro", zero_division=0))
    macro_p = float(f1_score(Yt9, Yp9, average="macro", zero_division=0))
    macro_b = float(f1_score(Yt9, Yb9, average="macro", zero_division=0))

    rng = np.random.default_rng(seed)
    boot_micro = np.empty(n_boot, dtype=np.float64)
    boot_macro = np.empty(n_boot, dtype=np.float64)
    tp_p = (Yt9 & Yp9).astype(np.int32)
    fp_p = ((1 - Yt9) & Yp9).astype(np.int32)
    fn_p = (Yt9 & (1 - Yp9)).astype(np.int32)
    tp_b = (Yt9 & Yb9).astype(np.int32)
    fp_b = ((1 - Yt9) & Yb9).astype(np.int32)
    fn_b = (Yt9 & (1 - Yb9)).astype(np.int32)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        tpp, fpp, fnp = tp_p[idx].sum(0), fp_p[idx].sum(0), fn_p[idx].sum(0)
        tpb, fpb, fnb = tp_b[idx].sum(0), fp_b[idx].sum(0), fn_b[idx].sum(0)
        # Micro
        dp_mic = 2 * tpp.sum() + fpp.sum() + fnp.sum()
        db_mic = 2 * tpb.sum() + fpb.sum() + fnb.sum()
        boot_micro[b] = (2 * tpp.sum() / dp_mic if dp_mic else 0.0) - (2 * tpb.sum() / db_mic if db_mic else 0.0)
        # Macro
        dp_mac = 2 * tpp + fpp + fnp
        db_mac = 2 * tpb + fpb + fnb
        fp_c = np.where(dp_mac > 0, (2 * tpp) / np.maximum(dp_mac, 1), 0.0)
        fb_c = np.where(db_mac > 0, (2 * tpb) / np.maximum(db_mac, 1), 0.0)
        boot_macro[b] = float(fp_c.mean() - fb_c.mean())

    p_micro = float(2.0 * min(np.mean(boot_micro <= 0.0), np.mean(boot_micro >= 0.0)))
    p_macro = float(2.0 * min(np.mean(boot_macro <= 0.0), np.mean(boot_macro >= 0.0)))
    return {
        "mcnemar_wins": wins,
        "mcnemar_losses": losses,
        "micro_f1_delta_pp": round((micro_p - micro_b) * 100.0, 2),
        "macro_f1_delta_pp": round((macro_p - macro_b) * 100.0, 2),
        "mcnemar_p": p_mc,
        "bootstrap_micro_f1_p": round(min(1.0, max(p_micro, 1.0 / (n_boot + 1))), 6),
        "bootstrap_macro_f1_p": round(min(1.0, max(p_macro, 1.0 / (n_boot + 1))), 6),
    }
