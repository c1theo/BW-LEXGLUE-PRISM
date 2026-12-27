"""Render crisp 300-DPI 3-panel executive dashboard for BW-LEXGLUE-PRISM (ACL 2022 LexGLUE)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = SCRIPT_DIR / "results"
SUMMARY_PATH = RESULTS_DIR / "lexglue_prism_summary.json"
OUT_PNG = RESULTS_DIR / "lexglue_prism_dashboard.png"


def main() -> None:
    summary = json.load(open(SUMMARY_PATH, encoding="utf-8"))
    suites = ["unfair_tos", "scotus", "ledgar"]
    suite_labels = [
        "UNFAIR-ToS\n(EU ToS, 8-ML)",
        "SCOTUS\n(Appellate, 13-Cls)",
        "LEDGAR\n(SEC, 100-Cls)",
    ]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.8,
    })

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.3), dpi=300)
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # Panel A: Per-Suite Official Macro-F1 vs Legal-BERT, ACL2022 & RawProbAvg
    # ------------------------------------------------------------------
    ax = axes[0]
    models_a = [
        ("TFIDF-Linear", "#94a3b8"),
        ("Legal-BERT", "#f59e0b"),
        ("RoBERTa-base", "#60a5fa"),
        ("BGE-base", "#818cf8"),
        ("Ablation-RawProbAvg", "#334155"),
        ("BW-LEXGLUE-PRISM", "#0f766e"),
    ]
    x = np.arange(len(suites))
    w = 0.132
    for idx, (m, col) in enumerate(models_a):
        vals = [summary["suites"][s]["metrics"][m]["macro_f1"] * 100.0 for s in suites]
        offset = (idx - (len(models_a) - 1) / 2.0) * w
        bars = ax.bar(x + offset, vals, width=w * 0.92, label=m, color=col, edgecolor="white", linewidth=0.5, zorder=3)
        if m == "BW-LEXGLUE-PRISM":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2.0, v + 1.1, f"{v:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0f766e")

    # Mark published ACL 2022 Legal-BERT Table 2 reference with red dashed ticks
    pub_vals = [summary["suites"][s]["published_acl2022_reference"]["Legal-BERT (ACL 2022)"]["macro_f1"] * 100.0 for s in suites]
    for xi, pv in zip(x, pub_vals):
        ax.plot([xi - 0.41, xi + 0.41], [pv, pv], color="#dc2626", linestyle="--", linewidth=1.3, zorder=5,
                label="Published ACL 2022 Legal-BERT" if xi == 0 else None)

    ax.set_xticks(x)
    ax.set_xticklabels(suite_labels, fontsize=8.8)
    ax.set_ylabel("Official Macro-F1 (%)", fontweight="bold")
    ax.set_ylim(0, 115)
    ax.set_title("A. Official LexGLUE Macro-F1 (Locked Test)")
    ax.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", fontsize=6.9, ncol=2, frameon=True, facecolor="white", framealpha=0.95)

    # ------------------------------------------------------------------
    # Panel B: 3-Suite Calibration (ECE) & Selective Risk (AURC)
    # ------------------------------------------------------------------
    ax = axes[1]
    order_b = [
        "TFIDF-Linear",
        "Legal-BERT",
        "RoBERTa-base",
        "BGE-base",
        "Ablation-RawProbAvg",
        "BW-LEXGLUE-PRISM",
    ]
    short_b = ["TFIDF\nLinear", "Legal-\nBERT", "RoBERTa\nbase", "BGE\nbase", "RawAvg\n(Abl.)", "BW-LEXGLUE\nPRISM"]
    ece_vals = [summary["macro_aggregate"][m]["mean_ece"] * 100.0 for m in order_b]
    aurc_vals = [summary["macro_aggregate"][m]["mean_aurc"] * 100.0 for m in order_b]
    xb = np.arange(len(order_b))
    bw = 0.36
    b1 = ax.bar(xb - bw / 2, ece_vals, width=bw, color=["#cbd5e1"] * 5 + ["#0f766e"], edgecolor="#475569", linewidth=0.5, label="Mean ECE (x100, Lower=Better)", zorder=3)
    b2 = ax.bar(xb + bw / 2, aurc_vals, width=bw, color=["#fed7aa"] * 5 + ["#0284c7"], edgecolor="#475569", linewidth=0.5, label="Mean AURC (x100, Lower=Better)", zorder=3)
    for bar, v in zip(b1, ece_vals):
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + 0.35, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold" if bar == b1[-1] else "normal", color="#0f766e" if bar == b1[-1] else "#334155")
    for bar, v in zip(b2, aurc_vals):
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + 0.35, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold" if bar == b2[-1] else "normal", color="#0284c7" if bar == b2[-1] else "#334155")

    ax.set_xticks(xb)
    ax.set_xticklabels(short_b, fontsize=7.7)
    ax.set_ylabel("Calibration Error / Selective Risk (x100)", fontweight="bold")
    ymax_b = max(max(ece_vals), max(aurc_vals)) * 1.32
    ax.set_ylim(0, ymax_b)
    ax.set_title("B. 3-Suite Calibration (ECE) & Risk (AURC)")
    ax.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel C: Conformal Legal-Review Auto-Clear Throughput & Safety (alpha=0.10)
    # ------------------------------------------------------------------
    ax = axes[2]
    yc = np.arange(len(suites))
    prism_rates, prism_notes = [], []
    lb_rates, lb_notes = [], []
    for s in suites:
        c_p = summary["suites"][s]["conformal_legal_review"]["alpha_0.10"]
        c_l = summary["suites"][s]["conformal_legal_review"]["legal_bert_ref_alpha_0.10"]
        if s == "unfair_tos":
            rp = c_p["auto_clear_rate"] * 100.0
            rl = c_l["auto_clear_rate"] * 100.0
            prism_rates.append(rp)
            lb_rates.append(rl)
            prism_notes.append(f"{rp:.1f}% clear ({c_p['auto_clear_safety_rate']*100:.1f}% safe, {c_p['unfair_clause_coverage']*100:.1f}% cov)")
            lb_notes.append(f"{rl:.1f}% clear ({c_l['auto_clear_safety_rate']*100:.1f}% safe)")
        else:
            rp = c_p["singleton_auto_clear_rate"] * 100.0
            rl = c_l["singleton_auto_clear_rate"] * 100.0
            prism_rates.append(rp)
            lb_rates.append(rl)
            prism_notes.append(f"{rp:.1f}% auto ({c_p['singleton_auto_clear_acc']*100:.1f}% acc, {c_p['empirical_coverage']*100:.1f}% cov)")
            lb_notes.append(f"{rl:.1f}% auto ({c_l['singleton_auto_clear_acc']*100:.1f}% acc)")

    bh = 0.34
    ax.barh(yc + bh / 2, prism_rates, height=bh, color="#0f766e", label="BW-LEXGLUE-PRISM Auto-Clear %", zorder=3)
    ax.barh(yc - bh / 2, lb_rates, height=bh, color="#f59e0b", label="Legal-BERT Auto-Clear %", zorder=3)
    for y_i, rp, note in zip(yc, prism_rates, prism_notes):
        ax.text(rp + 1.5, y_i + bh / 2, note, va="center", ha="left", fontsize=7.3, fontweight="bold", color="#0f766e")
    for y_i, rl, note in zip(yc, lb_rates, lb_notes):
        ax.text(rl + 1.5, y_i - bh / 2, note, va="center", ha="left", fontsize=7.1, color="#b45309")

    ax.set_yticks(yc)
    ax.set_yticklabels(["UNFAIR-ToS\n(EU ToS)", "SCOTUS\n(Appellate)", "LEDGAR\n(SEC 100-Cls)"], fontsize=8.5)
    ax.set_xlabel("Conformal Auto-Clear Rate (%) at 90% Target Coverage", fontweight="bold")
    ax.set_xlim(0, 174)
    ax.set_ylim(-0.55, 2.95)
    ax.set_title("C. Conformal Legal-Review Governance (90% Target)")
    ax.grid(axis="x", linestyle=":", alpha=0.5, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=7.3, frameon=True, facecolor="white", framealpha=0.95)

    fig.suptitle(
        "BW-LEXGLUE-PRISM: Commercial Contract, EU Consumer Unfair-Clause & Appellate Legal Intelligence (ACL 2022 LexGLUE)",
        fontsize=12.0,
        fontweight="bold",
        y=0.99,
        color="#0f172a",
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    plt.savefig(OUT_PNG, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[ok] Saved 300-DPI dashboard -> {OUT_PNG} ({OUT_PNG.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
