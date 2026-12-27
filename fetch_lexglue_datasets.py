"""
Fetch and SHA-256 pin all 3 official ACL 2022 LexGLUE commercial, consumer-contract,
and appellate legal benchmarks (`coastalcph/lex_glue`):
  1. unfair_tos : EU Consumer Unfair Terms of Service (8 multi-label unfair clause types)
  2. ledgar     : SEC Material Contract Provisions (100-class multi-class)
  3. scotus     : US Supreme Court Appellate Legal Issues (14-class long-document multi-class)

Zero-Leakage Protocol:
- Official validation and locked test splits are preserved 100% verbatim (exact row counts:
  unfair_tos 2,275 / 1,607; ledgar 10,000 / 10,000; scotus 1,400 / 1,400) for exact
  apples-to-apples comparability with Chalkidis et al. (ACL 2022) Table 2.
- Any normalized-text overlap between train and validation/test is audited and removed
  strictly from the training split only (never touching validation or test), guaranteeing
  zero train-test and zero train-val text overlap.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from datasets import load_dataset

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR / "official_data"
OUT_DIR.mkdir(parents=True, exist_ok=True)


SUITES = [
    {
        "slug": "unfair_tos",
        "title": "LexGLUE UNFAIR-ToS (Lippi et al. 2019 / Chalkidis et al. ACL 2022)",
        "task_type": "multilabel",
        "num_classes": 8,
    },
    {
        "slug": "ledgar",
        "title": "LexGLUE LEDGAR SEC Contract Provisions (Tuggener et al. 2020 / Chalkidis et al. ACL 2022)",
        "task_type": "multiclass",
        "num_classes": 100,
    },
    {
        "slug": "scotus",
        "title": "LexGLUE SCOTUS Appellate Legal Issues (Spaeth et al. / Chalkidis et al. ACL 2022)",
        "task_type": "multiclass",
        "num_classes": 13,
    },
]


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip()).lower()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_label_names(ds, task_type: str, num_classes: int) -> list[str]:
    feats = ds["train"].features
    if task_type == "multilabel":
        feat = feats.get("labels")
        if hasattr(feat, "feature") and hasattr(feat.feature, "names"):
            return list(feat.feature.names)
    else:
        feat = feats.get("label")
        if hasattr(feat, "names"):
            return list(feat.names)
    return [f"class_{i}" for i in range(num_classes)]


def process_suite(cfg: dict[str, Any]) -> dict[str, Any]:
    slug = cfg["slug"]
    task_type = cfg["task_type"]
    num_classes = cfg["num_classes"]
    print(f"[fetch] Loading coastalcph/lex_glue::{slug} ...")
    ds = load_dataset("coastalcph/lex_glue", slug)
    label_names = extract_label_names(ds, task_type, num_classes)
    assert len(label_names) == num_classes, f"{slug}: expected {num_classes} classes, got {len(label_names)}"

    # Keep validation and test 100% verbatim
    val_rows = []
    val_norms = set()
    for i, row in enumerate(ds["validation"]):
        txt = row["text"]
        lbl = list(row["labels"]) if task_type == "multilabel" else int(row["label"])
        val_norms.add(norm_text(txt))
        val_rows.append({"id": f"{slug}_val_{i}", "split": "validation", "text": txt, "label": lbl})

    test_rows = []
    test_norms = set()
    for i, row in enumerate(ds["test"]):
        txt = row["text"]
        lbl = list(row["labels"]) if task_type == "multilabel" else int(row["label"])
        test_norms.add(norm_text(txt))
        test_rows.append({"id": f"{slug}_test_{i}", "split": "test", "text": txt, "label": lbl})

    raw_val_test_overlap = len(val_norms & test_norms)

    # Filter ONLY train rows that exactly match val or test normalized text
    train_rows = []
    dropped_train_overlap = 0
    for i, row in enumerate(ds["train"]):
        txt = row["text"]
        nt = norm_text(txt)
        if nt in test_norms or nt in val_norms:
            dropped_train_overlap += 1
            continue
        lbl = list(row["labels"]) if task_type == "multilabel" else int(row["label"])
        train_rows.append({"id": f"{slug}_train_{i}", "split": "train", "text": txt, "label": lbl})

    # Verify zero train-test and zero train-val normalized overlap
    train_norms = {norm_text(r["text"]) for r in train_rows}
    assert len(train_norms & test_norms) == 0, f"{slug}: train-test text overlap!"
    assert len(train_norms & val_norms) == 0, f"{slug}: train-val text overlap!"

    all_rows = train_rows + val_rows + test_rows
    out_path = OUT_DIR / f"{slug}.jsonl"
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    size_bytes = out_path.stat().st_size
    digest = sha256_file(out_path)

    # Word length summary on test split
    test_word_lens = [len((r["text"] or "").split()) for r in test_rows]
    test_word_lens_sorted = sorted(test_word_lens)
    med_words = test_word_lens_sorted[len(test_word_lens_sorted) // 2]
    mean_words = round(sum(test_word_lens) / max(1, len(test_word_lens)), 1)
    max_words = max(test_word_lens) if test_word_lens else 0

    entry = {
        "slug": slug,
        "title": cfg["title"],
        "source": f"coastalcph/lex_glue ({slug}, official train/validation/test splits)",
        "task_type": task_type,
        "num_classes": num_classes,
        "label_names": label_names,
        "file": out_path.name,
        "bytes": size_bytes,
        "sha256": digest,
        "n_train_raw": len(ds["train"]),
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "n_test": len(test_rows),
        "n_total": len(all_rows),
        "dropped_train_overlap_with_val_or_test": dropped_train_overlap,
        "raw_official_val_test_exact_overlap": raw_val_test_overlap,
        "verified_train_test_overlap": 0,
        "verified_train_val_overlap": 0,
        "test_words_mean": mean_words,
        "test_words_median": med_words,
        "test_words_max": max_words,
    }
    print(
        f"  -> {slug}: train={len(train_rows)} (dropped {dropped_train_overlap} overlap), "
        f"val={len(val_rows)}, test={len(test_rows)}, raw_val_test_overlap={raw_val_test_overlap}, "
        f"mean_words={mean_words}, sha256={digest[:12]}..."
    )
    return entry


def main() -> None:
    manifest = {"benchmark_suite": "ACL 2022 LexGLUE (coastalcph/lex_glue)", "benchmarks": []}
    for cfg in SUITES:
        manifest["benchmarks"].append(process_suite(cfg))
    manifest_path = OUT_DIR / "manifest_lexglue_sha256.json"
    with open(manifest_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2)
    print(f"[done] Wrote {manifest_path} ({manifest_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
