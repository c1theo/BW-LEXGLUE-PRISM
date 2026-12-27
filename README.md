# BW-LEXGLUE-PRISM

**Multi-Backbone Commercial Contract, EU Consumer Unfair-Clause, and Appellate Legal Intelligence with Finite-Sample Conformal Legal-Review Governance (Official ACL 2022 `LexGLUE`, `13,007` Locked Official Test Docs)**

- **Authors:** Deen Aslam, Theo Coleman ([BespokeWorks AI Ltd](https://bespokeworks.ai))
- **Preprint:** Included as [`PREPRINT.pdf`](PREPRINT.pdf) (CC-BY-4.0)
- **Automated Verification:** `pytest -v test_lexglue_op16.py` (`7/7` PASS, exact offline `.npz` replay across all `13,007` locked test documents)

![BW-LEXGLUE-PRISM Dashboard](results/lexglue_prism_dashboard.png)

## Three-Suite Macro Leaderboard (`13,007` Locked Official ACL 2022 Test Docs)

| System | Mean Micro-F1 | Mean Macro-F1 | Mean ECE | Mean Brier | Mean Acc@80% | Mean AURC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BW-LEXGLUE-PRISM (Ours)** | **0.8721** | **0.7767** | **0.01626** | **0.17368** | **0.9293** | **0.04220** |
| `Ablation-RawProbAvg (3 Neural Avg)` | 0.8636 | 0.7635 | 0.02550 | 0.18708 | 0.9204 | 0.04654 |
| `Legal-BERT (110M, Controlled)` | 0.8637 | 0.7629 | 0.04590 | 0.19432 | 0.9233 | 0.04979 |
| `RoBERTa-base (125M, Controlled)` | 0.8464 | 0.7396 | 0.04828 | 0.21460 | 0.9080 | 0.05886 |
| `BGE-base (109M, Controlled)` | 0.8420 | 0.7246 | 0.04094 | 0.21870 | 0.8990 | 0.06153 |
| `TFIDF-Linear (+ 28-feat Lexicon)` | 0.8398 | 0.6929 | 0.01836 | 0.20465 | 0.9069 | 0.05763 |
| *Published ACL 2022 `Legal-BERT` (Ref)* | *0.8687* | *0.7750* | *N/A* | *N/A* | *N/A* | *N/A* |
| *Published ACL 2022 `CaseLaw-BERT` (Ref)* | *0.8697* | *0.7707* | *N/A* | *N/A* | *N/A* | *N/A* |
| *Published ACL 2022 `Longformer` (Ref)* | *0.8553* | *0.7597* | *N/A* | *N/A* | *N/A* | *N/A* |

## Quick Verification & Reproduction

```bash
pip install -r requirements.txt
python fetch_lexglue_datasets.py
pytest -v test_lexglue_op16.py
```

## License

- Source code: MIT (`LICENSE`)
- Preprint (`PREPRINT.pdf`, `LEXGLUE_PRISM_REPORT.md`): CC-BY-4.0
