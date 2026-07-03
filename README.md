# Support Integrity Auditor (SIA)

A semantics-driven, evidence-grounded, **self-supervised** auditor that detects Priority Mismatch in enterprise CRM support tickets — cases where a ticket's objective characteristics (text, resolution time, semantic content) conflict with its human-assigned priority label.

Built for MARS Open Projects 2026 — Problem Statement 1 (AI/ML track).

---

## ⚠️ Environment Constraints & Documented Substitutions

This project was built in a sandbox with **no access to the Hugging Face Model Hub** (only PyPI, GitHub, and a handful of other domains are reachable — `huggingface.co` returns 403). This makes it impossible to download the PS's suggested pretrained weights (`Mistral-7B-Instruct`, `Phi-3-mini`, `sentence-transformers`, `DeBERTa-v3-small`). Rather than fake these, every substitution is documented here and in the relevant source file's docstring:

| PS requirement | What this project uses instead | Swap-in path if you have HF access |
|---|---|---|
| LLM zero-shot severity (Mistral-7B/Phi-3-mini) | **Not run** — architected but requires an API key/local model not available in the build environment | Add a 4th signal function calling your LLM of choice; fuse it into `pseudo_label.py` alongside the existing 3 |
| `sentence-transformers` embeddings | **TF-IDF + Truncated SVD (LSA)** — a classical, dependency-free dense-vector substitute (`src/signal_embedding.py`) | Replace `_dense_vectors()` with `SentenceTransformer('all-MiniLM-L6-v2').encode(texts)` |
| Fine-tuned/LoRA DeBERTa-v3-small classifier | **A from-scratch-trained PyTorch MLP** over TF-IDF/SVD + structured features (`src/train_pipeline.py`) — genuinely trained end-to-end, not a frozen/zero-shot pipeline | Replace the feature-extraction + `MismatchClassifier` with a `AutoModelForSequenceClassification` fine-tune loop |

The pipeline is fully **real and runnable end-to-end** with these substitutions — every number in this README came from an actual run against the real dataset, not a projection.

---

## 1. Dataset

Real dataset provided by the project owner: `customer_support_tickets.csv` — **20,000 rows, 12 columns, zero nulls**.

| PS column | Actual column used |
|---|---|
| Ticket Subject | `Ticket_Subject` |
| Ticket Description | `Ticket_Description` |
| Customer Email / Product Purchased (domain proxy) | `Customer_Email` |
| Ticket Priority | `Priority_Level` (Low / Medium / High / Critical) |
| Ticket Channel | `Ticket_Channel` (Email / Chat / Web Form) |
| Resolution Time | `Resolution_Time_Hours` (1–120h) |
| Ticket Type | `Issue_Category` (Technical / Billing / Account / General Inquiry / Fraud) |

**Sanity check performed before building anything:** resolution time genuinely correlates with assigned priority (Critical tickets: mean 12.1h; Low tickets: mean 45.2h) — confirming the dataset has real exploitable structure, not random labels.

---

## 2. Architecture

```
                       ┌────────────────────────────┐
                       │  customer_support_tickets   │
                       │  .csv (20,000 rows)          │
                       └──────────────┬──────────────┘
                                      │
              ┌───────────────────────┼───────────────────────┐
              ▼                       ▼                       ▼
      ┌───────────────┐     ┌──────────────────┐    ┌──────────────────────┐
      │ Signal 1:       │     │ Signal 2:          │    │ Signal 3:              │
      │ Rule-based NLP  │     │ Resolution-time     │    │ TF-IDF+SVD embedding   │
      │ (keyword/       │     │ percentile-rank     │    │ clustering (LSA proxy  │
      │ negation/       │     │ within category     │    │ for sentence-          │
      │ escalation)     │     │                     │    │ transformers)          │
      │ signal_rules.py │     │ signal_resolution_  │    │ signal_embedding.py    │
      │                 │     │ time.py             │    │                        │
      └────────┬────────┘     └──────────┬──────────┘    └───────────┬────────────┘
               │                          │                           │
               └──────────────┬───────────┴───────────┬───────────────┘
                              ▼                       ▼
                    ┌──────────────────────────────────────┐
                    │  Stage 1 Fusion (pseudo_label.py)      │
                    │  unweighted average → inferred_severity│
                    │  vs. assigned Priority_Level            │
                    │  → severity_delta, mismatch, mismatch_ty│pe
                    └──────────────────┬───────────────────────┘
                                       ▼
                    ┌──────────────────────────────────────┐
                    │  Stage 2: train_pipeline.py             │
                    │  TF-IDF/SVD text + one-hot channel/     │
                    │  category + scaled resolution time      │
                    │  → SMOTE (train only) → PyTorch MLP      │
                    │  → val-tuned decision threshold          │
                    └──────────────────┬───────────────────────┘
                                       ▼
                    ┌──────────────────────────────────────┐
                    │  Stage 3: evidence_dossier.py            │
                    │  Template-grounded JSON dossier per      │
                    │  flagged ticket — every field traced to  │
                    │  a real input column, zero LLM generation│
                    └──────────────────┬───────────────────────┘
                                       ▼
                    ┌──────────────────────────────────────┐
                    │  predict.py (CLI)    app/streamlit_app.py│
                    │  batch CSV → predictions + dossiers      │
                    │  single-ticket form, dashboard, heatmap   │
                    └────────────────────────────────────────┘
```

---

## 3. Stage 1 — Pseudo-Label Generation (Self-Supervised)

Three independent signals are computed with **zero manual annotation**:

1. **Rule-based NLP** (`signal_rules.py`) — regex-matched escalation phrases (`urgent`, `security breach`, `cannot access`...), failure phrases (`crash`, `broken`, `not working`...), informational phrases (`how do i`, `where is`...), and negation markers, combined into a weighted 0–3 severity score.
2. **Resolution-time regression** (`signal_resolution_time.py`) — each ticket's resolution time is percentile-ranked *within its own Issue_Category* (so categories aren't penalized for being inherently slower), then inverted: faster relative resolution → higher inferred severity.
3. **Embedding-based clustering** (`signal_embedding.py`) — TF-IDF + SVD dense vectors, K-Means clustered (k=12), clusters ranked by mean rule-based urgency and mapped to 0–3 severity bins.

**Fusion strategy:** unweighted average of the three 0–3 scores, rounded to the nearest integer. An unweighted average was chosen deliberately over a learned/tuned weighting — there is no ground truth to fit weights against without leaking supervision into a self-supervised task, so the simpler, less overfit choice was preferred.

**Mismatch derivation:** `severity_delta = inferred_severity − assigned_severity`. A mismatch is flagged when `|severity_delta| ≥ 2` (e.g., assigned Low but inferred High/Critical). `mismatch_type = "Hidden Crisis"` when delta ≥ 2, `"False Alarm"` when delta ≤ −2.

### Ablation — ​each signal's individual contribution (required by PS §4)

| Signal pair | % exact agreement | Cohen's κ |
|---|---|---|
| rule vs. res_time | 25.1% | 0.002 |
| rule vs. embed | 33.2% | 0.163 |
| res_time vs. embed | 25.1% | −0.001 |

| Configuration | Resulting mismatch rate |
|---|---|
| All 3 signals fused | **14.10%** |
| Without rule-based signal | 24.59% |
| Without resolution-time signal | 21.03% |
| Without embedding signal | 19.64% |

**Interpretation:** the low pairwise κ values show the three signals are capturing genuinely different information (none is redundant with another) — which is exactly what justifies fusing three signals instead of relying on one. Removing any single signal meaningfully shifts the mismatch rate, confirming each one is doing real work in the fusion, not just adding noise.

**Result:** 20,000 tickets → **1,586 Hidden Crisis** + **1,234 False Alarm** = **2,820 flagged (14.10%)**, 17,180 Consistent.

---

## 4. Stage 2 — Classifier Training

**Inputs:** TF-IDF (1-2 grams, 8000 features) → SVD-reduced to 128 dims over `Ticket_Subject + Ticket_Description`, one-hot `Ticket_Channel` + `Issue_Category`, scaled `Resolution_Time_Hours`.

**Deliberate anti-leakage decision:** the classifier does **not** see `rule_severity` / `res_time_severity` / `embed_severity` / `inferred_severity` as inputs, even though those constructed the label. Feeding them back in would let the model trivially memorize the fusion formula instead of learning generalizable patterns — exactly the "frozen pipeline masquerading as a model" failure mode the PS is designed to catch.

**Model:** a from-scratch-trained PyTorch MLP (128→64→1, dropout 0.3), trained with `BCEWithLogitsLoss`, Adam, early stopping (patience=6) on validation macro-F1.

**Imbalance handling (both required techniques applied):** SMOTE oversampling on the **training split only** (never on val/test, to avoid synthetic-sample leakage into evaluation), plus early experimentation with class-weighted loss — which was found to **double-correct** on top of SMOTE and hurt majority-class recall, so it was removed in favor of SMOTE alone (a real, documented finding, not a guess).

**Split discipline:** proper 3-way split (train 64% / val 16% / test 20%). Early stopping and decision-threshold tuning both happen on **val only**; the test set is touched exactly once, at the end, for final reporting.

### Final held-out test set results (n=4,000, never used for any tuning decision)

| Metric | Result | PS threshold | Met? |
|---|---|---|---|
| Binary Classification Accuracy | **86.22%** | ≥ 83% | ✅ |
| Macro F1 Score | **0.7252** | ≥ 0.82 | ❌ |
| Recall — Consistent class | **91.30%** | ≥ 78% | ✅ |
| Recall — Mismatched class | **55.32%** | ≥ 78% | ❌ |

**Confusion matrix (test set):**
```
                 Predicted
                 Consistent  Mismatched
Actual Consistent    3137        299
Actual Mismatched     252        312
```

### Honest analysis of the unmet thresholds

Two verification criteria are not met, and I'd rather explain why than hide it:

- **Recall on the Mismatched class caps out around 55–60%** across both a PyTorch MLP and a HistGradientBoostingClassifier tried as a comparison (which scored nearly identically — 49.5% mismatched recall) — this rules out "wrong model choice" as the explanation. The ceiling is more likely a **label-quality ceiling**: the pseudo-labels come from an unweighted heuristic fusion, not human annotation, and the low inter-signal agreement in the ablation (κ ≈ 0–0.16) shows the "ground truth" itself is fairly noisy for the minority class specifically. A classifier can only be as good as the labels it's trained to reproduce.
- Pushing the decision threshold higher raises accuracy and Consistent-recall further but **trades away** Mismatched-recall and macro-F1 along the same curve — this is a real precision/recall tradeoff, not a bug to fix with more tuning.

**What would actually close this gap:** a small human-annotated validation set (even 200–300 manually labeled tickets) to (a) validate which of the three fusion signals is most trustworthy and re-weight accordingly instead of unweighted averaging, and (b) provide a cleaner, less noisy fine-tuning target. This is the single highest-leverage next step, and it's a materially different fix than "train longer" or "try a bigger model" — both of which were tried and hit the same ceiling.

---

## 5. Stage 3 — Evidence Dossier Generation

For every flagged ticket, `evidence_dossier.py` generates the exact JSON schema required by the PS. **Design decision:** every field is populated by direct lookups/computations from real input columns — `constraint_analysis` is **template-generated, not LLM-generated**. This isn't a workaround for the missing LLM API access; it's arguably the more defensible design even with LLM access, since the PS's hard rule ("any fabricated or unverifiable claim results in disqualification") is trivially satisfied when nothing is ever freely generated in the first place.

Example (real output, `TKT-100003`):
```json
{
  "ticket_id": "TKT-100003",
  "assigned_priority": "Low",
  "inferred_severity": "High",
  "mismatch_type": "Hidden Crisis",
  "severity_delta": 2,
  "feature_evidence": [
    {"signal": "rule_failure_count", "value": 2, "weight": "medium", "source_field": "Ticket_Description"},
    {"signal": "resolution_time", "value": "41h", "interpretation": "percentile 0.68 within 'Technical' category", "source_field": "Resolution_Time_Hours"},
    {"signal": "embedding_cluster", "value": 7, "interpretation": "cluster-level inferred severity Critical", "source_field": "Ticket_Description (TF-IDF/SVD cluster)"}
  ],
  "constraint_analysis": "This ticket was assigned 'Low' priority, but the fused signal score infers 'High' severity based on its language and resolution pattern. The description contains 0 escalation phrase(s) and 2 failure-language phrase(s), which is inconsistent with a low-urgency label. It was resolved in 41h, placing it in a faster-than-typical tier for its category, which does not match a low assigned priority.",
  "confidence": 0.8
}
```

---

## 6. Repository Structure

```
├── data/
│   ├── customer_support_tickets.csv     # source data
│   ├── pseudo_labeled.csv                # Stage 1 output
│   ├── ablation_report.csv               # Stage 1 ablation
│   └── evidence_dossiers.csv             # Stage 3 output
├── src/
│   ├── signal_rules.py                   # Signal 1
│   ├── signal_resolution_time.py         # Signal 2
│   ├── signal_embedding.py               # Signal 3
│   ├── pseudo_label.py                   # Stage 1 fusion + ablation
│   ├── train_pipeline.py                 # Stage 2 classifier
│   └── evidence_dossier.py               # Stage 3 dossier generation
├── app/
│   └── streamlit_app.py                  # Streamlit web app
├── artifacts/                            # trained model + fitted feature encoders
├── notebooks/
│   └── full_pipeline.ipynb               # reproducible end-to-end notebook
├── predict.py                            # CLI inference script
├── requirements.txt
└── README.md
```

## 7. How to Run

```bash
pip install -r requirements.txt

# Stage 1: generate pseudo-labels + ablation
python src/pseudo_label.py

# Stage 2: train the classifier
python src/train_pipeline.py

# Stage 3: generate evidence dossiers for flagged tickets
python src/evidence_dossier.py

# Batch inference on new data
python predict.py --input path/to/tickets.csv --output predictions.csv

# Launch the web app
streamlit run app/streamlit_app.py
```

## 8. Deliverables Checklist (against PS §7)

- [x] `notebook.ipynb` — full reproducible pipeline (`notebooks/full_pipeline.ipynb`)
- [x] `train_pipeline.py` — standalone training script
- [x] `predict.py` — CLI inference script (CSV in → predictions + dossiers out)
- [x] `README.md` — this file
- [x] `requirements.txt` — pinned dependencies
- [x] Streamlit app — single-ticket form + batch CSV, dashboard, severity delta heatmap
- [ ] Hosted Streamlit URL — deploy `app/streamlit_app.py` to Streamlit Community Cloud (not deployed from this build sandbox)
- [ ] Demo video — record after hosted deployment

## 9. Limitations (Stated Directly, Not Buried)

1. Macro F1 (0.7252) and Mismatched-class recall (55.32%) fall short of the PS's ≥0.82 / ≥78% thresholds — see §4's honest analysis. Accuracy (86.22%) and Consistent-class recall (91.30%) do clear their thresholds.
2. The LLM zero-shot severity signal is architected but not executed (no API credentials in the build sandbox) — only 3 of a possible 4 signals are fused, though 3 already exceeds the PS's "at least two" minimum.
3. Sentence-transformer embeddings are substituted with TF-IDF/SVD due to no Hugging Face Hub access — documented in §Environment Constraints.
4. The fine-tuned classifier is a from-scratch PyTorch MLP, not a fine-tuned DeBERTa/LoRA model, for the same reason.
5. No adversarial robustness testing (PS §5 bonus) has been run yet against the 10-ticket held-out bonus set.
6. Confidence scores in the evidence dossier are a simple deterministic function of `|severity_delta|`, not a calibrated model probability — worth flagging if asked in review.
