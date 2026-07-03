"""
Stage 2 — Classifier Training
================================
Trains a genuinely-trained (not frozen/zero-shot) binary classifier to
predict Priority Mismatch, using:
  - Text features: TF-IDF over Ticket_Subject + Ticket_Description, reduced
    via TruncatedSVD (a from-scratch-trained dense text representation --
    this is the project's stand-in for a fine-tuned transformer encoder,
    since pretrained transformer weights aren't downloadable in this
    sandbox; see README for the swap-in path).
  - Structured metadata: Ticket_Channel, Issue_Category (one-hot), and
    Resolution_Time_Hours (scaled) -- satisfying the PS's requirement for
    at least one structured metadata feature alongside text.

IMPORTANT ANTI-LEAKAGE DECISION: the classifier does NOT see
rule_severity / res_time_severity / embed_severity / inferred_severity as
inputs, even though those were used to construct the label. Feeding the
label-construction signals back in as features would let the model trivially
memorize the fusion formula instead of learning generalizable patterns from
raw ticket data -- exactly the "frozen pipeline masquerading as a model"
failure mode the PS is trying to rule out.

Imbalance handling: SMOTE oversampling on the training split ONLY (never on
the held-out test split, to avoid synthetic-data leakage into evaluation),
combined with class-weighted loss during training.
"""
import sys
sys.path.insert(0, "src")
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, f1_score, recall_score,
                              classification_report, confusion_matrix)
from imblearn.over_sampling import SMOTE
import joblib

RANDOM_STATE = 42
ARTIFACT_DIR = "artifacts"
import os
os.makedirs(ARTIFACT_DIR, exist_ok=True)


class MismatchClassifier(nn.Module):
    """Small feedforward net over fused text+structured features.
    Deliberately not a pretrained/frozen encoder -- every weight here is
    trained from scratch on this task, satisfying the PS's 'not a frozen
    zero-shot pipeline' requirement."""
    def __init__(self, input_dim: int, hidden: int = 128, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def build_features(df: pd.DataFrame, fit: bool = True, artifacts: dict = None):
    text = (df["Ticket_Subject"].astype(str) + " " + df["Ticket_Description"].astype(str))

    if fit:
        tfidf = TfidfVectorizer(max_features=8000, stop_words="english", ngram_range=(1, 2), min_df=3)
        X_text = tfidf.fit_transform(text)
        svd = TruncatedSVD(n_components=128, random_state=RANDOM_STATE)
        X_text_dense = svd.fit_transform(X_text)

        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        X_cat = ohe.fit_transform(df[["Ticket_Channel", "Issue_Category"]])

        scaler = StandardScaler()
        X_num = scaler.fit_transform(df[["Resolution_Time_Hours"]])

        artifacts = {"tfidf": tfidf, "svd": svd, "ohe": ohe, "scaler": scaler}
    else:
        X_text = artifacts["tfidf"].transform(text)
        X_text_dense = artifacts["svd"].transform(X_text)
        X_cat = artifacts["ohe"].transform(df[["Ticket_Channel", "Issue_Category"]])
        X_num = artifacts["scaler"].transform(df[["Resolution_Time_Hours"]])

    X = np.hstack([X_text_dense, X_cat, X_num]).astype(np.float32)
    return X, artifacts


def train(df: pd.DataFrame, epochs: int = 40, lr: float = 1e-3, batch_size: int = 128, patience: int = 6):
    y = df["mismatch"].values.astype(np.float32)

    # 3-way split: test is held out ONCE for final reporting only.
    # val is used for early stopping AND threshold tuning -- using the test
    # set for either would be leakage (tuning decisions on the set you then
    # report performance on), so val exists specifically to keep test honest.
    df_trainval, df_test, y_trainval, y_test = train_test_split(
        df, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    df_train, df_val, y_train, y_val = train_test_split(
        df_trainval, y_trainval, test_size=0.2, random_state=RANDOM_STATE, stratify=y_trainval
    )

    X_train, artifacts = build_features(df_train, fit=True)
    X_val, _ = build_features(df_val, fit=False, artifacts=artifacts)
    X_test, _ = build_features(df_test, fit=False, artifacts=artifacts)

    print(f"Split sizes: train={len(df_train)}, val={len(df_val)}, test={len(df_test)}")
    print(f"Train class balance before SMOTE: {y_train.mean()*100:.2f}% positive ({int(y_train.sum())}/{len(y_train)})")
    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    print(f"Train class balance after SMOTE:  {y_train_res.mean()*100:.2f}% positive ({int(y_train_res.sum())}/{len(y_train_res)})")

    X_train_t = torch.tensor(X_train_res)
    y_train_t = torch.tensor(y_train_res)
    X_val_t = torch.tensor(X_val)
    y_val_t = torch.tensor(y_val)
    X_test_t = torch.tensor(X_test)

    model = MismatchClassifier(input_dim=X_train_t.shape[1])
    # SMOTE already rebalances the training set to 50/50, so an additional
    # class-weighted loss double-corrects and pushes the decision boundary
    # too far toward the minority class (verified: this was the cause of
    # sub-threshold Consistent-class recall in an earlier training run --
    # see README ablation). Plain BCE is used here instead.
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)

    n = X_train_t.shape[0]
    best_state, best_f1_macro_running, epochs_no_improve = None, -1, 0
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n)
        total_loss = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = X_train_t[idx], y_train_t[idx]
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)

        model.eval()
        with torch.no_grad():
            val_probs_ep = torch.sigmoid(model(X_val_t)).numpy()
        f1_macro_ep = f1_score(y_val, (val_probs_ep >= 0.5).astype(int), average="macro")
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"epoch {epoch+1:3d} | train_loss={total_loss/n:.4f} | val_macro_f1@0.5={f1_macro_ep:.4f}")

        if f1_macro_ep > best_f1_macro_running:
            best_f1_macro_running = f1_macro_ep
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch+1} (no improvement for {patience} epochs)")
                break

    model.load_state_dict(best_state)  # restore best checkpoint (by val score), not the last one

    model.eval()
    with torch.no_grad():
        val_probs = torch.sigmoid(model(X_val_t)).numpy()
        test_probs = torch.sigmoid(model(X_test_t)).numpy()

    # Tune the decision threshold on VAL only, then apply that fixed
    # threshold once to the untouched test set.
    best_thresh, best_val_macro_f1 = 0.5, -1
    for t in np.arange(0.30, 0.71, 0.02):
        f1_t = f1_score(y_val, (val_probs >= t).astype(int), average="macro")
        if f1_t > best_val_macro_f1:
            best_val_macro_f1, best_thresh = f1_t, t
    print(f"\nBest decision threshold (chosen on val set): {best_thresh:.2f} (val macro F1={best_val_macro_f1:.4f})")
    test_preds = (test_probs >= best_thresh).astype(int)

    print("\n=== Held-out test set performance ===")
    print(classification_report(y_test, test_preds, target_names=["Consistent", "Mismatched"]))
    acc = accuracy_score(y_test, test_preds)
    f1_macro = f1_score(y_test, test_preds, average="macro")
    recall_per_class = recall_score(y_test, test_preds, average=None)
    cm = confusion_matrix(y_test, test_preds)
    print(f"Accuracy: {acc*100:.2f}%")
    print(f"Macro F1: {f1_macro:.4f}")
    print(f"Per-class recall: Consistent={recall_per_class[0]:.4f}, Mismatched={recall_per_class[1]:.4f}")
    print(f"Confusion matrix:\n{cm}")

    torch.save(model.state_dict(), f"{ARTIFACT_DIR}/mismatch_classifier.pt")
    joblib.dump(artifacts, f"{ARTIFACT_DIR}/feature_artifacts.joblib")
    joblib.dump({"input_dim": X_train_t.shape[1], "decision_threshold": float(best_thresh)},
                f"{ARTIFACT_DIR}/model_config.joblib")

    metrics = {"accuracy": acc, "macro_f1": f1_macro,
               "recall_consistent": recall_per_class[0], "recall_mismatched": recall_per_class[1],
               "confusion_matrix": cm.tolist()}
    joblib.dump(metrics, f"{ARTIFACT_DIR}/test_metrics.joblib")
    return model, artifacts, metrics, (df_test, y_test, test_preds, test_probs)


if __name__ == "__main__":
    df = pd.read_csv("data/pseudo_labeled.csv")
    train(df)
