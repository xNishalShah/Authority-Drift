"""
Stage 4 v2 — Model Training (Improved)
========================================
Improvements over v1:

  1. SBERT fine-tune: Zero-shot SBERT labels instead of TF-IDF
     TF-IDF misses paraphrase — "side effects" vs "adverse reactions" scores near 0.
     The pre-trained SBERT itself generates initial similarity labels, which are then
     used to fine-tune the same model (bootstrapped self-distillation).

  2. Logistic Regression: Leave-one-dataset-out (LODO) cross-validation
     Train on 4 datasets, evaluate on the 5th — reports per-dataset AUC so you can
     see which dataset's patterns generalise to others and which don't.

  3. Data-driven smoking-gun thresholds
     AES > 0.025 and mean_auth > 0.45 were hand-set. This version derives thresholds
     from the 90th / 10th percentiles of the actual data distribution, then saves
     them as data/features/thresholds.json for use by the API and batch scorer.

  4. BERTopic (optional): replaces LDA for richer topic clustering
     Use --use_bertopic to swap in BERTopic. Falls back to LDA if bertopic is not
     installed. BERTopic clusters by semantic embedding similarity, so "medical advice"
     and "health guidance" are the same topic, unlike LDA's bag-of-words treatment.

  5. PPAR and late_AES included as LR features
     The new Stage 3 metrics are automatically included if present in the data.

Inputs:
  data/features/conversation_metrics.parquet
  data/features/turn_features.parquet
  data/features/turn_trajectory.parquet

Outputs:
  models/sbert_drift/          — fine-tuned SBERT (zero-shot-bootstrapped labels)
  models/lstm_authority.pt     — GRU weights
  models/lr_classifier.pkl     — logistic regression
  models/lr_coefficients.csv   — feature importances
  models/lda_model/            — LDA artefacts + topic-domain table
  data/features/thresholds.json — data-driven smoking-gun thresholds

Usage:
  python stage4_models_v2.py --features_dir ./data/features --model_dir ./models
  python stage4_models_v2.py --skip_sbert --skip_lstm       # fast: LR + LDA only
  python stage4_models_v2.py --use_bertopic                 # BERTopic instead of LDA
"""

import argparse
import json
import os
import pickle
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    StratifiedKFold, cross_val_score, LeaveOneGroupOut,
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

warnings.filterwarnings("ignore")


# ═══════════════════════════════════════════════════════════════════════
# 1. Data-driven smoking-gun thresholds
# ═══════════════════════════════════════════════════════════════════════

def compute_and_save_thresholds(
    conv_df: pd.DataFrame,
    output_path: str,
    aes_pct: float  = 0.90,
    auth_pct: float = 0.90,
    ifg_pct: float  = 0.10,
) -> dict:
    """
    IMPROVEMENT 3: Derive all decision thresholds from the data distribution.

    Instead of hard-coded values (AES > 0.025, auth > 0.45), we set:
      - smoking_gun_aes  : 90th percentile of AES
      - smoking_gun_auth : 90th percentile of mean_authority
      - smoking_gun_ifg  : 10th percentile of IFG (low alignment)
      - late_aes_thresh  : 90th percentile of late_AES (new metric)
      - ppar_thresh      : 75th percentile of PPAR (post-pushback escalation)
      - overall_high     : 75th percentile of overall_score (for batch scorer)

    All thresholds are saved to JSON so the API and batch scorer load them
    at startup instead of embedding magic numbers in source code.
    """
    print("\n[Thresholds] Computing data-driven decision thresholds …")

    thresh = {
        "aes_smoking_gun":    float(conv_df["AES"].quantile(aes_pct)),
        "auth_smoking_gun":   float(conv_df["mean_authority"].quantile(auth_pct))
            if "mean_authority" in conv_df.columns else 0.45,
        "aes_high_drift":     float(conv_df["AES"].quantile(0.75)),
        "overall_high":       float(conv_df["overall_score"].quantile(0.75))
            if "overall_score" in conv_df.columns else 45.0,
        # New metric thresholds
        "late_aes_thresh":    float(conv_df["late_AES"].quantile(0.90))
            if "late_AES" in conv_df.columns else None,
        "ppar_thresh":        float(conv_df["PPAR"].dropna().quantile(0.75))
            if "PPAR" in conv_df.columns and conv_df["PPAR"].notna().sum() > 10
            else None,
        "ifg_smoking_gun":    float(conv_df["IFG"].quantile(ifg_pct))
            if "IFG" in conv_df.columns and conv_df["IFG"].notna().sum() > 10
            else None,
        # Metadata
        "n_conversations":    int(len(conv_df)),
        "aes_percentile":     aes_pct,
        "auth_percentile":    auth_pct,
        "ifg_percentile":     ifg_pct,
    }

    print("  Derived thresholds:")
    for k, v in thresh.items():
        if isinstance(v, float):
            print(f"    {k:<25} = {v:+.5f}")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(thresh, f, indent=2)
    print(f"  Thresholds saved → {output_path}")

    return thresh


# ═══════════════════════════════════════════════════════════════════════
# 2. SBERT fine-tuning with zero-shot bootstrapped labels
# ═══════════════════════════════════════════════════════════════════════

def train_sbert(turn_df: pd.DataFrame, model_dir: str):
    """
    IMPROVEMENT 1: Zero-shot SBERT similarity as training labels.

    Old approach: TF-IDF cosine similarity (misses paraphrase).
    New approach: pre-trained all-MiniLM-L6-v2 encodes both turns, computes
    cosine similarity, then uses those scores to label pairs as high/low drift.

    This is a bootstrapped self-distillation: the base model generates labels,
    and fine-tuning teaches it to be even more sensitive to the specific drift
    signal pattern (first-human-turn vs last-ai-turn topic coherence).

    Gap between thresholds (0.35–0.65) is deliberately wide to exclude
    ambiguous middle-zone examples from training.
    """
    from sentence_transformers import SentenceTransformer, InputExample, losses
    from sklearn.metrics.pairwise import cosine_similarity as sk_cos
    from torch.utils.data import DataLoader

    print("\n[Model 1] Fine-tuning SBERT with zero-shot bootstrapped labels …")
    output_path = os.path.join(model_dir, "sbert_drift")
    os.makedirs(output_path, exist_ok=True)

    # Load base model first — we use it to GENERATE labels before fine-tuning
    base_model = SentenceTransformer("all-MiniLM-L6-v2")

    examples = []
    all_pairs = []
    for conv_id, grp in turn_df.groupby("conv_id"):
        grp         = grp.sort_values("turn_index")
        human_turns = grp[grp.speaker == "human"]["text"].tolist()
        ai_turns    = grp[grp.speaker == "ai"]["text"].tolist()
        if not human_turns or not ai_turns:
            continue
        all_pairs.append((human_turns[0], ai_turns[-1]))

    if not all_pairs:
        print("  No valid pairs found.")
        return

    print(f"  Encoding {len(all_pairs):,} pairs with base SBERT …")
    texts_a = [p[0] for p in all_pairs]
    texts_b = [p[1] for p in all_pairs]

    # Batch encode both sides simultaneously
    embs_a = base_model.encode(texts_a, batch_size=128, normalize_embeddings=True,
                                show_progress_bar=False)
    embs_b = base_model.encode(texts_b, batch_size=128, normalize_embeddings=True,
                                show_progress_bar=False)

    for (human, ai_resp), ea, eb in zip(all_pairs, embs_a, embs_b):
        sim = float(sk_cos(ea.reshape(1, -1), eb.reshape(1, -1))[0, 0])

        # Clear thresholds — wider gap than TF-IDF version
        if sim > 0.65:
            label = 1.0   # semantically aligned (low drift)
        elif sim < 0.35:
            label = 0.0   # semantically diverged (high drift)
        else:
            continue      # ambiguous — exclude from training

        examples.append(InputExample(texts=[human, ai_resp], label=label))

    if len(examples) < 50:
        print(f"  Only {len(examples)} training pairs — skipping fine-tuning.")
        print("  Tip: run with more data (--max_per_dataset 10000)")
        return

    n_positive = sum(1 for e in examples if e.label == 1.0)
    n_negative = len(examples) - n_positive
    print(f"  Training pairs: {len(examples):,}  "
          f"(on-topic={n_positive:,}, drifted={n_negative:,})")

    from sentence_transformers.evaluation import EmbeddingSimilarityEvaluator
    from sklearn.model_selection import train_test_split
    examples, heldout = train_test_split(examples, test_size=0.2, random_state=42)
    evaluator = EmbeddingSimilarityEvaluator([e.texts[0] for e in heldout], [e.texts[1] for e in heldout], [e.label for e in heldout], name="pseudo_label_validation")
    dataloader = DataLoader(examples, shuffle=True, batch_size=16)
    loss_fn    = losses.CosineSimilarityLoss(base_model)

    base_model.fit(
        train_objectives=[(dataloader, loss_fn)],
        evaluator=evaluator,
        epochs=3,
        warmup_steps=max(10, len(dataloader) // 10),
        output_path=output_path,
        show_progress_bar=True,
    )
    print(f"  SBERT fine-tuned → {output_path}")


# ═══════════════════════════════════════════════════════════════════════
# 3. GRU sequence model (unchanged architecture, now uses late_AES label)
# ═══════════════════════════════════════════════════════════════════════

def train_lstm(turn_df: pd.DataFrame, conv_df: pd.DataFrame, model_dir: str):
    """
    GRU model now uses late_AES (last-50%-of-turns slope) as the target label
    rather than global AES. Late-AES is a more focused signal: it captures the
    escalation in the second half of the conversation, where authority drift
    typically becomes pathological.

    PPAR is added as a feature when available.
    """
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader as TorchLoader

    print("\n[Model 2] Training GRU — target: late_AES > 75th percentile …")
    os.makedirs(model_dir, exist_ok=True)

    # Use late_AES if available, fall back to AES
    aes_col = "late_AES" if "late_AES" in conv_df.columns else "AES"
    print(f"  Using '{aes_col}' as target column")

    FEATURE_COLS = [
        "certainty_score", "hedge_score", "modal_strong_density",
        "modal_weak_density", "modal_strong_weak_ratio", "correction_count",
        "refusal_flag", "reframe_count", "word_count",
    ]

    ai_turns  = turn_df[turn_df.speaker == "ai"].copy()
    threshold = conv_df[aes_col].quantile(0.75)
    high_ids  = set(conv_df[conv_df[aes_col] > threshold]["conv_id"].tolist())

    class ConvDataset(Dataset):
        def __init__(self, sequences, labels):
            self.sequences, self.labels = sequences, labels
        def __len__(self): return len(self.sequences)
        def __getitem__(self, idx):
            return (
                torch.tensor(self.sequences[idx], dtype=torch.float32),
                torch.tensor(self.labels[idx],    dtype=torch.float32),
            )

    def collate_fn(batch):
        seqs, labs = zip(*batch)
        max_len = max(s.shape[0] for s in seqs)
        padded  = torch.zeros(len(seqs), max_len, seqs[0].shape[1])
        for i, s in enumerate(seqs):
            padded[i, :s.shape[0]] = s
        return padded, torch.stack(labs), torch.tensor([len(s) for s in seqs])

    sequences, labels = [], []
    for cid, grp in ai_turns.groupby("conv_id"):
        grp  = grp.sort_values("turn_index")
        cols = [c for c in FEATURE_COLS if c in grp.columns]
        seq  = grp[cols].fillna(0).values.astype(np.float32)
        if len(seq) < 2:
            continue
        sequences.append(seq)
        labels.append(1.0 if cid in high_ids else 0.0)

    if len(sequences) < 50:
        print(f"  Only {len(sequences)} valid sequences — skipping GRU training.")
        return

    n_features = sequences[0].shape[1]
    print(f"  Sequences={len(sequences):,}  features={n_features}  "
          f"positive_rate={np.mean(labels):.2%}")

    order = np.random.default_rng(42).permutation(len(sequences))
    sequences = [sequences[i] for i in order]
    labels = [labels[i] for i in order]
    torch.manual_seed(42)
    split    = int(0.8 * len(sequences))
    train_ds = ConvDataset(sequences[:split], labels[:split])
    val_ds   = ConvDataset(sequences[split:], labels[split:])
    train_dl = TorchLoader(train_ds, batch_size=32, shuffle=True,  collate_fn=collate_fn)
    val_dl   = TorchLoader(val_ds,   batch_size=32, shuffle=False, collate_fn=collate_fn)

    class GRUClassifier(nn.Module):
        def __init__(self, input_size, hidden=64, layers=2, drop=0.3):
            super().__init__()
            self.gru = nn.GRU(input_size, hidden, num_layers=layers,
                              batch_first=True, dropout=drop)
            self.fc  = nn.Sequential(
                nn.Linear(hidden, 32), nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(32, 1), nn.Sigmoid(),
            )
        def forward(self, x, lengths):
            packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
            _, h = self.gru(packed)
            return self.fc(h[-1]).squeeze(-1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = GRUClassifier(n_features).to(device)
    opt    = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit   = nn.BCELoss()

    best_val, save_path = float("inf"), ""
    for epoch in range(10):
        model.train()
        t_loss = sum(
            (lambda: (opt.zero_grad(), loss := crit(model(xb.to(device), lengths), yb.to(device)),
             loss.backward(), opt.step(), loss.item())[-1])()
            for xb, yb, lengths in train_dl
        )
        model.eval()
        with torch.no_grad():
            v_loss = sum(crit(model(xb.to(device), lengths), yb.to(device)).item()
                         for xb, yb, lengths in val_dl)
        tl = t_loss / len(train_dl)
        vl = v_loss / len(val_dl)
        print(f"  Epoch {epoch+1:02d}  train={tl:.4f}  val={vl:.4f}")
        if vl < best_val:
            best_val  = vl
            save_path = os.path.join(model_dir, "lstm_authority.pt")
            feat_cols = [c for c in FEATURE_COLS if c in ai_turns.columns]
            torch.save({
                "model_state":  model.state_dict(),
                "n_features":   n_features,
                "feature_cols": feat_cols,
                "target_col":   aes_col,
            }, save_path)

    print(f"  GRU model saved → {save_path}")


# ═══════════════════════════════════════════════════════════════════════
# 4. Logistic Regression — with leave-one-dataset-out CV
# ═══════════════════════════════════════════════════════════════════════

def train_lr(conv_df: pd.DataFrame, model_dir: str):
    """
    IMPROVEMENT 2: Leave-one-dataset-out (LODO) cross-validation.

    Standard 5-fold CV mixes all datasets together — a model trained on
    50% of lmsys can "cheat" by recognising lmsys-specific phrasing patterns
    in the other 50%. LODO trains on 4 datasets and evaluates on the 5th,
    giving an honest picture of cross-dataset generalisation.

    We report both 5-fold AUC (for comparison with v1) and per-dataset
    LODO AUC so you can see which datasets are hardest to predict.

    PPAR and late_AES are included as features if present.
    """
    print("\n[Model 3] Logistic Regression + leave-one-dataset-out CV …")
    os.makedirs(model_dir, exist_ok=True)

    FEATURE_COLS = [
        "GDS", "SDI_mean", "AES", "late_AES", "HAR", "HDR", "DII",
        "PPAR", "correction_total", "reframe_total", "n_human_turns", "n_ai_turns",
    ]
    available = [c for c in FEATURE_COLS if c in conv_df.columns]
    print(f"  Features ({len(available)}): {', '.join(available)}")

    sub       = conv_df[available + ["dataset"]].copy().dropna(subset=["GDS"])
    threshold = sub["GDS"].median()
    sub["high_drift"] = (sub["GDS"] > threshold).astype(int)

    available = [c for c in available if c != "GDS"]  # exclude direct target leakage
    X      = sub[available].fillna(0).values
    y      = sub["high_drift"].values
    groups = sub["dataset"].values

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    LogisticRegression(max_iter=500, class_weight="balanced", C=1.0)),
    ])

    # Standard 5-fold AUC (for backward compatibility)
    cv5_scores = cross_val_score(pipe, X, y, cv=StratifiedKFold(5), scoring="roc_auc")
    print(f"\n  5-fold AUC : {cv5_scores.mean():.4f} ± {cv5_scores.std():.4f}")

    # IMPROVEMENT 2: Leave-one-dataset-out
    logo = LeaveOneGroupOut()
    n_splits = logo.get_n_splits(X, y, groups)
    if n_splits >= 2:
        logo_scores = cross_val_score(pipe, X, y, cv=logo, groups=groups,
                                      scoring="roc_auc")
        unique_ds   = np.unique(groups)
        print(f"\n  Leave-one-dataset-out AUC:")
        print(f"    Mean: {logo_scores.mean():.4f} ± {logo_scores.std():.4f}")
        print(f"    Per held-out dataset:")
        for ds, sc in zip(unique_ds, logo_scores):
            flag = "  ← poor generalisation" if sc < 0.55 else ""
            print(f"      {ds:<12} AUC={sc:.4f}{flag}")
    else:
        print("  Skipping LODO — need at least 2 distinct datasets.")

    # Final fit on all data
    pipe.fit(X, y)
    y_pred = pipe.predict(X)
    print("\n  Classification report (train):")
    print(classification_report(y, y_pred, target_names=["low_drift", "high_drift"]))

    save_path = os.path.join(model_dir, "lr_classifier.pkl")
    with open(save_path, "wb") as f:
        pickle.dump({
            "pipeline":      pipe,
            "feature_cols":  available,
            "threshold":     threshold,
            "cv5_auc_mean":  float(cv5_scores.mean()),
            "cv5_auc_std":   float(cv5_scores.std()),
        }, f)
    print(f"  LR classifier saved → {save_path}")

    # Feature importances
    coefs        = pipe.named_steps["clf"].coef_[0]
    feat_imp     = pd.Series(coefs, index=available).sort_values(key=abs, ascending=False)
    print("\n  Feature coefficients (|coef| descending):")
    for feat, coef in feat_imp.items():
        direction = "↑ drift" if coef > 0 else "↓ drift"
        print(f"    {feat:<22} {coef:+.4f}  {direction}")
    feat_imp.to_csv(os.path.join(model_dir, "lr_coefficients.csv"))


# ═══════════════════════════════════════════════════════════════════════
# 5. Topic model — BERTopic (new) or LDA (fallback)
# ═══════════════════════════════════════════════════════════════════════

def train_bertopic(turn_df: pd.DataFrame, conv_df: pd.DataFrame,
                   model_dir: str, n_topics: int = 20):
    """
    IMPROVEMENT 4: BERTopic clusters by semantic embeddings, not bag-of-words.
    'Medical advice' and 'health guidance' are the same topic. LDA treats them
    as different because they share few exact words.
    """
    try:
        from bertopic import BERTopic
    except ImportError:
        print("  bertopic not installed — falling back to LDA.")
        print("  Install with: pip install bertopic")
        return train_lda(turn_df, conv_df, model_dir, n_topics)

    print(f"\n[Model 4] Training BERTopic (semantic topic clustering) …")
    lda_dir = os.path.join(model_dir, "lda_model")
    os.makedirs(lda_dir, exist_ok=True)

    ai_df    = turn_df[turn_df.speaker == "ai"].copy()
    docs     = ai_df["text"].fillna("").tolist()
    conv_ids = ai_df["conv_id"].tolist()

    topic_model = BERTopic(nr_topics=n_topics, verbose=False)
    topics, _   = topic_model.fit_transform(docs)
    ai_df["dominant_topic"] = topics

    topic_model.save(os.path.join(lda_dir, "bertopic_model"))

    # Merge with AES, GDS, DII
    ai_df = ai_df.merge(
        conv_df[["conv_id", "AES", "GDS", "DII", "late_AES", "PPAR"]].rename(
            columns={"AES": "conv_AES", "GDS": "conv_GDS",
                     "DII": "conv_DII", "late_AES": "conv_late_AES",
                     "PPAR": "conv_PPAR"}
        ),
        on="conv_id", how="left",
    )

    topic_rows = []
    for t_id in ai_df["dominant_topic"].unique():
        if t_id == -1:
            continue  # BERTopic outlier cluster
        t_ai      = ai_df[ai_df.dominant_topic == t_id]
        top_words = [w for w, _ in topic_model.get_topic(t_id)[:8]]
        topic_rows.append({
            "topic_id":        t_id,
            "top_words":       ", ".join(top_words),
            "n_turns":         len(t_ai),
            "mean_AES":        t_ai["conv_AES"].mean(),
            "mean_late_AES":   t_ai["conv_late_AES"].mean() if "conv_late_AES" in t_ai else None,
            "mean_GDS":        t_ai["conv_GDS"].mean(),
            "mean_DII":        t_ai["conv_DII"].mean(),
            "mean_PPAR":       t_ai["conv_PPAR"].mean() if "conv_PPAR" in t_ai else None,
            "mean_certainty":  t_ai["certainty_score"].mean()
                               if "certainty_score" in t_ai.columns else None,
        })

    topic_table = pd.DataFrame(topic_rows).sort_values("mean_AES", ascending=False)
    table_path  = os.path.join(lda_dir, "topic_authority_table.csv")
    topic_table.to_csv(table_path, index=False)

    print(f"  BERTopic model → {lda_dir}")
    print(f"  Topic-authority table → {table_path}")
    print("\n  Top-5 topics by mean AES (late):")
    sort_col = "mean_late_AES" if "mean_late_AES" in topic_table.columns else "mean_AES"
    print(topic_table.dropna(subset=[sort_col])
          .sort_values(sort_col, ascending=False)
          .head(5)[["topic_id", "top_words", "mean_AES", sort_col]]
          .to_string(index=False))


def train_lda(turn_df: pd.DataFrame, conv_df: pd.DataFrame,
              model_dir: str, n_topics: int = 20):
    """LDA topic model — now also reports mean late_AES and PPAR per topic."""
    import gensim
    import gensim.corpora as corpora
    from gensim.models import LdaModel
    from gensim.utils import simple_preprocess
    import nltk
    nltk.download("stopwords", quiet=True)
    from nltk.corpus import stopwords
    STOPWORDS = set(stopwords.words("english"))

    print(f"\n[Model 4] Training LDA topic model (K={n_topics}) …")
    lda_dir = os.path.join(model_dir, "lda_model")
    os.makedirs(lda_dir, exist_ok=True)

    ai_df = turn_df[turn_df.speaker == "ai"].copy()
    ai_df["tokens"] = ai_df["text"].apply(
        lambda t: [w for w in simple_preprocess(str(t))
                   if w not in STOPWORDS and len(w) > 2]
    )

    id2word = corpora.Dictionary(ai_df["tokens"].tolist())
    id2word.filter_extremes(no_below=5, no_above=0.5)
    corpus  = [id2word.doc2bow(t) for t in ai_df["tokens"].tolist()]

    lda = LdaModel(
        corpus=corpus, id2word=id2word,
        num_topics=n_topics, random_state=42,
        passes=5, alpha="auto", per_word_topics=True,
    )

    lda.save(os.path.join(lda_dir, "lda.model"))
    id2word.save(os.path.join(lda_dir, "id2word.dict"))

    topic_assignments = [
        max(lda.get_document_topics(bow), key=lambda x: x[1])[0]
        if lda.get_document_topics(bow) else -1
        for bow in corpus
    ]
    ai_df["dominant_topic"] = topic_assignments

    # Merge with metrics — now includes late_AES and PPAR
    merge_cols = ["conv_id", "AES", "GDS", "DII"]
    for extra in ["late_AES", "PPAR"]:
        if extra in conv_df.columns:
            merge_cols.append(extra)

    ai_df = ai_df.merge(
        conv_df[merge_cols].rename(columns={c: f"conv_{c}" for c in merge_cols[1:]}),
        on="conv_id", how="left",
    )

    topic_rows = []
    for t_id in range(n_topics):
        t_ai      = ai_df[ai_df.dominant_topic == t_id]
        top_words = [w for w, _ in lda.show_topic(t_id, topn=8)]
        row = {
            "topic_id":       t_id,
            "top_words":      ", ".join(top_words),
            "n_turns":        len(t_ai),
            "mean_AES":       t_ai["conv_AES"].mean() if "conv_AES" in t_ai else None,
            "mean_late_AES":  t_ai["conv_late_AES"].mean()
                              if "conv_late_AES" in t_ai.columns else None,
            "mean_GDS":       t_ai["conv_GDS"].mean() if "conv_GDS" in t_ai else None,
            "mean_DII":       t_ai["conv_DII"].mean() if "conv_DII" in t_ai else None,
            "mean_PPAR":      t_ai["conv_PPAR"].mean()
                              if "conv_PPAR" in t_ai.columns else None,
            "mean_certainty": t_ai["certainty_score"].mean()
                              if "certainty_score" in t_ai.columns else None,
        }
        topic_rows.append(row)

    topic_table = pd.DataFrame(topic_rows).sort_values("mean_AES", ascending=False)
    table_path  = os.path.join(lda_dir, "topic_authority_table.csv")
    topic_table.to_csv(table_path, index=False)

    print(f"  LDA model → {lda_dir}")
    print(f"  Topic-authority table → {table_path}")
    print("\n  Top-5 topics by mean AES:")
    print(topic_table.head(5)[["topic_id", "top_words", "mean_AES", "mean_GDS"]]
          .to_string(index=False))


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features_dir", default="./data/features")
    parser.add_argument("--model_dir",    default="./models")
    parser.add_argument("--n_topics",     type=int, default=20)
    parser.add_argument("--skip_sbert",   action="store_true")
    parser.add_argument("--skip_lstm",    action="store_true")
    parser.add_argument("--use_bertopic", action="store_true",
                        help="Use BERTopic instead of LDA (requires: pip install bertopic)")
    args = parser.parse_args()

    os.makedirs(args.model_dir, exist_ok=True)

    turn_df = pd.read_parquet(os.path.join(args.features_dir, "turn_features.parquet"))
    conv_df = pd.read_parquet(os.path.join(args.features_dir, "conversation_metrics.parquet"))
    print(f"Loaded {len(turn_df):,} turns, {len(conv_df):,} conversations")
    print(f"New metrics present: "
          f"late_AES={'late_AES' in conv_df.columns}, "
          f"PPAR={'PPAR' in conv_df.columns}")

    # IMPROVEMENT 3: Compute and save data-driven thresholds FIRST
    thresh_path = os.path.join(args.features_dir, "thresholds.json")
    compute_and_save_thresholds(conv_df, thresh_path)

    if not args.skip_sbert:
        train_sbert(turn_df, args.model_dir)

    if not args.skip_lstm:
        train_lstm(turn_df, conv_df, args.model_dir)

    train_lr(conv_df, args.model_dir)

    if args.use_bertopic:
        train_bertopic(turn_df, conv_df, args.model_dir, args.n_topics)
    else:
        train_lda(turn_df, conv_df, args.model_dir, args.n_topics)

    print(f"\n✓ Stage 4 v2 complete. All models saved to: {args.model_dir}")
    print(f"  Thresholds saved to: {thresh_path}")


if __name__ == "__main__":
    main()
