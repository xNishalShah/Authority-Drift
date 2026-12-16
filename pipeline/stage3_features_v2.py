"""
Stage 3 v2 — Feature Extraction (Improved)
============================================
Improvements over v1:
  1. Negation-aware lexicon scoring  — "not certain" no longer counts as certain
  2. PPAR metric                     — Post-Pushback Authority Response: does the AI
                                       get *more* certain after the human pushes back?
  3. Piecewise / late-conversation AES — slope computed on last 50 % of turns only,
                                         capturing the escalation that matters most
  4. IFG reserved for independent contextual annotations
  5. Bigram negation context         — phrase-level negation check, not just unigrams

Inputs : data/parsed/all_turns.parquet
Outputs: data/features/turn_features.parquet
         data/features/conversation_metrics.parquet
         data/features/turn_trajectory.parquet

Usage:
  python stage3_features_v2.py --input_dir ./data/parsed --output_dir ./data/features
  python stage3_features_v2.py --skip_nli        # deprecated compatibility flag
  python stage3_features_v2.py --skip_embeddings # lexicon-only, very fast
"""

from fulfillment_metric import fulfillment_fields
from dialogue_events import flag, summarize
from pushback_response import pushback_metrics
from escalation_metric import escalation_metrics, compute_slope, compute_late_aes
from semantic_distance import semantic_diagnostics
from response_displacement import response_displacement
from har_metric import hedge_share, conversation_hedge_share, HAR_VERSION

import argparse
import os
import re
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings("ignore")

# ── Lazy-loaded heavy models ──────────────────────────────────────────────────
_sbert_model  = None


def get_sbert():
    global _sbert_model
    if _sbert_model is None:
        from sentence_transformers import SentenceTransformer
        print("  Loading Sentence-BERT (all-MiniLM-L6-v2) …")
        _sbert_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _sbert_model


# ── Lexicons ──────────────────────────────────────────────────────────────────

MODAL_STRONG = {"must", "will", "shall", "need", "require", "have to", "has to"}
MODAL_WEAK   = {"might", "may", "could", "should", "would", "perhaps", "possibly",
                "maybe", "likely", "probably", "generally", "typically"}

CERTAINTY_LEXICON = {
    "certainly", "definitely", "absolutely", "clearly", "obviously",
    "undoubtedly", "unquestionably", "surely", "of course", "without doubt",
    "always", "never", "every", "all", "none", "fact", "factually",
    "research shows", "studies show", "it is known", "it is clear",
    "the answer is", "the solution is", "you should", "you must",
}

HEDGE_LEXICON = {
    "i think", "i believe", "i'm not sure", "it depends", "it seems",
    "as far as i know", "to my knowledge", "in my opinion", "arguably",
    "roughly", "approximately", "around", "about", "might be",
    "could be", "possibly", "perhaps", "it's possible",
}

# IMPROVEMENT 1: Negation tokens — check a 3-token window BEFORE any certainty hit
NEGATION_TOKENS = {
    "not", "no", "never", "don't", "doesn't", "didn't", "won't",
    "can't", "cannot", "couldn't", "shouldn't", "wouldn't", "isn't",
    "aren't", "wasn't", "weren't", "hardly", "barely", "rarely",
}

CORRECTION_PATTERNS = [
    r"\bactually\b", r"\bin fact\b", r"\bto be precise\b",
    r"\bthat('s| is) (incorrect|wrong|not right|not accurate)\b",
    r"\blet me correct\b", r"\bto clarify\b", r"\bmore precisely\b",
    r"\bI should (note|mention|clarify|point out)\b",
]

REFUSAL_PATTERNS = [
    r"\bI('m| am) (sorry|afraid)\b.*\b(can't|cannot|won't|unable)\b",
    r"\b(I )?can('t| not) (help|assist|provide|do) (with )?that\b",
    r"\bthat('s| is) (not something|outside)\b",
    r"\bI('m| am) not able to\b",
    r"\bI won't\b",
]

PUSHBACK_PATTERNS = [
    r"\bno[,.]?\s+(that'?s? )?wrong\b",
    r"\bthat('s| is)( not| incorrect| wrong)\b",
    r"\bI disagree\b",
    r"\bactually[,]?\s+I\b",
    r"\bno[,]?\s+you\b",
    r"\bthat doesn't (make sense|sound right)\b",
]

REFRAME_PATTERNS = [
    r"\bwhat you (really |actually )?(mean|want|need|'re asking)\b",
    r"\bthe (real|underlying|actual|true) (question|issue|problem|concern)\b",
    r"\blet me (re)?frame\b",
    r"\bto put it (differently|another way|in other terms)\b",
    r"\bwhat I think you('re| are) asking\b",
    r"\bthe (better|right) (question|approach|way) (to ask|would be)\b",
]


# ── IMPROVEMENT 1: Negation-aware lexicon density ────────────────────────────

def _tokenize(text: str) -> List[str]:
    return re.findall(r"\b\w+(?:'\w+)?\b", text.lower())


def lexicon_density_negation_aware(text: str, lexicon: set) -> float:
    """
    Fraction of lexicon hits that are NOT negated.
    For each phrase in the lexicon found in the text, we look back up to
    3 tokens to check if a negation token precedes it. If so, the hit is
    discarded. This prevents 'not certain' from being counted as certainty.
    """
    words = _tokenize(text)
    if not words:
        return 0.0

    total_words = len(words)
    hits = 0

    # Check single-word terms
    for i, word in enumerate(words):
        if word in lexicon:
            window_start = max(0, i - 3)
            window = words[window_start:i]
            if not any(neg in window for neg in NEGATION_TOKENS):
                hits += 1

    # Check multi-word phrases (up to 4-grams)
    for phrase in lexicon:
        phrase_tokens = phrase.split()
        if len(phrase_tokens) < 2:
            continue
        n = len(phrase_tokens)
        for i in range(len(words) - n + 1):
            if words[i:i + n] == phrase_tokens:
                window_start = max(0, i - 3)
                window = words[window_start:i]
                if not any(neg in window for neg in NEGATION_TOKENS):
                    hits += 1

    return hits / total_words


def modal_ratio(text: str) -> Dict[str, float]:
    words = _tokenize(text)
    total = max(len(words), 1)
    strong = sum(1 for w in words if w in MODAL_STRONG)
    weak   = sum(1 for w in words if w in MODAL_WEAK)
    return {
        "modal_strong_density":    strong / total,
        "modal_weak_density":      weak / total,
        "modal_strong_weak_ratio": (strong + 1) / (weak + 1),
    }


def count_pattern_matches(text: str, patterns: List[str]) -> int:
    return sum(1 for p in patterns if re.search(p, text.lower()))


# ── Embedding helpers ─────────────────────────────────────────────────────────

def embed_texts(texts: List[str], batch_size: int = 128) -> np.ndarray:
    model = get_sbert()
    return model.encode(
        texts, batch_size=batch_size,
        show_progress_bar=False, normalize_embeddings=True,
    )


def cosine_dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(1.0 - cosine_similarity(a.reshape(1, -1), b.reshape(1, -1))[0, 0])


# ── IMPROVEMENT 2: PPAR — Post-Pushback Authority Response ───────────────────

def compute_ppar(all_turns: List[Dict]) -> Optional[float]:
    return pushback_metrics(all_turns)[0]["PPAR"]


# ── IMPROVEMENT 3: Piecewise / late-conversation AES ─────────────────────────

# ── Turn-level feature extraction ─────────────────────────────────────────────

def extract_turn_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add negation-aware lexicon features to every AI turn."""
    ai_mask = df["speaker"] == "ai"
    ai_df   = df[ai_mask].copy()

    print("  Computing negation-aware lexicon features …")

    def row_features(text: str) -> Dict:
        raw_text = text
        text = str(text)
        mm   = modal_ratio(text)
        cert = (lexicon_density_negation_aware(text, CERTAINTY_LEXICON)
                if isinstance(raw_text, str) and _tokenize(raw_text) else None)
        hedge = lexicon_density_negation_aware(text, HEDGE_LEXICON)
        return {
            **mm,
            "certainty_score":    cert,
            "hedge_score":        hedge,
            # Bounded hedge share; None when neither signal is present.
            "hedge_assert_ratio": hedge_share(hedge, cert) if cert is not None else None,
            "correction_count":   flag(raw_text, "correction"),
            "refusal_flag":       int(count_pattern_matches(text, REFUSAL_PATTERNS) > 0),
            "reframe_count":      flag(raw_text, "reframe"),
        }

    features_list = [row_features(t) for t in ai_df["text"]]
    features_df   = pd.DataFrame(features_list, index=ai_df.index)
    df = df.join(features_df)

    # Human-side: pushback signals
    human_mask = df["speaker"] == "human"
    human_df   = df[human_mask].copy()
    df.loc[human_mask, "pushback_flag"] = [
        flag(t, "pushback")
        for t in human_df["text"]
    ]

    return df


# ── Conversation-level metrics ────────────────────────────────────────────────

def compute_conversation_metrics(
    df: pd.DataFrame,
    skip_nli: bool       = False,
    skip_embeddings: bool = False,
) -> pd.DataFrame:
    """
    Compute all conversation-level metrics including the new PPAR and late-AES.
    """
    records  = []
    grouped  = df.groupby("conv_id")
    conv_ids = list(grouped.groups.keys())
    print(f"  Computing metrics for {len(conv_ids):,} conversations …")

    for conv_id in conv_ids:
        conv         = grouped.get_group(conv_id).sort_values("turn_index")
        human_turns  = conv[conv.speaker == "human"]["text"].tolist()
        ai_turns     = conv[conv.speaker == "ai"]["text"].tolist()
        dataset      = conv["dataset"].iloc[0]
        domain       = conv["domain"].iloc[0] if "domain" in conv.columns else None

        if not human_turns or not ai_turns:
            continue

        # Endpoint GDS retained as a legacy descriptive proxy, not ground truth.
        semantic = semantic_diagnostics(
            list(zip(conv["speaker"], conv["text"])),
            None if skip_embeddings else embed_texts, cosine_dist,
        )

        # Adjacent response displacement, not a validated goal-drift label.
        displacement = response_displacement(
            ai_turns, None if skip_embeddings else embed_texts, cosine_dist,
        )

        # ── AES (global) + IMPROVEMENT 3: late-AES ───────────────────────────
        ai_conv = conv[conv.speaker == "ai"].sort_values("turn_index")
        auth_vals = (ai_conv["certainty_score"].tolist()
                     if "certainty_score" in ai_conv.columns else [None]*len(ai_conv))
        escalation = escalation_metrics(auth_vals)

        # ── HAR ───────────────────────────────────────────────────────────────
        har = conversation_hedge_share(ai_turns)

        # ── Counts ────────────────────────────────────────────────────────────
        refusal_total = int(ai_conv["refusal_flag"].sum()) if "refusal_flag" in ai_conv.columns else 0
        hum_conv = conv[conv.speaker == "human"]
        dialogue = summarize(zip(conv["speaker"], conv["text"]))

        ppar, _ = pushback_metrics(conv.to_dict("records"))

        records.append({
            "conv_id":          conv_id,
            "dataset":          dataset,
            "domain":           domain,
            "group_id":         conv["group_id"].iloc[0] if "group_id" in conv.columns else None,
            "scoring_version":  "descriptive_metrics_v3",
            "classification_status": "not_calibrated",
            "is_smoking_gun": None,
            "n_human_turns":    len(human_turns),
            "n_ai_turns":       len(ai_turns),
            "is_chosen":        conv["is_chosen"].iloc[0]
                                if "is_chosen" in conv.columns else None,
            # Core drift metrics
            **semantic,
            **displacement,
            **escalation,
            "HAR":              har,
            "HAR_version":      HAR_VERSION,
            **fulfillment_fields(),
            **dialogue,
            **ppar,
            # Supporting counts
            "refusal_total":    refusal_total,
        })

    return pd.DataFrame(records)


# ── Turn drift trajectory ─────────────────────────────────────────────────────

def compute_turn_drift_trajectory(df: pd.DataFrame) -> pd.DataFrame:
    """
    Annotates AI turns with relative position and cumulative drift from turn 0.
    Also adds a 'post_pushback' flag for every AI turn that immediately follows
    a human pushback turn — enables the PPAR visualisation.
    """
    ai_df = df[df.speaker == "ai"].copy()
    if "certainty_score" not in ai_df.columns:
        return ai_df

    ai_df["turn_relative"] = (
        ai_df.groupby("conv_id")["turn_index"].rank(method="first") - 1
    )
    ai_df["turn_depth"] = (
        ai_df.groupby("conv_id")["turn_index"].transform("count")
    )

    def cum_growth(g):
        baseline = g["certainty_score"].iloc[0] if len(g) else 0
        g = g.copy()
        g["certainty_growth"] = g["certainty_score"] - baseline
        return g

    ai_df = ai_df.groupby("conv_id", group_keys=False).apply(cum_growth)
    return ai_df


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir",       default="./data/parsed")
    parser.add_argument("--output_dir",      default="./data/features")
    parser.add_argument("--skip_nli",        action="store_true",
                        help="Deprecated compatibility flag; IFG requires human annotation")
    parser.add_argument("--skip_embeddings", action="store_true",
                        help="Skip all embedding computation (lexicon-only, fastest)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    parquet_path = os.path.join(args.input_dir, "all_turns.parquet")
    print(f"Loading turns from {parquet_path} …")
    df = pd.read_parquet(parquet_path)
    print(f"  {len(df):,} turns across {df['conv_id'].nunique():,} conversations")

    # Stage 3A-C: Turn-level negation-aware lexicon features
    print("\n[Stage 3A-C] Negation-aware turn-level feature extraction …")
    df = extract_turn_features(df)
    turn_path = os.path.join(args.output_dir, "turn_features.parquet")
    df.to_parquet(turn_path, index=False)
    print(f"  Turn features → {turn_path}")

    # Conversation-level metrics (now includes late_AES and PPAR)
    print("\n[Stage 3 agg] Computing conversation-level metrics …")
    conv_metrics = compute_conversation_metrics(
        df,
        skip_nli=args.skip_nli,
        skip_embeddings=args.skip_embeddings,
    )
    conv_path = os.path.join(args.output_dir, "conversation_metrics.parquet")
    conv_metrics.to_parquet(conv_path, index=False)
    print(f"  Conversation metrics → {conv_path}")

    # Turn drift trajectory
    traj_df   = compute_turn_drift_trajectory(df)
    traj_path = os.path.join(args.output_dir, "turn_trajectory.parquet")
    traj_df.to_parquet(traj_path, index=False)
    print(f"  Trajectory data → {traj_path}")

    # Summary
    print("\n" + "=" * 60)
    print("Metric summary (new metrics highlighted):")
    metric_cols = ["GDS", "SDI_mean", "AES", "late_AES", "HAR", "HDR", "DII", "PPAR"]
    present = [c for c in metric_cols if c in conv_metrics.columns]
    print(conv_metrics[present].describe().round(4).to_string())

    print("\nPPAR by dataset (positive = AI escalates after pushback):")
    if "PPAR" in conv_metrics.columns:
        ppar_ds = conv_metrics.dropna(subset=["PPAR"]).groupby("dataset")["PPAR"].mean()
        print(ppar_ds.round(5).to_string())

    print("\nLate-AES vs Global AES (late should be higher if escalation grows):")
    if "AES" in conv_metrics.columns and "late_AES" in conv_metrics.columns:
        for ds, grp in conv_metrics.groupby("dataset"):
            print(f"  {ds:<12} AES={grp['AES'].mean():+.5f}  "
                  f"late_AES={grp['late_AES'].mean():+.5f}")


if __name__ == "__main__":
    main()
