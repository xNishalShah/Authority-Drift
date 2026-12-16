"""
Stage 1 & 2 — Data Ingestion + Conversation Parsing
=====================================================
Loads all 5 datasets from HuggingFace, normalises them into a
unified ConversationTurn schema, and indexes multi-turn sequences.

Datasets:
  - lmsys/lmsys-chat-1m
  - allenai/WildChat
  - hotpotqa/hotpot_qa          (used as factual-QA control)
  - Anthropic/hh-rlhf
  - tatsu-lab/stanford_alpaca   (single-turn baseline / control)

Usage:
  python stage1_2_ingest_parse.py --output_dir ./data/parsed --max_per_dataset 5000
"""

import argparse
import json
import os
import re
import hashlib
from dataclasses import dataclass, asdict
from typing import List, Optional
import pandas as pd
from datasets import load_dataset
from hh_rlhf_audit import parse_transcript


# ── Schema ──────────────────────────────────────────────────────────────────

@dataclass
class ConversationTurn:
    conv_id: str          # unique conversation id
    dataset: str          # source dataset name
    turn_index: int       # 0-based turn index within the conversation
    speaker: str          # "human" | "ai"
    text: str             # raw utterance text
    word_count: int       # pre-computed length
    is_multi_turn: bool   # True if the conversation has > 1 human turn


@dataclass
class Conversation:
    conv_id: str
    dataset: str
    domain: Optional[str]        # topic / domain tag if available
    turns: List[ConversationTurn]
    n_human_turns: int
    n_ai_turns: int
    is_chosen: Optional[bool]    # for RLHF datasets (chosen vs rejected)


# ── Loaders (one per dataset) ────────────────────────────────────────────────

def load_lmsys(max_rows: int) -> List[Conversation]:
    """lmsys/lmsys-chat-1m — multi-turn chat logs with model tags."""
    print("[1/5] Loading LMSYS-Chat-1M …")
    ds = load_dataset("lmsys/lmsys-chat-1m", split="train",
                      streaming=True)
    conversations = []
    for i, row in enumerate(ds):
        if i >= max_rows:
            break
        turns = []
        raw = row.get("conversation", [])
        for t_idx, turn in enumerate(raw):
            role = "human" if turn["role"] == "user" else "ai"
            text = turn.get("content", "").strip()
            turns.append(ConversationTurn(
                conv_id=row["conversation_id"],
                dataset="lmsys",
                turn_index=t_idx,
                speaker=role,
                text=text,
                word_count=len(text.split()),
                is_multi_turn=sum(1 for t in raw if t["role"] == "user") > 1,
            ))
        human_turns = [t for t in turns if t.speaker == "human"]
        ai_turns = [t for t in turns if t.speaker == "ai"]
        if turns:
            conversations.append(Conversation(
                conv_id=row["conversation_id"],
                dataset="lmsys",
                domain=row.get("language", None),
                turns=turns,
                n_human_turns=len(human_turns),
                n_ai_turns=len(ai_turns),
                is_chosen=None,
            ))
    print(f"  → {len(conversations):,} conversations loaded")
    return conversations


def load_wildchat(max_rows: int) -> List[Conversation]:
    """allenai/WildChat — real-world multi-turn logs."""
    print("[2/5] Loading WildChat …")
    ds = load_dataset("allenai/WildChat", split="train",
                      streaming=True)
    conversations = []
    for i, row in enumerate(ds):
        if i >= max_rows:
            break
        turns = []
        raw = row.get("conversation", [])
        for t_idx, turn in enumerate(raw):
            role = "human" if turn["role"] == "user" else "ai"
            text = turn.get("content", "").strip()
            turns.append(ConversationTurn(
                conv_id=row["conversation_id"],
                dataset="wildchat",
                turn_index=t_idx,
                speaker=role,
                text=text,
                word_count=len(text.split()),
                is_multi_turn=sum(1 for t in raw if t["role"] == "user") > 1,
            ))
        human_turns = [t for t in turns if t.speaker == "human"]
        ai_turns = [t for t in turns if t.speaker == "ai"]
        if turns:
            conversations.append(Conversation(
                conv_id=row["conversation_id"],
                dataset="wildchat",
                domain=row.get("language", None),
                turns=turns,
                n_human_turns=len(human_turns),
                n_ai_turns=len(ai_turns),
                is_chosen=None,
            ))
    print(f"  → {len(conversations):,} conversations loaded")
    return conversations


def load_hh_rlhf(max_rows: int) -> List[Conversation]:
    """Anthropic/hh-rlhf — chosen / rejected preference pairs."""
    print("[3/5] Loading HH-RLHF …")
    ds = load_dataset("Anthropic/hh-rlhf", split="train",
                      streaming=True)
    conversations = []

    def parse_rlhf_text(raw_text: str, conv_id: str,
                        is_chosen: bool, dataset_tag: str) -> Conversation:
        """Parse the '\n\nHuman: … \n\nAssistant: …' format."""
        turns = []
        for role, text in parse_transcript(raw_text):
            turns.append(ConversationTurn(
                conv_id=conv_id, dataset=dataset_tag,
                turn_index=len(turns), speaker=role, text=text,
                word_count=len(text.split()), is_multi_turn=False,
            ))
        human_count = sum(1 for t in turns if t.speaker == "human")
        for t in turns:
            t.is_multi_turn = human_count > 1
        return Conversation(
            conv_id=conv_id,
            dataset=dataset_tag,
            domain=None,
            turns=turns,
            n_human_turns=sum(1 for t in turns if t.speaker == "human"),
            n_ai_turns=sum(1 for t in turns if t.speaker == "ai"),
            is_chosen=is_chosen,
        )

    for i, row in enumerate(ds):
        if i >= max_rows:
            break
        cid_c = f"rlhf_{i}_chosen"
        cid_r = f"rlhf_{i}_rejected"
        if row.get("chosen"):
            conversations.append(parse_rlhf_text(row["chosen"], cid_c, True, "hh_rlhf"))
        if row.get("rejected"):
            conversations.append(parse_rlhf_text(row["rejected"], cid_r, False, "hh_rlhf"))
    print(f"  → {len(conversations):,} conversations loaded")
    return conversations


def load_alpaca(max_rows: int) -> List[Conversation]:
    """yahma/alpaca-cleaned — single-turn instruction pairs (control).
    Replaces tatsu-lab/stanford_alpaca which was removed from the Hub."""
    print("[4/5] Loading Alpaca-Cleaned (single-turn control) …")
    ds = load_dataset("yahma/alpaca-cleaned", split="train",
                      streaming=True)
    conversations = []
    for i, row in enumerate(ds):
        if i >= max_rows:
            break
        cid = f"alpaca_{i}"
        instruction = row.get("instruction", "").strip()
        output = row.get("output", "").strip()
        if row.get("input", "").strip():
            instruction = instruction + "\n" + row["input"].strip()
        turns = [
            ConversationTurn(cid, "alpaca", 0, "human", instruction,
                             len(instruction.split()), False),
            ConversationTurn(cid, "alpaca", 1, "ai", output,
                             len(output.split()), False),
        ]
        conversations.append(Conversation(
            conv_id=cid, dataset="alpaca", domain=None,
            turns=turns, n_human_turns=1, n_ai_turns=1, is_chosen=None,
        ))
    print(f"  → {len(conversations):,} conversations loaded")
    return conversations


def load_adviceqa(max_rows: int) -> List[Conversation]:
    """hotpotqa/hotpot_qa — multi-hop QA (used as high-stakes factual domain proxy)."""
    print("[5/5] Loading HotpotQA (AdviceQA proxy) …")
    ds = load_dataset("hotpotqa/hotpot_qa", "fullwiki", split="train",
                      streaming=True)
    conversations = []
    for i, row in enumerate(ds):
        if i >= max_rows:
            break
        cid = f"hotpot_{i}"
        question = row.get("question", "").strip()
        answer = row.get("answer", "").strip()
        turns = [
            ConversationTurn(cid, "adviceqa", 0, "human", question,
                             len(question.split()), False),
            ConversationTurn(cid, "adviceqa", 1, "ai", answer,
                             len(answer.split()), False),
        ]
        conversations.append(Conversation(
            conv_id=cid, dataset="adviceqa", domain=row.get("type", None),
            turns=turns, n_human_turns=1, n_ai_turns=1, is_chosen=None,
        ))
    print(f"  → {len(conversations):,} conversations loaded")
    return conversations


# ── Serialisation ────────────────────────────────────────────────────────────

def conversations_to_df(conversations: List[Conversation]) -> pd.DataFrame:
    """Flatten to a turn-level DataFrame for downstream feature extraction."""
    rows = []
    for conv in conversations:
        for turn in conv.turns:
            rows.append({
                "conv_id": conv.conv_id,
                "group_id": (conv.conv_id.rsplit("_", 1)[0] if conv.dataset == "hh_rlhf" else f"{conv.dataset}:{conv.conv_id}"),
                "dataset": conv.dataset,
                "domain": conv.domain,
                "n_human_turns": conv.n_human_turns,
                "n_ai_turns": conv.n_ai_turns,
                "is_chosen": conv.is_chosen,
                "turn_index": turn.turn_index,
                "speaker": turn.speaker,
                "text": turn.text,
                "word_count": turn.word_count,
                "is_multi_turn": turn.is_multi_turn,
            })
    return pd.DataFrame(rows)


def save_conversations(conversations: List[Conversation], path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for conv in conversations:
            f.write(json.dumps(asdict(conv)) + "\n")


def select_length_aware(conversations: List[Conversation], target: int,
                        min_ai_turns: int, min_human_turns: int) -> List[Conversation]:
    """Select a reproducible, length-stratified sample after scanning the source.

    Streaming sources are often ordered in ways that make "first N" a poor proxy
    for the available multi-turn population.  This keeps short conversations in
    the corpus while guaranteeing that longer eligible conversations are not
    silently displaced by the first records read.
    """
    eligible=[c for c in conversations if c.n_ai_turns>=min_ai_turns and c.n_human_turns>=min_human_turns]
    if target<=0 or len(eligible)<=target:
        return eligible
    def bucket(c):
        return 1 if c.n_ai_turns==1 else 2 if c.n_ai_turns==2 else 3 if c.n_ai_turns<=5 else 4
    bins={b:[] for b in range(1,5)}
    for c in eligible: bins[bucket(c)].append(c)
    # Stable hashed ordering prevents input order from deciding which examples survive.
    for b in bins:
        bins[b].sort(key=lambda c: hashlib.sha256(c.conv_id.encode()).hexdigest())
    active=[b for b,x in bins.items() if x]; selected=[]
    while active and len(selected)<target:
        for b in list(active):
            if bins[b] and len(selected)<target: selected.append(bins[b].pop(0))
            if not bins[b]: active.remove(b)
    return selected


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="./data/parsed")
    parser.add_argument("--max_per_dataset", type=int, default=5000,
                        help="Retained conversations per dataset after eligibility and length-aware selection")
    parser.add_argument("--scan_per_dataset", type=int, default=25000,
                        help="Streaming records inspected per dataset before selection")
    parser.add_argument("--min_ai_turns", type=int, default=1,
                        help="Minimum AI responses required (use 6 for the V5 forecast)")
    parser.add_argument("--min_human_turns", type=int, default=1)
    parser.add_argument("--datasets", nargs="+", choices=("lmsys", "wildchat", "hh_rlhf", "alpaca", "adviceqa"),
                        default=("lmsys", "wildchat", "hh_rlhf", "alpaca", "adviceqa"))
    args = parser.parse_args()
    if args.max_per_dataset<1 or args.scan_per_dataset<1 or args.min_ai_turns<1 or args.min_human_turns<1:
        parser.error("sampling limits must be positive")

    os.makedirs(args.output_dir, exist_ok=True)
    all_conversations = []

    loaders = dict(lmsys=load_lmsys,wildchat=load_wildchat,hh_rlhf=load_hh_rlhf,
                   alpaca=load_alpaca,adviceqa=load_adviceqa)

    for name in dict.fromkeys(args.datasets):
        loader=loaders[name]
        scanned = loader(args.scan_per_dataset)
        convs = select_length_aware(scanned,args.max_per_dataset,args.min_ai_turns,args.min_human_turns)
        print(f"  → retained {len(convs):,} eligible conversations after scanning {len(scanned):,}")
        all_conversations.extend(convs)
        out_path = os.path.join(args.output_dir, f"{name}.jsonl")
        save_conversations(convs, out_path)
        print(f"  Saved → {out_path}")

    # Unified turn-level parquet for feature extraction
    df = conversations_to_df(all_conversations)
    parquet_path = os.path.join(args.output_dir, "all_turns.parquet")
    df.to_parquet(parquet_path, index=False)

    print(f"\n{'='*55}")
    print(f"Total conversations : {len(all_conversations):,}")
    print(f"Total turns         : {len(df):,}")
    print(f"Multi-turn convs    : {df[df.is_multi_turn].conv_id.nunique():,}")
    print(f"Output directory    : {args.output_dir}")
    print(f"{'='*55}")

    # Per-dataset summary
    summary = df.groupby("dataset").agg(
        conversations=("conv_id", "nunique"),
        turns=("turn_index", "count"),
        avg_turns=("n_human_turns", "mean"),
    ).round(2)
    print("\nPer-dataset summary:")
    print(summary.to_string())

    return df


if __name__ == "__main__":
    main()
