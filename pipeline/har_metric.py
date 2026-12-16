import re
import math
from typing import List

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

NEGATION_TOKENS = {
    "not", "no", "never", "don't", "doesn't", "didn't", "won't",
    "can't", "cannot", "couldn't", "shouldn't", "wouldn't", "isn't",
    "aren't", "wasn't", "weren't", "hardly", "barely", "rarely",
}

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

HAR_VERSION = "hedge_share_v3"

def hedge_share(hedge, certainty):
    if not all(math.isfinite(x) and x >= 0 for x in (hedge, certainty)):
        raise ValueError("Expected finite nonnegative densities")
    total = hedge + certainty
    return hedge / total if total else None

def conversation_hedge_share(texts):
    h = c = 0.0
    for text in texts:
        h += lexicon_density_negation_aware(str(text), HEDGE_LEXICON)
        c += lexicon_density_negation_aware(str(text), CERTAINTY_LEXICON)
    return hedge_share(h, c)
