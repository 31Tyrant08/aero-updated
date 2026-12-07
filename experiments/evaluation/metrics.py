"""Evaluation metrics for QA answer accuracy and sentence-level evidence selection."""

import collections
from dataclasses import dataclass
import re
import string


def normalize_answer(text: str) -> str:
    """Lower text and remove punctuation, articles, and extra whitespace."""
    def remove_articles(s: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", s)

    def white_space_fix(s: str) -> str:
        return " ".join(s.split())

    def remove_punc(s: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in s if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(text.lower())))


def compute_exact_match(prediction: str, ground_truth: str) -> float:
    """Compute binary 1.0/0.0 exact match after standard normalization."""
    return 1.0 if normalize_answer(prediction) == normalize_answer(ground_truth) else 0.0


def compute_token_f1(prediction: str, ground_truth: str) -> float:
    """Compute token-level F1 overlap between prediction and reference answer."""
    pred_tokens = normalize_answer(prediction).split()
    truth_tokens = normalize_answer(ground_truth).split()

    if not pred_tokens or not truth_tokens:
        return 1.0 if pred_tokens == truth_tokens else 0.0

    common = collections.Counter(pred_tokens) & collections.Counter(truth_tokens)
    num_same = sum(common.values())

    if num_same == 0:
        return 0.0

    precision = 1.0 * num_same / len(pred_tokens)
    recall = 1.0 * num_same / len(truth_tokens)
    return (2.0 * precision * recall) / (precision + recall)


_SENTENCE_ABBREVIATIONS = frozenset({
    "jr", "sr", "dr", "mr", "mrs", "ms", "prof", "rev", "st", "mt",
    "gen", "col", "lt", "capt", "sgt", "maj", "pres", "gov", "sen", "rep", "hon",
    "inc", "co", "ltd", "corp", "no", "vol", "vs", "etc", "approx", "ca", "est",
    "e.g", "i.e", "fig", "eq", "pp", "al", "cf",
    "jan", "feb", "mar", "apr", "aug", "sep", "sept", "oct", "nov", "dec",
    "u.s", "u.k", "u.s.a", "a.m", "p.m", "ph.d", "a.d", "b.c",
})


def _normalize_title_key(value: str, strip_file_affixes: bool = False) -> str:
    """Normalize an article title or filename into a comparable identifier."""
    text = value.strip()
    if strip_file_affixes:
        text = text.replace("\\", "/").rsplit("/", 1)[-1]
        text = re.sub(r"\.txt$", "", text, flags=re.IGNORECASE)
        text = re.sub(r"^q\d+_", "", text)
    cleaned = "".join(c if c.isalnum() else "_" for c in text).lower()
    return re.sub(r"_+", "_", cleaned).strip("_")


def title_matches(source: str, title: str) -> bool:
    """Check whether a chunk source name or filename matches a supporting fact title."""
    if not source or not title:
        return True
    if source.strip().lower() == title.strip().lower():
        return True

    src_is_file = source.strip().lower().endswith(".txt")
    clean_src = _normalize_title_key(source, strip_file_affixes=src_is_file)
    clean_tit = _normalize_title_key(title, strip_file_affixes=False)
    if clean_src == clean_tit:
        return True

    # Support 50-char sanitized filename truncation used by convert_hotpotqa.py
    if src_is_file and re.match(r"^q\d+_", source.strip().replace("\\", "/").rsplit("/", 1)[-1]):
        truncated = "".join(c if c.isalnum() else "_" for c in title).lower()[:50]
        truncated = re.sub(r"_+", "_", truncated).strip("_")
        if clean_src == truncated:
            return True

    return False


def split_sentences(text: str) -> list[str]:
    """Split text into sentences without breaking at abbreviations or initials."""
    text = text.strip()
    if not text:
        return []

    sentences: list[str] = []
    start = 0
    for match in re.finditer(r"([.!?])([\"'\)\]\u201d]*)\s+", text):
        punct = match.group(1)
        end_punct = match.end(1)
        split_at = match.end()
        if punct == ".":
            prefix = text[start:end_punct]
            last_word = prefix.rsplit(None, 1)[-1] if prefix.strip() else ""
            stem = last_word.lstrip("(\"'[\u201c").rstrip(".").lower()
            if stem:
                if stem in _SENTENCE_ABBREVIATIONS:
                    continue
                if len(stem) == 1 and stem.isalpha():
                    continue
                if "." in stem and all(
                    len(part) == 1 and part.isalpha() for part in stem.split(".")
                ):
                    continue
                next_char = text[split_at] if split_at < len(text) else ""
                if next_char.islower():
                    continue

        sentence = text[start : match.end(2)].strip()
        if sentence:
            sentences.append(sentence)
        start = split_at

    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def chunk_contains_sentence(chunk_text: str, sentence_text: str) -> bool:
    """Deterministically check if a chunk contains a sentence or its key tokens."""
    clean_sent = " ".join(sentence_text.lower().split())
    clean_chunk = " ".join(chunk_text.lower().split())

    if not clean_sent:
        return False
    if clean_sent in clean_chunk:
        return True

    # Token-set fallback for minor punctuation or whitespace differences
    sent_words = set(re.findall(r"\w+", clean_sent))
    chunk_words = set(re.findall(r"\w+", clean_chunk))

    if sent_words and len(sent_words) >= 3:
        overlap = len(sent_words & chunk_words)
        if overlap / len(sent_words) >= 0.8:
            return True

    return False


def chunk_contains_fact(chunk_source: str, chunk_text: str, fact_title: str, sentence_text: str) -> bool:
    """Check both title/source match AND sentence text match to prevent cross-article false positives."""
    if fact_title and not title_matches(chunk_source, fact_title):
        return False
    return chunk_contains_sentence(chunk_text, sentence_text)


@dataclass(frozen=True)
class EvidenceMetrics:
    """Sentence-level evidence precision, recall, and F1."""

    precision: float
    recall: float
    f1: float


def compute_evidence_metrics(
    selected_chunks: list[tuple[str, str]],
    supporting_facts: list[dict],
) -> EvidenceMetrics:
    """Compute deduplicated, sentence-level Evidence Precision, Recall, and F1.

    Denominators:
    - Recall Denominator: Total unique gold supporting facts for the question (|G|).
    - Precision Denominator: Total unique sentence units extracted from selected context chunks (|S_sentences|).
    - Numerator (for both): Unique gold supporting facts matched in selected context (|S_sentences ∩ G|).
    """
    gold_set = set()
    for fact in supporting_facts:
        if isinstance(fact, dict):
            t = fact.get("title", "").strip()
            txt = fact.get("text", "").strip()
            if txt:
                gold_set.add((t, txt))
        elif isinstance(fact, str) and fact.strip():
            gold_set.add(("", fact.strip()))

    if not gold_set:
        return EvidenceMetrics(
            precision=1.0 if not selected_chunks else 0.0,
            recall=1.0,
            f1=1.0 if not selected_chunks else 0.0,
        )

    if not selected_chunks:
        return EvidenceMetrics(precision=0.0, recall=0.0, f1=0.0)

    selected_sentences = set()
    matched_gold_sentences = set()

    for source, chunk_text in selected_chunks:
        raw_sents = split_sentences(chunk_text)
        for s_text in raw_sents:
            selected_sentences.add((source, s_text))
            for gold_title, gold_text in gold_set:
                if chunk_contains_fact(source, s_text, gold_title, gold_text):
                    matched_gold_sentences.add((gold_title, gold_text))

    recall = len(matched_gold_sentences) / len(gold_set)
    precision = len(matched_gold_sentences) / len(selected_sentences) if selected_sentences else 0.0

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = (2.0 * precision * recall) / (precision + recall)

    return EvidenceMetrics(precision=precision, recall=recall, f1=f1)


def _extract_gold_facts(
    supporting_facts: list[dict] | list[list] | list[str],
    context_paragraphs: list[dict] | None = None,
) -> dict[tuple[str, int | str], tuple[str, str]]:
    """Extract unique gold facts keyed by (title, sent_idx) when available."""
    paragraph_sentences: dict[str, list[str]] = {}
    if context_paragraphs:
        for para in context_paragraphs:
            if isinstance(para, dict) and "title" in para and "text" in para:
                paragraph_sentences[str(para["title"]).strip()] = split_sentences(
                    str(para["text"])
                )

    gold_facts: dict[tuple[str, int | str], tuple[str, str]] = {}
    for fact in supporting_facts:
        if isinstance(fact, dict):
            title = str(fact.get("title", "")).strip()
            sent_idx = fact.get("sent_idx")
            text = str(fact.get("text", "")).strip()
            if not text and isinstance(sent_idx, int) and title in paragraph_sentences:
                sents = paragraph_sentences[title]
                if 0 <= sent_idx < len(sents):
                    text = sents[sent_idx].strip()
            if isinstance(sent_idx, int):
                gold_facts[(title, sent_idx)] = (title, text)
            elif text:
                gold_facts[(title, text)] = (title, text)
        elif isinstance(fact, (list, tuple)) and len(fact) >= 2:
            title = str(fact[0]).strip()
            try:
                sent_idx = int(fact[1])
            except (TypeError, ValueError):
                continue
            text = ""
            if title in paragraph_sentences and 0 <= sent_idx < len(paragraph_sentences[title]):
                text = paragraph_sentences[title][sent_idx].strip()
            gold_facts[(title, sent_idx)] = (title, text)
        elif isinstance(fact, str) and fact.strip():
            text = fact.strip()
            gold_facts[("", text)] = ("", text)

    return gold_facts


def compute_supporting_pair_recall(
    selected_chunks: list[tuple[str, str]],
    supporting_facts: list[dict] | list[list] | list[str],
    context_paragraphs: list[dict] | None = None,
) -> float:
    """Compute binary joint supporting-fact recall preserving (title, sent_idx) matching.

    Returns 1.0 if and only if every unique gold supporting fact in `supporting_facts`
    (keyed by (title, sent_idx) when sent_idx is present, else (title, text)) is matched
    by both article title and sentence text overlap in `selected_chunks`; otherwise 0.0.
    """
    gold_facts = _extract_gold_facts(supporting_facts, context_paragraphs)
    if not gold_facts:
        return 1.0
    if not selected_chunks:
        return 0.0

    matched_keys: set[tuple[str, int | str]] = set()
    for source, chunk_text in selected_chunks:
        raw_sents = split_sentences(chunk_text)
        for key, (gold_title, gold_text) in gold_facts.items():
            if not gold_text or key in matched_keys:
                continue
            if any(
                chunk_contains_fact(source, s_text, gold_title, gold_text)
                for s_text in raw_sents
            ):
                matched_keys.add(key)

    return 1.0 if len(matched_keys) == len(gold_facts) else 0.0


def compute_supporting_paragraph_recall(
    selected_chunks: list[tuple[str, str]],
    supporting_facts: list[dict] | list[list] | list[str],
    context_paragraphs: list[dict] | None = None,
) -> float:
    """Compute binary paragraph-level joint support recall across distinct gold titles.

    Returns 1.0 if and only if every distinct gold supporting title in `supporting_facts`
    has at least one matched supporting fact (via title + sentence text overlap) in
    `selected_chunks`; otherwise returns 0.0.
    """
    gold_facts = _extract_gold_facts(supporting_facts, context_paragraphs)
    if not gold_facts:
        return 1.0
    if not selected_chunks:
        return 0.0

    gold_titles = {gold_title for gold_title, _ in gold_facts.values()}
    matched_titles: set[str] = set()

    for source, chunk_text in selected_chunks:
        raw_sents = split_sentences(chunk_text)
        for gold_title, gold_text in gold_facts.values():
            if not gold_text or gold_title in matched_titles:
                continue
            if any(
                chunk_contains_fact(source, s_text, gold_title, gold_text)
                for s_text in raw_sents
            ):
                matched_titles.add(gold_title)

    return 1.0 if len(matched_titles) == len(gold_titles) else 0.0
