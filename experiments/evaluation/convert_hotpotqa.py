"""Download/load HotpotQA dev distractor set and convert a 50-question sample for AERO."""

from collections import Counter
import argparse
import json
from pathlib import Path
import random
import sys
import urllib.request

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

HOTPOT_URL = "https://huggingface.co/datasets/namlh2004/hotpotqa/resolve/main/hotpot_dev_distractor_v1.json"
FALLBACK_URL = "https://huggingface.co/datasets/namlh2004/hotpotqa/resolve/7e54db4656209750ff487f6fdf8e39a66dba136b/hotpot_dev_distractor_v1.json"

RAW_DATASET_PATH = PROJECT_ROOT / "experiments" / "evaluation" / "hotpot_dev_distractor_v1.json"
OUTPUT_DATASET_PATH = PROJECT_ROOT / "experiments" / "evaluation" / "hotpotqa_sample_50.json"
STRATIFIED_OUTPUT_PATH = PROJECT_ROOT / "experiments" / "evaluation" / "hotpotqa_stratified_150.json"
DATA_DIR = PROJECT_ROOT / "data" / "hotpotqa_sample"
REQUESTED_LEVELS = ("easy", "medium", "hard")


def download_hotpotqa_if_missing() -> Path:
    """Ensure raw HotpotQA distractor json is available locally."""
    if RAW_DATASET_PATH.exists() and RAW_DATASET_PATH.stat().st_size > 1000:
        print(f"Found existing HotpotQA dataset at {RAW_DATASET_PATH}")
        return RAW_DATASET_PATH

    print("Downloading HotpotQA dev distractor dataset...")
    for url in (HOTPOT_URL, FALLBACK_URL):
        try:
            print(f"Fetching from {url}...")
            req = urllib.request.Request(url, headers={"User-Agent": "AERO-Research-Agent"})
            with urllib.request.urlopen(req, timeout=30) as response, open(RAW_DATASET_PATH, "wb") as out_file:
                out_file.write(response.read())
            print(f"Successfully downloaded to {RAW_DATASET_PATH}")
            return RAW_DATASET_PATH
        except Exception as error:
            print(f"Warning: Failed to download from {url}: {error}")

    raise RuntimeError(
        f"Could not download HotpotQA dataset. Please place 'hotpot_dev_distractor_v1.json' manually at {RAW_DATASET_PATH}"
    )


def _convert_example(item: dict) -> dict:
    """Convert one raw HotpotQA item into AERO evaluation record format."""
    q_id = item["_id"]
    question = item["question"].strip()
    answer = item["answer"].strip()
    q_type = item.get("type", "unknown")
    level = item.get("level", "unknown")

    context_dict = {title: sentences for title, sentences in item["context"]}
    supporting_facts_raw = item.get("supporting_facts", [])
    supporting_facts = []
    gold_sentences = []

    for supp_title, sent_idx in supporting_facts_raw:
        if supp_title in context_dict and 0 <= sent_idx < len(context_dict[supp_title]):
            sent_text = context_dict[supp_title][sent_idx].strip()
            supporting_facts.append({
                "title": supp_title,
                "sent_idx": sent_idx,
                "text": sent_text,
            })
            gold_sentences.append(sent_text)

    return {
        "example_id": q_id,
        "question": question,
        "reference_answer": answer,
        "type": q_type,
        "level": level,
        "relevant_source_information": " ".join(gold_sentences),
        "supporting_facts": supporting_facts,
        "context_titles": list(context_dict.keys()),
        "context_paragraphs": [
            {"title": p_title, "text": " ".join(p_sentences).strip()}
            for p_title, p_sentences in item["context"]
        ],
    }


def _proportional_quotas(strata_counts: dict[tuple[str, str], int], target: int) -> dict[tuple[str, str], int]:
    """Allocate `target` samples proportionally across strata via largest remainder."""
    total = sum(strata_counts.values())
    if target >= total:
        return dict(strata_counts)

    exact = {k: (v * target) / total for k, v in strata_counts.items()}
    quotas = {k: int(exact[k]) for k in strata_counts}
    remainder = target - sum(quotas.values())
    order = sorted(
        strata_counts.keys(),
        key=lambda k: (-(exact[k] - quotas[k]), k),
    )
    for k in order[:remainder]:
        quotas[k] += 1
    return quotas


def create_stratified_sample(
    num_examples: int = 150,
    seed: int = 42,
    output_path: Path = STRATIFIED_OUTPUT_PATH,
    raw_data: list[dict] | None = None,
) -> dict:
    """Create a reproducible stratified HotpotQA sample across available (level, type) strata.

    Explicitly reports any unavailable requested difficulty levels (`easy`, `medium`, `hard`)
    without silently substituting them.
    """
    if num_examples <= 0:
        raise ValueError("num_examples must be positive.")

    if raw_data is None:
        raw_path = download_hotpotqa_if_missing()
        raw_data = json.loads(raw_path.read_text(encoding="utf-8"))

    available_level_counts = {
        lvl: sum(1 for item in raw_data if item.get("level") == lvl)
        for lvl in REQUESTED_LEVELS
    }
    unavailable_levels = [lvl for lvl in REQUESTED_LEVELS if available_level_counts[lvl] == 0]

    strata: dict[tuple[str, str], list[dict]] = {}
    for item in raw_data:
        key = (str(item.get("level", "unknown")), str(item.get("type", "unknown")))
        strata.setdefault(key, []).append(item)

    strata_counts = {k: len(v) for k, v in sorted(strata.items())}
    quotas = _proportional_quotas(strata_counts, min(num_examples, len(raw_data)))

    rng = random.Random(seed)
    sampled_raw: list[dict] = []
    for key in sorted(quotas):
        pool = strata[key]
        quota = quotas[key]
        if quota > 0:
            sampled_raw.extend(rng.sample(pool, quota))
    rng.shuffle(sampled_raw)

    examples = [_convert_example(item) for item in sampled_raw]
    sample_level_counts = dict(Counter(ex["level"] for ex in examples))
    sample_type_counts = dict(Counter(ex["type"] for ex in examples))
    sample_strata_counts = {
        f"{lvl}:{qtype}": count
        for (lvl, qtype), count in sorted(Counter((ex["level"], ex["type"]) for ex in examples).items())
    }
    paragraph_count = sum(len(ex["context_paragraphs"]) for ex in examples)

    warning = None
    if unavailable_levels:
        warning = (
            f"Requested difficulty levels {unavailable_levels} have 0 examples in source corpus "
            f"(available_level_counts={available_level_counts}). Sampled proportionally across "
            f"available (level, type) strata without silent substitution."
        )

    payload = {
        "name": f"HotpotQA Stratified Sample ({len(examples)} Questions, seed={seed})",
        "description": "Reproducible stratified subset from HotpotQA dev distractor v1",
        "provenance": "Official HotpotQA dev distractor benchmark subset",
        "seed": seed,
        "num_examples": len(examples),
        "total_corpus_paragraphs": paragraph_count,
        "requested_levels": list(REQUESTED_LEVELS),
        "available_level_counts": available_level_counts,
        "unavailable_levels": unavailable_levels,
        "sample_level_counts": sample_level_counts,
        "sample_type_counts": sample_type_counts,
        "sample_strata_counts": sample_strata_counts,
        "warning": warning,
        "examples": examples,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved stratified dataset ({len(examples)} examples, seed={seed}) to {output_path}")
    print(f"Source available_level_counts={available_level_counts}, unavailable_levels={unavailable_levels}")
    print(f"Sample strata distribution={sample_strata_counts}")
    if warning:
        print(f"WARNING: {warning}")
    return payload


def convert_hotpotqa_sample(num_examples: int = 50) -> dict:
    """Convert first num_examples from HotpotQA into AERO evaluation dataset format."""
    raw_path = download_hotpotqa_if_missing()
    raw_data = json.loads(raw_path.read_text(encoding="utf-8"))

    sample_raw = raw_data[:num_examples]
    examples = []
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    paragraph_count = 0
    for idx, item in enumerate(sample_raw, start=1):
        for p_title, p_sentences in item["context"]:
            paragraph_text = " ".join(p_sentences).strip()
            safe_title = "".join(c if c.isalnum() else "_" for c in p_title)[:50]
            doc_filename = f"q{idx:02d}_{safe_title}.txt"
            doc_path = DATA_DIR / doc_filename
            doc_path.write_text(paragraph_text, encoding="utf-8")
            paragraph_count += 1
        examples.append(_convert_example(item))

    output_payload = {
        "name": f"HotpotQA Development Sample ({num_examples} Questions)",
        "description": "Converted 50-question subset from HotpotQA dev distractor v1.1",
        "provenance": "Official HotpotQA dev distractor benchmark subset",
        "num_examples": len(examples),
        "total_corpus_paragraphs": paragraph_count,
        "examples": examples,
    }

    OUTPUT_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_DATASET_PATH.write_text(json.dumps(output_payload, indent=2), encoding="utf-8")
    print(f"Saved converted dataset with {len(examples)} examples to {OUTPUT_DATASET_PATH}")
    print(f"Saved {paragraph_count} paragraph documents to {DATA_DIR}")
    return output_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert HotpotQA samples for AERO.")
    parser.add_argument("--stratified", action="store_true", help="Create a stratified sample.")
    parser.add_argument("--num-examples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.stratified:
        create_stratified_sample(
            num_examples=args.num_examples or 150,
            seed=args.seed,
            output_path=args.output or STRATIFIED_OUTPUT_PATH,
        )
    else:
        convert_hotpotqa_sample(args.num_examples or 50)


if __name__ == "__main__":
    main()
