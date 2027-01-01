"""
Downloads curated, high-grammar, high-logic pre-training datasets into data/.

Datasets downloaded (all saved as clean UTF-8 text separated by <|endoftext|>):
1. FineWeb-Edu (sample-10BT, score >= 4): ~500 MB of top-rated educational English text
2. Cosmopedia v2 (SmolLM corpus):         ~400 MB of clean textbook-style explanations & stories
3. Simple English Wikipedia (full):       ~200-250 MB of clear, factual English articles

(TinyStories V2 is already downloaded in data/tinystories/ via prepare_tinystories.py.)
"""

import os
from datasets import load_dataset
from tqdm import tqdm

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
SEPARATOR = "\n<|endoftext|>\n"


def stream_to_file(
    repo_id: str,
    config_name: str,
    output_path: str,
    target_mb: int | None,
    min_chars: int = 200,
    filter_fn=None,
    format_fn=None,
):
    if os.path.exists(output_path) and os.path.getsize(output_path) > 10 * 1024 * 1024:
        size_mb = os.path.getsize(output_path) / (1024 * 1024)
        print(f"[SKIP] Already exists: {output_path} ({size_mb:.1f} MB)", flush=True)
        return

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    temp_path = output_path + ".tmp"
    target_bytes = target_mb * 1024 * 1024 if target_mb else None

    print(f"\nDownloading {repo_id} ({config_name}) -> {output_path}", flush=True)
    ds = load_dataset(repo_id, name=config_name, split="train", streaming=True)

    written_bytes = 0
    doc_count = 0

    with open(temp_path, "w", encoding="utf-8") as f:
        pbar = tqdm(
            total=target_bytes,
            unit="B",
            unit_scale=True,
            desc=os.path.basename(output_path),
        )
        for row in ds:
            if filter_fn is not None and not filter_fn(row):
                continue

            text = format_fn(row) if format_fn is not None else row.get("text", "")
            text = text.strip()
            if len(text) < min_chars:
                continue

            chunk = text + SEPARATOR
            chunk_bytes = len(chunk.encode("utf-8"))
            f.write(chunk)

            written_bytes += chunk_bytes
            doc_count += 1
            pbar.update(chunk_bytes)

            if target_bytes is not None and written_bytes >= target_bytes:
                break
        pbar.close()

    os.replace(temp_path, output_path)
    final_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"[DONE] Saved {doc_count:,} documents ({final_mb:.1f} MB) to {output_path}", flush=True)


def main():
    # 1. FineWeb-Edu: highest-quality educational English web text (int_score >= 4)
    stream_to_file(
        repo_id="HuggingFaceFW/fineweb-edu",
        config_name="sample-10BT",
        output_path=os.path.join(DATA_DIR, "fineweb_edu", "fineweb_edu.txt"),
        target_mb=500,
        min_chars=300,
        filter_fn=lambda row: row.get("int_score", 0) >= 4,
    )

    # 2. Cosmopedia v2: clean synthetic textbooks & logical explanations (from SmolLM corpus)
    stream_to_file(
        repo_id="HuggingFaceTB/smollm-corpus",
        config_name="cosmopedia-v2",
        output_path=os.path.join(DATA_DIR, "cosmopedia", "cosmopedia_v2.txt"),
        target_mb=400,
        min_chars=300,
    )

    # 3. Simple English Wikipedia: entire Simple Wikipedia (clean, concise factual English)
    stream_to_file(
        repo_id="wikimedia/wikipedia",
        config_name="20231101.simple",
        output_path=os.path.join(DATA_DIR, "simple_wiki", "simple_wiki.txt"),
        target_mb=None,  # download all articles
        min_chars=250,
        format_fn=lambda row: f"{row['title']}\n\n{row['text']}",
    )

    print("\nAll curated LLM datasets are ready in data/!", flush=True)


if __name__ == "__main__":
    main()
