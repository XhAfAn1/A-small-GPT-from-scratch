"""
Fast pre-tokenization of ALL 4 curated datasets in data/ into compact uint16
binary files for zero-RAM-overhead training via numpy.memmap:
  - data/pretrain_train.bin
  - data/pretrain_val.bin

Uses tiktoken's GPT-2 BPE encoding (100% bit-for-bit identical token IDs to our
pure-Python src/tokenizer.py, just Rust-accelerated so 3.3 GB finishes in ~1 min).
"""

import os
import time
import numpy as np
import tiktoken

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_BIN = os.path.join(DATA_DIR, "pretrain_train.bin")
VAL_BIN = os.path.join(DATA_DIR, "pretrain_val.bin")

DATASETS = [
    ("TinyStories V2", os.path.join(DATA_DIR, "tinystories", "TinyStoriesV2-GPT4-train.txt")),
    ("FineWeb-Edu", os.path.join(DATA_DIR, "fineweb_edu", "fineweb_edu.txt")),
    ("Cosmopedia v2", os.path.join(DATA_DIR, "cosmopedia", "cosmopedia_v2.txt")),
    ("Simple Wikipedia", os.path.join(DATA_DIR, "simple_wiki", "simple_wiki.txt")),
]


def tokenize_all():
    enc = tiktoken.get_encoding("gpt2")
    eos_id = enc.eot_token  # 50256 (<|endoftext|>)

    chunk_chars = 8_000_000  # 8 MB chunks to keep RAM tiny
    val_every_n_chunks = 50  # ~2% of chunks go to validation across all 4 datasets

    total_train_tokens = 0
    total_val_tokens = 0
    t_start = time.time()

    with open(TRAIN_BIN, "wb") as f_train, open(VAL_BIN, "wb") as f_val:
        for name, path in DATASETS:
            if not os.path.exists(path):
                print(f"[SKIP] Missing: {path}", flush=True)
                continue

            size_mb = os.path.getsize(path) / (1024 * 1024)
            print(f"\nTokenizing {name} ({size_mb:.1f} MB)...", flush=True)
            t0 = time.time()
            ds_train = 0
            ds_val = 0
            chunk_idx = 0

            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                while True:
                    text = f.read(chunk_chars)
                    if not text:
                        break
                    chunk_idx += 1

                    # Encode with <|endoftext|> recognized as special token 50256
                    ids = enc.encode(text, allowed_special={"<|endoftext|>"})
                    arr = np.array(ids, dtype=np.uint16)

                    # Send 1st chunk and every 50th chunk to validation so val covers all 4 datasets
                    if chunk_idx == 1 or chunk_idx % val_every_n_chunks == 0:
                        f_val.write(arr.tobytes())
                        ds_val += len(arr)
                    else:
                        f_train.write(arr.tobytes())
                        ds_train += len(arr)

                    if chunk_idx % 25 == 0:
                        print(f"  ... {ds_train + ds_val:,} tokens ({time.time() - t0:.1f}s)", flush=True)

            # Separate datasets cleanly with <|endoftext|>
            f_train.write(np.array([eos_id], dtype=np.uint16).tobytes())
            ds_train += 1

            total_train_tokens += ds_train
            total_val_tokens += ds_val
            print(f"  [DONE] {name}: {ds_train:,} train + {ds_val:,} val tokens in {time.time() - t0:.1f}s", flush=True)

    train_mb = os.path.getsize(TRAIN_BIN) / (1024 * 1024)
    val_mb = os.path.getsize(VAL_BIN) / (1024 * 1024)
    print("\n" + "=" * 64, flush=True)
    print(f"ALL DATASETS TOKENIZED in {time.time() - t_start:.1f}s!", flush=True)
    print(f"  Train: {total_train_tokens:,} tokens ({train_mb:.1f} MB) -> {TRAIN_BIN}", flush=True)
    print(f"  Val  : {total_val_tokens:,} tokens ({val_mb:.1f} MB) -> {VAL_BIN}", flush=True)
    print("=" * 64, flush=True)


if __name__ == "__main__":
    tokenize_all()
