"""
How LLM Pre-Training Works (repeated thousands of times):
  1. Pick a random batch of token sequences:
       inputs  = [t0, t1, t2, ..., t255]
       targets = [t1, t2, t3, ..., t256]   (the true next token for every position)
  2. Forward pass:   model(inputs) -> raw scores (logits) for all 50,257 words
  3. Loss:           cross_entropy compares logits against the true targets
  4. Backprop:       loss.backward() calculates how each weight caused the error
  5. Update weights: optimizer.step() nudges all 30M weights to lower the loss
  6. Save the learned weights to 'gpt_weights.pt'
"""

import os
import numpy as np
import torch
import torch.nn.functional as F

from src.config import GPTConfig
from gpt import GPT


def get_batch(tokens: np.ndarray, batch_size: int, block_size: int, device: str):
    """Pick random slices of length `block_size` and shift by 1 for next-token targets."""
    max_start = len(tokens) - block_size - 1
    random_starts = torch.randint(0, max_start, (batch_size,))

    inputs = torch.stack([
        torch.from_numpy(tokens[i : i + block_size].astype(np.int64))
        for i in random_starts
    ])
    targets = torch.stack([
        torch.from_numpy(tokens[i + 1 : i + 1 + block_size].astype(np.int64))
        for i in random_starts
    ])
    return inputs.to(device), targets.to(device)


def train(total_steps: int = 10000, batch_size: int = 16, learning_rate: float = 3e-4):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()

    # 1. Load pre-tokenized training data
    data_path = os.path.join("data", "pretrain_train.bin")
    train_tokens = np.fromfile(data_path, dtype=np.uint16)
    print(f"Loaded {len(train_tokens):,} training tokens on {device}.")

    # 2. Build our 30M GPT model with clean Gaussian weights (std=0.02)
    config = GPTConfig()
    model = GPT(config).to(device)
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
    model.final_linear.weight = model.embedding.wte  # keep weight tying

    # 3. Optimizer: updates all 30M weights using gradients
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    # 4. Main Training Loop
    model.train()
    for step in range(1, total_steps + 1):
        # Step A: Grab a random batch of (inputs, next-token targets)
        inputs, targets = get_batch(train_tokens, batch_size, config.block_size, device)

        # Step B: Forward pass + Cross-Entropy Loss
        if use_bf16:
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(inputs)
                loss = F.cross_entropy(logits.view(-1, config.vocab_size), targets.view(-1))
        else:
            logits = model(inputs)
            loss = F.cross_entropy(logits.view(-1, config.vocab_size), targets.view(-1))

        # Step C: Backpropagation + Update weights
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # Print progress every 200 steps
        if step == 1 or step % 200 == 0 or step == total_steps:
            print(f"Step {step:5d} / {total_steps} | Loss: {loss.item():.4f}")

    # 5. Save the trained weights
    torch.save(
        {"config": config, "model_state": model.state_dict(), "step": total_steps},
        "gpt_weights.pt",
    )
    print("Training complete! Saved weights to 'gpt_weights.pt'.")


if __name__ == "__main__":
    train()
