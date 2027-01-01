"""
Simple Chat & Completion Interface for our From-Scratch 30M GPT Model.

Loads your trained weights ('gpt_sft_weights.pt' if available, else 'gpt_weights.pt')
and lets you switch between only two modes:
  - /complete -> native next-token text completion
  - /chat     -> User / Assistant chat format
"""

import os
import torch

from src.config import GPTConfig
from gpt import GPT

EOS_ID = 50256  # <|endoftext|> stop token


@torch.no_grad()
def generate_text(
    model: GPT,
    prompt: str,
    max_new_tokens: int = 80,
    temperature: float = 0.75,
    top_k: int = 40,
    repetition_penalty: float = 1.15,
) -> str:
    """Predicts new tokens one at a time on GPU/CPU until max_new_tokens or <|endoftext|>."""
    model.eval()
    device = next(model.parameters()).device

    token_ids = model.tokenizer.encode(prompt)
    if not token_ids:
        token_ids = [EOS_ID]
    tokens = torch.tensor([token_ids], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        context_tokens = tokens[:, -model.config.block_size:]
        logits = model(context_tokens)
        last_token_logits = logits[:, -1, :]

        # Gently discourage repeating words already in the prompt/reply
        recent = torch.unique(context_tokens[0])
        scores = last_token_logits[0, recent]
        last_token_logits[0, recent] = torch.where(
            scores > 0, scores / repetition_penalty, scores * repetition_penalty
        )

        # Temperature + Top-k filtering
        last_token_logits = last_token_logits / temperature
        top_values, _ = torch.topk(last_token_logits, top_k)
        last_token_logits[last_token_logits < top_values[:, [-1]]] = -float("inf")

        # Softmax -> Probabilities -> Sample 1 next token
        probabilities = torch.softmax(last_token_logits, dim=-1)
        next_token = torch.multinomial(probabilities, num_samples=1)

        if next_token.item() == EOS_ID:
            break

        tokens = torch.cat((tokens, next_token), dim=1)

    return model.tokenizer.decode(tokens[0].tolist())


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = GPT(GPTConfig()).to(device)

    # Load fine-tuned chat weights if available, otherwise load base pre-trained weights
    if os.path.exists("gpt_sft_weights.pt"):
        weights_path = "gpt_sft_weights.pt"
        mode = "chat"
    elif os.path.exists("gpt_weights.pt"):
        weights_path = "gpt_weights.pt"
        mode = "complete"
    else:
        print("No trained weights found. Run 'python train.py' first!")
        return

    checkpoint = torch.load(weights_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    print(f"Loaded '{weights_path}' on {device}.")
    print("Type '/chat' or '/complete' to switch modes, or 'quit' to exit.\n")

    while True:
        user_input = input(f"[{mode}] You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit"):
            break
        if user_input == "/chat":
            mode = "chat"
            print("Switched to CHAT mode.\n")
            continue
        if user_input == "/complete":
            mode = "complete"
            print("Switched to COMPLETE mode.\n")
            continue

        if mode == "complete":
            output = generate_text(model, user_input)
            print(f"\nGPT: {output}\n")
        else:
            prompt = f"User: {user_input}\nAssistant:"
            full_output = generate_text(model, prompt)
            reply = full_output[len(prompt):].split("\nUser:")[0].strip()
            print(f"\nGPT: {reply}\n")


if __name__ == "__main__":
    main()
