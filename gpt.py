"""
Simple GPT Model following the exact architecture in assets/selected architecture.png:

Input Text
  -> Tokenization
  -> Embedding + Position Embedding
  -> Transformer Block (N = 6 times)
  -> Final Layer Normalization
  -> Final Linear Layer
  -> Softmax
  -> Output Text
"""

import torch
import torch.nn as nn

from src.config import GPTConfig
from src.tokenizer import GPT2Tokenizer
from src.embedding import GPTEmbedding
from src.layernorm import LayerNorm
from transformer import TransformerBlock


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        # 1. Tokenization
        self.tokenizer = GPT2Tokenizer()

        # 2. Embedding + Position Embedding
        self.embedding = GPTEmbedding(config)

        # 3. Transformer Block (repeated N = 6 times)
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.n_layer)
        ])

        # 4. Final Layer Normalization
        self.final_layer_norm = LayerNorm(config.d_model)

        # 5. Final Linear Layer (384 -> 50,257 vocabulary scores)
        self.final_linear = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Weight Tying: share the same weight matrix as input token embeddings
        self.final_linear.weight = self.embedding.wte

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # Embedding + Position Embedding -> shape: [batch, seq_len, 384]
        x = self.embedding(token_ids)

        # Pass sequentially through all N Transformer Blocks -> shape: [batch, seq_len, 384]
        for block in self.transformer_blocks:
            x = block(x)

        # Final Layer Normalization -> shape: [batch, seq_len, 384]
        x = self.final_layer_norm(x)

        # Final Linear Layer (raw scores / logits) -> shape: [batch, seq_len, 50257]
        logits = self.final_linear(x)
        return logits

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = 20) -> str:
        self.eval()

        # Step 1: Tokenization (text -> list of token IDs)
        token_ids = self.tokenizer.encode(prompt)
        tokens = torch.tensor([token_ids], dtype=torch.long)  # shape: [1, seq_len]

        # Step 2: Predict one new token at a time
        for _ in range(max_new_tokens):
            # Keep only the last 256 tokens if sequence gets longer than block_size
            context_tokens = tokens[:, -self.config.block_size:]

            # Run Embedding -> 6 Transformer Blocks -> Final LayerNorm -> Final Linear
            logits = self.forward(context_tokens)

            # Take only the scores for the very last token -> shape: [1, 50257]
            last_token_logits = logits[:, -1, :]

            # Softmax: turn raw scores into probabilities (0 to 1, summing to 1)
            probabilities = torch.softmax(last_token_logits, dim=-1)

            # Pick the next token based on those probabilities
            next_token = torch.multinomial(probabilities, num_samples=1)

            # Add the new token to our sequence
            tokens = torch.cat((tokens, next_token), dim=1)

        # Step 3: Detokenize (token IDs -> text)
        return self.tokenizer.decode(tokens[0].tolist())


if __name__ == "__main__":
    config = GPTConfig()
    model = GPT(config)

    prompt = "Once upon a time"
    output = model.generate(prompt, max_new_tokens=15)

    print("Prompt:", prompt)
    print("Output (untrained random weights):", output)
