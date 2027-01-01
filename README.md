# A small GPT from scratch

This repo documents my code and learning journey on how a generative AI works at its foundational level. here my goal is to create a small generative transformer model from scratch and train it on a dataset of small stories and check how good is it in english writing. 

So my plan is to create one component at a time after learning about it deeply, implementing it step by step, and write some short summary about the component and what it does in simple words.

---

## Targeted Architecture

The model is a **decoder-only autoregressive Transformer** similar to GPT-2, we will follow this architecture as baseline.

### Architecture Diagram

<p align="center">
  <img src="assets/selected%20architecture.png" alt="Targeted Architecture Diagram" width="600" />
</p>

---

## Target Hyperparameters

These hyperparameters are specified in [`src/config.py`]:

| Hyperparameter | Value | Description |
| :--- | :--- | :--- |
| **`vocab_size`** | `50,257` | vocabulary size as we may try `tiktoken` |
| **`block_size`** | `256` | maximum context length |
| **`d_model`** | `384` | hidden representation dimension for each token |
| **`n_layer`** | `6` | number of transformer blocks |
| **`n_head`** | `6` | number of causal attention heads (64 per head (384/6)) |
| **`mlp_ratio`** | `4` | expansion factor for Feed-Forward network  |
| **`dropout`** | `0.1` | regularization dropout rate |
| **`bias`** | `True` | include learnable additive bias terms in Linear and LayerNorm layers |
| **`weight_tying`** | `True` | LM head projects using the transpose of the input embedding weights |

---

## Parameter Breakdown

With d_model = 384, vocab_size = 50,257, context = 256, and 6 layers:

* **Input Embeddings:**
  * Token Embedding: 50,257 * 384 = 19.30M
  * Position Embedding: 256 * 384 = 0.10M
  * Subtotal: ~19.40M
* **Transformer Layers (6 blocks):**
  * Multi-Head Attention: 6 * ~0.59M = ~3.55M
  * Feed-Forward Network: 6 * ~1.18M = ~7.09M
  * LayerNorms: 6 * ~0.002M = ~0.01M
  * Subtotal: ~10.65M
* **Final LayerNorm:** 2 * 384 = 768 parameters
* **Output LM Head:** Tied with input embedding (0 extra weights)
* **Total Parameters:** **~30.04M parameters**

---

## Components & Learning Notes

### 1. Byte Pair Encoding (BPE) Tokenizer

#### What it does:
Computers cannot understand words or letters directly. The tokenizer is the translator that turns human sentences into a list of integer IDs (for example, `"Once upon a time"` becomes `[7454, 2402, 257, 640]`). Though i have writen short note on the code file. so basically a tokenizer is just a function that map words or subwords to integer IDs and vice versa. so when we give it a string of text, it returns a list of integers and when we give it a list of integers, it returns a string of text. becuase giving raw text to the model or giving the numaric representations of words wont be efficient becuase model need to relate the letters and punctuation with each other and make some sense out of it for a language model to work better.  

#### How it works:
1. **Regex Word Splitting (`GPT2_SPLIT_PATTERN`):**
   Before tokenizing, it separates words from spaces, commas, question marks, numbers, and contractions (like `'s`, `'t`). This keeps words and punctuation clean so they don't glue together into messy tokens like `"dog."` or `"cat,"`.
2. **The BPE Engine (`_bpe`):**
   The main engine takes 1-by-1 characters of a word and checks if pairs are present in the vocabulary. While checking pairs, it always chooses the pair with the **lowest rank (priority number)**. It merges them and repeats the check until no more merges are possible, finally returning the token IDs. if we take word "cat" as an example, suppose it has never seen the word "cat" and the pairs it has seen are ["c", "a"], ["a", "t"], ["c", "a", "t"]. and let's assume that the pair ["c", "a"] has the lowest rank. so it will merge "c" and "a" and return ["ca", "t"]. and if the pair ["ca", "t"] has the lowest rank then it will merge "ca" and "t" and return ["cat"]. so in this way we can merge the pairs of tokens and make them in single token.   
3. **The Encoder (`encode`):**
   First splits text around the special `<|endoftext|>` token, splits normal text into words using the regex pattern, calls the `_bpe` function on each word, and returns the full list of token IDs.
4. **The Decoder (`decode`):**
   Takes the integer IDs, looks up their raw byte pieces in the reverse dictionary, glues them together, and reconstructs the original English text.

---

### 2. Embedding Layer (Token & Position Embeddings)

#### What it does:
So embedding is basically simply creating a higher dimensional tensor and assigning them to each token. so it means we have 50k tokens in vocabulary and each token has now single value (an integer ID). but instead of that single value now we give so many values (in our case 384 values) for each token. because a single number cannot describe the meaning of a word to a computer and larger numbers don't mean "greater" words. initially it's just random values (384 values for each token) and when we train the model on collection of sentences the model itself will adjust and give meaningful values to each token based on how words are used together. and position embedding is needed because Transformers look at all words in a sentence at the exact same time in parallel, so they don't naturally know what word comes first or last. so when we give sentences for training it also checks what is the position of the token (position 0, position 1, position 2...) and according to that it learns the position embeddings. and finally we simply add the token meaning numbers and position numbers together so each token knows what it is and where it is in the sentence.
 
#### How it works:
1. **Raw Token Embedding Table (`self.wte`):**
   A raw 2D spreadsheet matrix of 50,257 rows and 384 columns. When token IDs come in (for example `[20037, 4124, 9246]`), it slices the matrix directly by rows (`self.wte[idx]`) to pull out the 384 numbers for each token.
2. **Raw Position Embedding Table (`self.wpe`):**
   A raw 2D matrix of 256 rows and 384 columns. It generates position numbers (`[0, 1, 2...]`) for the sentence and slices the matrix (`self.wpe[positions]`) to pull out the 384 numbers for each position slot. Because without this the model will not be able to know the difference between "Cat fired the missile" and "Missile fired the cat" because both sentences have same tokens but in different order and without position embedding the model will not be able to know the difference between them.  
3. **Combining them (`tok_emb + pos_emb`):**
   Simply adds the token meaning vector and position vector element-by-element so the output tensor has shape `[Batch_Size, Sequence_Length, 384]`.
4. **Manual Dropout:**
   During training, it randomly turns 10% of the numbers into zero so the model doesn't over-rely on any single number. this is used to prevent overfitting.

---

### 3. Layer Normalization (Pre-LN)

#### What it does:
In simple words, Layer Normalization acts like a volume equalizer or stabilizer for numbers. When tokens (each having 384 numbers) pass through multiple layers of matrix additions and multiplications, numbers can easily become too wild, either exploding into huge numbers (thousands) or shrinking down into tiny decimals near zero. If numbers explode, training crashes instantly with `NaN` (Not a Number) loss. If they shrink too much, gradients vanish and the model stops learning completely. Layer Normalization prevents this: for each individual token, it calculates the average (mean) and spread (variance), and rescales those 384 numbers so their average becomes 0 and their spread becomes 1. This keeps the numbers in a healthy, stable range across all 6 Transformer blocks without blowing up.

#### How it works:
1. **The Math Equation:**
   It directly implements the formula: `y = gamma * ((x - mean) / sqrt(var + eps)) + beta`
   - `mean`: The average of the 384 numbers for that token.
   - `var`: The variance (how widely the numbers are spread out from the average).
   - `eps` (`1e-5`): A tiny safety number added to the bottom so we never accidentally divide by zero.
2. **Standardization `(x - mean) / sqrt(...)`:**
   Subtracting the mean centers all numbers around 0. Dividing by the standard deviation squashes their spread to 1.
3. **Learnable Scale & Shift (`gamma` and `beta`):**
   Initially, `gamma` starts at 1.0 and `beta` starts at 0.0. In the beginning, LayerNorm does pure standardization. But as training goes on, the model learns the optimal values for `gamma` and `beta`, allowing it to stretch or shift values if it discovers that some features need to be stronger or quieter.

---

### 4. Causal Multi-Head Self-Attention

#### What it does:
Until now, our tokens have embeddings (meaning and position) and are stabilized by LayerNorm, but they are completely deaf and blind to each other. For example, if the word is "bank", it has no way of knowing whether the sentence is about a money bank or a river bank. Or in a sentence like "The dog saw the ball and chased it", the word "it" has no idea that it refers to the "ball". Self-Attention is the communication bridge where words can look at each other, share information, and update their representations based on context. And it is called "Causal" because GPT generates text one word at a time from left to right, so words are only allowed to look back at past words and looking into future words is strictly blocked so the model cannot cheat.

#### How it works:
1. **Query, Key, and Value (Q, K, V):**
   Each token uses its 384 numbers to create three new vectors using learnable linear projection matrices:
   - **Query (Q):** What the word is looking for (for example, the word "it" asks: *"What object was mentioned earlier?"*).
   - **Key (K):** What the word offers (the word "ball" says: *"I am a round physical toy"*).
   - **Value (V):** The actual information and meaning the word shares if there is a match.
2. **Matching (Dot Product):**
   We do a dot product between each token's Query and every past token's Key (`q @ k.transpose(-2, -1)`). If two words are strongly related, their dot product produces a high positive score. We divide this score by `sqrt(64) = 8` to keep the scores from exploding, which prevents the Softmax function from saturating and freezing gradients.
3. **Causal Mask:**
   We apply a lower-triangular mask where all future positions are set to `-inf` (negative infinity).
4. **Softmax (Attention Percentages):**
   Softmax converts the raw scores into clean percentages that add up to 1.0 (100%) for each word. The `-inf` values automatically become `0.00%`, completely hiding all future words.
5. **Blending Values:**
   We multiply the attention percentages by each word's Value vector (`weights @ v`). If the word "it" gives 85% of its attention to "ball", it absorbs 85% of the information about "ball". Now "it" understands what object it represents.
6. **Why Multi-Head (6 Heads):**
   Instead of doing this conversation once across all 384 numbers, we split the 384 numbers into 6 parallel heads of 64 numbers each (384 / 6 = 64). This lets the model focus on multiple relationships at the exact same time (for example, Head 1 tracks who did the action, Head 2 tracks pronouns, Head 3 tracks adjectives). At the end, we glue the 6 heads back together into one 384-dimensional vector and pass it through a final output linear projection (`self.out_proj`).

---

### 5. Feed-Forward Network (MLP)

#### What it does:
If Attention is the group meeting where words talk to each other, the Feed-Forward Network (MLP) is where each word goes back to its own desk and thinks alone. Inside the MLP, words never look at other words. It processes every token independently, acting like a memory bank where the model stores facts and patterns. Actually, most of the Transformer block's parameters (~7.09M out of ~10.65M) live inside the MLP layers.

#### How it works:
1. **Expand 4x (`384 -> 1536`):**
   384 numbers is a tight space to compute complex logic. The first linear layer stretches each token 4x wider to 1,536 numbers (`mlp_ratio = 4`), giving the model a big workbench of 1,536 concept neurons so patterns don't collide.
2. **Raw GELU Activation:**
   Two linear layers in a row without an activation function just collapse into one flat linear layer. So we pass the 1,536 numbers through **GELU** (a smooth upgrade over ReLU). Unlike ReLU which hits a hard zero for negative numbers and can cause dead neurons, GELU curves smoothly around zero so gradients stay alive.
3. **Compress Back (`1536 -> 384`) & Dropout:**
   The second linear layer packs the 1,536 neuron outputs back down to 384 dimensions so it fits right back onto our main residual highway, followed by 10% dropout during training.

---

### 6. Final LayerNorm, Linear Head & Softmax

#### What it does:
After all 6 Transformer blocks finish running, each token is still just a list of 384 numbers. We cannot read those numbers as English yet. This final stage turns those 384 numbers into a score for every word in our 50,257-word vocabulary, then converts the scores into probabilities so the model can pick the next token.

#### How it works:
1. **Final Layer Normalization (`final_layer_norm`):**
   Across all 6 blocks, we keep adding outputs back onto the main residual stream without normalizing the main stream itself, so the numbers can drift out of range. One last `LayerNorm` brings those 384 numbers back to a stable scale before the final linear layer.
2. **Final Linear Layer (`384 -> 50,257`) & Weight Tying:**
   This layer multiplies the 384 numbers by a `[50257, 384]` matrix to get 50,257 raw scores (called logits), one for each token in the vocabulary. Instead of creating a separate 19.3M-parameter matrix, we reuse the input token embedding table (`self.final_linear.weight = self.embedding.wte`). Sharing this matrix is called weight tying and keeps the model at around 30.04M parameters instead of 49.3M.
3. **Taking the Last Position (`logits[:, -1, :]`):**
   The linear layer produces scores for every position in the prompt, but to predict the next token we only need the scores from the last position (`-1`).
4. **Softmax & Sampling:**
   Raw logits can be negative or large, so `torch.softmax` converts all 50,257 scores into probabilities between 0 and 1 that add up to 1.0. Then `torch.multinomial` picks one token ID based on those probabilities, where higher probability words are more likely to be picked.

---

### 7. The Complete GPT Pipeline (All Layers Together)

#### What it does:
This puts every piece from `src/` together into one full model (`transformer.py` and `gpt.py`). Inside `TransformerBlock`, Attention and MLP are connected with residual additions (`x = x + ...`). Then `GPT` stacks 6 of these blocks one after another, so the output of block 1 goes into block 2, block 2 goes into block 3, and so on, between the embedding layer at the start and the final LayerNorm, Linear, and Softmax at the end.

#### How it works:
1. **Inside One Transformer Block (`transformer.py`):**
   Each block does two steps with residual connections:
   - `x = x + self.attn(self.ln_1(x))`
   - `x = x + self.mlp(self.ln_2(x))`
   Adding the original `x` back keeps earlier information intact and helps gradients flow cleanly through deep layers during training.
2. **Stacking 6 Blocks (`gpt.py`):**
   `nn.ModuleList` holds 6 separate `TransformerBlock` instances, each with its own weights. The tensor keeps the same shape `[Batch, Seq_Len, 384]` as it passes through all 6 blocks in sequence.
3. **Generation Loop (Text In -> Text Out):**
   ```
   Input Prompt
     -> Tokenization (text to token IDs)
     -> Embedding + Position Embedding          [1, T, 384]
     -> Transformer Block 1 -> 2 -> ... -> 6    [1, T, 384]
     -> Final LayerNorm                         [1, T, 384]
     -> Final Linear Head (logits)              [1, T, 50257]
     -> Last Token + Softmax (probabilities)    [1, 50257]
     -> Pick Next Token & Append to Sequence
     -> Repeat until done -> Detokenize back to text
   ```
   GPT generates one token at a time. After picking a new token, it appends it to the end of the sequence (keeping only the last 256 tokens if the sequence gets longer than `block_size`) and runs the whole sequence through the model again until it reaches `max_new_tokens`.

---

### 8. Pre-Training (`train.py`)

#### What it does:
Before training, all 30.04M weights in the model (token and position embeddings, attention Q/K/V and output layers, MLP layers, and LayerNorm parameters) are random numbers, so the model only prints random words. Pre-training teaches the model English by having it predict the next token on real text over and over. After each batch, we measure how wrong the predictions were (loss), calculate how each weight affected that error (backpropagation), and update all 30.04M weights with AdamW. When training finishes, we save the trained weights to `gpt_weights.pt`.

#### How it works:
1. **Preparing the Data (`data/pretrain_train.bin`):**
   We took four clean English datasets (TinyStories V2, FineWeb-Edu, Cosmopedia v2, and Simple English Wikipedia, totaling about 792M tokens) and tokenized all of them ahead of time into a single binary file of `uint16` token IDs. This way, training can slice random chunks immediately instead of re-tokenizing raw text every step.
2. **Making Input and Target Batches (`get_batch`):**
   In each step, we pick 16 random chunks of 256 tokens from the dataset. To get the targets, we take the same chunk shifted one token to the right:
   - `inputs`:  `["The", "dog", "chased", "the"]`
   - `targets`: `["dog", "chased", "the", "ball"]`
   When the model sees `"The"`, the expected next token is `"dog"`. When it sees `"The dog"`, the expected next token is `"chased"`. Because causal attention hides future tokens, every position in the 256-token window is trained at the same time.
3. **Forward Pass and Loss (`F.cross_entropy`):**
   The batch of `inputs` runs through the whole model (Embeddings, all 6 Transformer blocks, Final LayerNorm, and Final Linear) to output 50,257 raw scores for every token position. `F.cross_entropy` compares those scores against the real `targets` and returns one error number called loss. With random weights, loss starts around `10.8` and drops as the model gets better at predicting the right next words.
4. **Updating All Weights (`loss.backward()` and `AdamW`):**
   - `optimizer.zero_grad()` clears gradients from the previous step.
   - `loss.backward()` runs backpropagation from the loss all the way back to the embeddings, computing gradients for every trainable weight in the model (embeddings, attention Q/K/V/out projections, MLP layers, and LayerNorm).
   - `clip_grad_norm_(..., 1.0)` caps large gradient spikes so training stays stable.
   - `optimizer.step()` updates all 30.04M weights using those gradients.
5. **Training Run Result:**
   Training for 10,000 steps (about 163.8M tokens seen) in `bfloat16` on an RTX 3070 brought the training loss down from `10.88` to `2.31` (validation loss `2.71`), with the final weights saved to `gpt_weights.pt`.





