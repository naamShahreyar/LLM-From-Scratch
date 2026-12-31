# LLM From Scratch

A GPT-style language model built from scratch, following Sebastian Raschka's *Build a Large Language Model (From Scratch)*.

## Architecture

| Param | Value |
|---|---|
| Parameters | ~70M |
| d_model | 768 |
| n_heads | 8 |
| n_layers | 8 |
| context_length | 512 |
| vocab_size | 8,192 |
| dropout | 0.1 |

- Pre-norm transformer blocks (LayerNorm before attention/FFN)
- GELU activation (tanh approximation)
- Causal self-attention with learned positional embeddings
- Custom BPE tokenizer trained from scratch

## Project Structure

```
config/         GPTConfig dataclass
tokenizer/      Custom BPE tokenizer
model/          Transformer architecture (attention, FFN, blocks, LLM)
data/           Dataset and dataloader
training/       Trainer, LR schedule, checkpointing, plotting
Notebooks/      Experiment notebooks (tokenizer → dataset → attention → LLM → pretraining → eval → LoRA → chat SFT → chat)
train.py        Training script
```

## Training

**Optimizer:** AdamW (weight_decay=0.1)  
**LR schedule:** Cosine decay with linear warmup  
**Gradient clipping:** max_norm=1.0  
**Mixed precision:** BF16 (A100)  
**Dataset:** [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)

### Run 1 — Baseline (T4)
| | Value |
|---|---|
| Dataset | 40k stories (~7.9M tokens) |
| Epochs | 7 |
| Batch size | 16 |
| Max LR | 3e-4 |
| Hardware | T4 GPU (Lightning AI) |
| Train loss | 2.03 |
| Val loss | 2.38 |

### Run 2 — Full dataset (A100)
| | Value |
|---|---|
| Dataset | 2.1M stories (~417M tokens) |
| Epochs | 3 |
| Batch size | 128 |
| Max LR | 3e-4 |
| Hardware | A100 80GB (Lightning AI) |
| Train loss | ~1.51 |
| Val loss | ~1.56 |

## Sample Output (Run 2, Epoch 3)

> *Once upon a time there was a brave little boy named John. He wanted to play in the garden, so he got out his little yellow rake and started to rake the leaves.*
>
> *John's mom saw him struggling and came to help him. She told him to not be so careless. "John, always try your best and don't be careless."*
>
> *John smiled and said "I will!" He kept raking the leaves and he was very happy. After a while, John felt tired. He knew it was time to go inside and put his rake away.*
>
> *John's mom was so proud of him and hugged him tightly. She was very happy that he had listened to her and followed her instructions. The end.*

## Fine-Tuning (LoRA)

Fine-tuned on [DialogSum](https://huggingface.co/datasets/knkarthick/dialogsum) (12k dialogue-summary pairs) using LoRA via the HuggingFace PEFT library.

**LoRA config:** r=16, lora_alpha=64, target modules: W_query, W_key, W_value, out_proj  
**Training:** 10 epochs, batch size 16, lr=3e-4, BF16 (A100)  
**Trainable params:** ~786k / 70M (1.12%)

### ROUGE Results (200 test samples)

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|
| Base model (no fine-tuning) | 0.098 | 0.007 | 0.072 |
| Base model + LoRA | **0.314** | **0.064** | **0.245** |
| Flan-T5 zero-shot (reference) | 0.234 | 0.072 | 0.202 |
| Flan-T5 + LoRA (reference) | 0.422 | 0.174 | 0.337 |

LoRA fine-tuning improved ROUGE-1 by **+0.22** absolute. The fine-tuned model outperforms Flan-T5 zero-shot on ROUGE-1 and ROUGE-L despite being pretrained only on TinyStories.

## Chat Fine-Tuning (Full SFT)

Full-parameter supervised fine-tuning (SFT) on [SODA](https://huggingface.co/datasets/allenai/soda) (1.19M synthetic everyday dialogues) to turn the story model into a conversational model. See [`Notebooks/09_chat_sft.ipynb`](Notebooks/09_chat_sft.ipynb).

**🤗 Model on Hugging Face:** [Shahreyar/chat-sft-70m](https://huggingface.co/Shahreyar/chat-sft-70m), with weights in safetensors, the tokenizer and loading code.

**Why SODA:** among the chat datasets tested, its vocabulary was the closest to TinyStories under our tokenizer: 1.33 tokens/word, against 1.14 for TinyStories and 2.20 for SmolTalk. Every sampled dialogue fits in the 512-token context.

### Chat format

```
User: Hi! How are you today?
Bot: I'm doing well, thank you. How about you?<|endoftext|>
User: I just got a new puppy.
Bot: Oh, that's great! What kind of puppy do you want?<|endoftext|>
```

- **Loss on Bot turns only.** User turns are context, with their labels set to `-100`.
- **`<|endoftext|>` after every Bot reply** teaches the model when to stop. Segments are tokenized separately and the EOS id is inserted directly.
- **Prompts end in `Bot:` with no trailing space**, so the reply's first token keeps its leading space (`ĠThat's`). Training and inference use exactly the same format.
- **Cleaning:** dialogues need exactly two speakers who strictly alternate. A trailing unanswered User turn is dropped, and so are dialogues longer than 512 tokens (0.4%). They're dropped rather than truncated so no EOS gets cut off.

### Training

| | Laptop (prototype) | A100 |
|---|---|---|
| GPU | GTX 1650, 4 GB | A100, 80 GB |
| Dialogues | 20k | 200k |
| Epochs | 1 | 2 |
| Precision | fp32 | bf16 autocast |
| Micro-batch | 1,536 tokens × 10 accumulation | 16,384 tokens × 1 |

The notebook chooses these settings from the GPU, so the same notebook runs unchanged on both machines. Shared settings:
- **Optimizer:** AdamW, lr 1e-4 with 5% warm-up then cosine decay to 1e-5, weight decay 0.1, betas (0.9, 0.95), gradient clipping at 1.0.
- **Batching:** about 16k tokens per optimizer step. Batches fill up to a **token budget**, with similar-length dialogues grouped together, so only about 2% of tokens are padding.
- **Loss:** weighted by token across accumulation steps, so every Bot token counts equally.

### Results

**Laptop prototype** (20k dialogues, stopped at step 70 of 255):

| Step | Val loss | Reply to "How was your day?" |
|---|---|---|
| 0 (pretrained) | 4.311 | *"I had a lot of fun today." One day, a little boy named Tim and his dog, Spot, went to the park…* |
| 25 | 2.822 | *I'm good, thank you. I just wanted to have some fun.* |
| 50 | **2.625** | *It was good. I had a great day.* |

The pretrained model answers and then continues into a TinyStories story. After 50 SFT steps it answers in turn and stops by itself. It doesn't yet keep track of the conversation, though: told *"His name is Max"*, it asks *"What's his name?"*.

**A100 run** (200k dialogues, 2 epochs, 12.8 min, 16 GB peak): best val loss **1.766**.

The same scripted conversation with the same seed, prototype against the A100 model:

| You | Laptop prototype | A100 model |
|---|---|---|
| I just got a new puppy. | What kind of puppy do you want? | What kind of puppy is it? |
| His name is Max. What should I teach him first? | Sure! What's his name? | Well, the first step is to meet Max and we have to be very careful. First, you bring him to the vet's house and give him a treatment… |
| I'm nervous about my exam tomorrow. | Don't be nervous about it, Tamiel's mom. You would do great on your exam. | Don't be nervous, you'll do fine. You're going to do great. |
| What do you like to do on weekends? | I like to cook and have fun. | I like to read, go on hikes, and spend time with my friends. |

Ten times more data fixed the obvious failures. The model now keeps track of the conversation (it uses Max's name and answers the question) and no longer calls the user by SODA character names. Some limits remain:
- **It loses track over several turns.** It later suggests naming the already-named puppy.
- **Role confusion.** It occasionally talks like a shopkeeper.
- **No world knowledge.** 70M parameters pretrained on children's stories can't learn facts or jokes from SFT alone.

### Chat with it

[`Notebooks/10_chat.ipynb`](Notebooks/10_chat.ipynb) loads the model from [Hugging Face](https://huggingface.co/Shahreyar/chat-sft-70m), or from a local `.pt` / `.safetensors` checkpoint, and gives you:
- **`ask("...")`** for quick one-off questions;
- **an interactive chat loop** that keeps the conversation history, with `reset` to start over and `quit` to stop;
- **adjustable generation settings** (temperature, top-k, reply length).

It runs on a CPU, and on a GPU if you have one.

A real conversation shows both sides of the model. It's fluent and keeps a consistent persona, but has no knowledge behind it:

> **You:** who are you?<br>
> **Bot:** I'm a writer myself.<br>
> **You:** name some books you know<br>
> **Bot:** That would be great!

## Setup

```bash
git clone https://github.com/naamShahreyar/LLM-From-Scratch.git
cd LLM-From-Scratch
pip install -r requirements.txt
wandb login
python train.py
```

## Generation

```python
from model.llm import LLM
from model.generate import text_to_token_idx, token_idx_to_text
from training.trainer import load_checkpoint
from config.gpt_config import GPTConfig
from tokenizer.bpe import BPETokenizer
import torch

tokenizer = BPETokenizer()
tokenizer.load("data/vocab.json", "data/merges.json")

model = LLM(GPTConfig())
optimizer = torch.optim.AdamW(model.parameters())
load_checkpoint("checkpoints/latest.pt", model, optimizer, torch.device("cpu"))
model.eval()

def generate(model, prompt, max_new_tokens=200, temperature=0.8, top_k=40):
    idx = text_to_token_idx(prompt, tokenizer)
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -512:]
        with torch.no_grad():
            logits = model(idx_cond)[:, -1, :] / temperature
        if top_k:
            top_vals, _ = torch.topk(logits, top_k)
            logits[logits < top_vals[:, -1:]] = float("-inf")
        idx_next = torch.multinomial(torch.softmax(logits, dim=-1), 1)
        idx = torch.cat((idx, idx_next), dim=1)
    return token_idx_to_text(idx, tokenizer)

print(generate(model, "Once upon a time"))
```
