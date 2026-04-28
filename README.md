#  Fine-Tuning DeepSeek R1 for Medical Question Answering

A Google Colab notebook for fine-tuning **DeepSeek-R1-Distill-Llama-8B** on a medical reasoning dataset using **Unsloth** and **LoRA (Low-Rank Adaptation)**. The fine-tuned model performs chain-of-thought reasoning to answer complex clinical questions accurately.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Requirements](#requirements)
- [Setup](#setup)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Training Configuration](#training-configuration)
- [Usage](#usage)
- [Experiment Tracking](#experiment-tracking)
- [Project Structure](#project-structure)

---

## Overview

This project fine-tunes the **DeepSeek-R1-Distill-Llama-8B** model — a distilled variant of DeepSeek's reasoning model — to specialise in medical question answering. It uses the **Unsloth** library for memory-efficient training and **LoRA** for parameter-efficient fine-tuning, making it feasible to train on a single GPU (e.g., Google Colab T4/A100).

Before and after fine-tuning, the model is evaluated on real clinical scenarios requiring multi-step reasoning (e.g., diagnosing based on patient history, lab results, and symptoms).

---

## Features

-  **Fast fine-tuning** with [Unsloth](https://github.com/unslothai/unsloth) (2x speed improvement, ~60% less VRAM)
-  **Parameter-efficient** training via LoRA — only a fraction of model weights are updated
-  **Medical domain specialisation** using a curated chain-of-thought SFT dataset
-  **Experiment tracking** integrated with [Weights & Biases](https://wandb.ai)
-  **HuggingFace Hub** integration for model and dataset access
-  **Before/after inference comparison** to evaluate fine-tuning impact

---

## Requirements

- Python 3.10+
- Google Colab (recommended — GPU runtime required)
- HuggingFace account and API token
- Weights & Biases account and API key

### Key Libraries

| Library | Purpose |
|---|---|
| `unsloth` | Memory-efficient fine-tuning framework |
| `transformers` | Model loading and training utilities |
| `trl` | SFT (Supervised Fine-Tuning) Trainer |
| `peft` | LoRA / parameter-efficient fine-tuning |
| `datasets` | Loading and processing HuggingFace datasets |
| `accelerate` | Distributed training support |
| `wandb` | Experiment tracking and logging |
| `torch` | PyTorch backend |

---

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
```

### 2. Open the notebook in Google Colab

Upload `Fine_tuning_DeepSeek.ipynb` to Google Colab, or open it directly via the GitHub link.

>  Make sure to select a **GPU runtime** (Runtime → Change runtime type → T4 GPU or A100).

### 3. Install dependencies

The notebook installs all required packages automatically:

```python
!pip install modelscope
!pip install -qqq unsloth[colab_new]@git+https://github.com/unslothai/unsloth.git
```

### 4. Configure API Keys

In Google Colab, add your secrets ( icon in the left sidebar):

| Secret Name | Value |
|---|---|
| `HF_TOKEN` | Your HuggingFace API token |
| `WANDB` | Your Weights & Biases API key |

---

## Dataset

**[FreedomIntelligence/medical-o1-reasoning-SFT](https://huggingface.co/datasets/FreedomIntelligence/medical-o1-reasoning-SFT)** (English split)

This dataset contains medical questions paired with:
- `Question` — Clinical question or patient scenario
- `Complex_CoT` — Step-by-step chain-of-thought reasoning
- `Response` — Final answer

The prompt template used for training:

```
Below is an instruction that describes a task, paired with an input that provides further context.
Write a response that appropriately completes the request.
Before answering, think carefully about the question and create a step-by-step chain of thoughts to ensure a logical and accurate response.

### Instruction:
You are a medical expert with advanced knowledge in clinical reasoning, and treatment planning.
Please answer the following medical question.

### Question:
{question}

### Response:
<think>
{chain_of_thought}
</think>
{answer}
```

---

## Model Architecture

- **Base Model:** `unsloth/DeepSeek-R1-Distill-Llama-8B`
- **Quantisation:** 4-bit (`load_in_4bit=True`) for reduced memory usage
- **Max Sequence Length:** 2048 tokens
- **Fine-tuning Method:** LoRA (Low-Rank Adaptation)

### LoRA Configuration

| Parameter | Value |
|---|---|
| Rank (`r`) | 16 |
| Alpha (`lora_alpha`) | 16 |
| Dropout | 0 |
| Bias | none |
| Target Modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Gradient Checkpointing | `unsloth` (memory-optimised) |

---

## Training Configuration

| Parameter | Value |
|---|---|
| Batch size per device | 2 |
| Gradient accumulation steps | 4 |
| Effective batch size | 8 |
| Warmup steps | 5 |
| Max steps | 60 |
| Learning rate | 2e-4 |
| LR scheduler | Linear |
| Optimiser | `adamw_8bit` |
| Weight decay | 0.01 |
| Precision | bf16 (if supported), else fp16 |
| Output directory | `outputs/` |

---

## Usage

### Running inference before fine-tuning

```python
FastLanguageModel.for_inference(model)
inputs = tokenizer([prompt_style.format(question, "")], return_tensors="pt").to("cuda")
outputs = model.generate(input_ids=inputs.input_ids,
                         attention_mask=inputs.attention_mask,
                         max_new_tokens=1200,
                         use_cache=False)
print(tokenizer.batch_decode(outputs)[0])
```

### Running inference after fine-tuning

```python
FastLanguageModel.for_inference(model_lora)
inputs = tokenizer([prompt_style.format(question, "")], return_tensors="pt").to("cuda")
outputs = model_lora.generate(input_ids=inputs.input_ids,
                               attention_mask=inputs.attention_mask,
                               max_new_tokens=1200)
print(tokenizer.batch_decode(outputs)[0])
```

### Example clinical question

```
A 61-year-old woman with a long history of involuntary urine loss during activities like
coughing or sneezing but no leakage at night undergoes a gynaecological exam and Q-tip test.
Based on these findings, what would cystometry most likely reveal about her residual volume
and detrusor contractions?
```

---

## Experiment Tracking

Training metrics are logged to **Weights & Biases** under the project `DeepSeek-Finetune`.

Logged metrics include:
- Training loss per step
- Learning rate schedule
- Gradient norms

To view your runs: [https://wandb.ai](https://wandb.ai) → Project: `DeepSeek-Finetune`

---

## Project Structure

```
├── Fine_tuning_DeepSeek.ipynb   # Main fine-tuning notebook
├── README.md                    # Project documentation
└── outputs/                     # Saved model checkpoints (generated at runtime)
```

---

## Acknowledgements

- [Unsloth](https://github.com/unslothai/unsloth) — for the efficient fine-tuning framework
- [DeepSeek AI](https://github.com/deepseek-ai) — for the base model
- [FreedomIntelligence](https://huggingface.co/FreedomIntelligence) — for the medical reasoning dataset
- [HuggingFace](https://huggingface.co) — for model hosting and the `transformers` / `trl` ecosystem
