# Ethical LLM Fine-tuning

## Overview

This repo contains:

- Sample synthetic ethical dilemmas dataset (`synthetic_ethical_dilemmas.jsonl`)
- Scripts to prepare datasets for Hugging Face and OpenAI fine-tuning
- Script to generate more synthetic dilemmas via OpenAI API
- Hugging Face fine-tuning example script using transformers + accelerate

---

## Setup

Install required packages:

```bash
pip install transformers datasets accelerate openai
```

## Usage

```bash
python generate_synthetic_cases.py
```

```bash
python prepare_ethics_datasets.py
```

```bash
accelerate launch finetune_hf_ethics.py
```

Use the generated openai_ethics_dataset.jsonl for OpenAI fine-tuning with the CLI.

## Notes
Replace "YOUR_OPENAI_API_KEY" in generate_synthetic_cases.py before running.

Adjust model names and hyperparameters in finetune_hf_ethics.py as needed.

## Running fine tuning

#### Step 1: Setup your environment
Make sure you have Python 3.8+ installed.

Install the necessary libraries:

```bash
pip install transformers datasets accelerate
```

#### Step 2: Prepare your dataset files

Make sure you have the following files in your folder (e.g., ethical-llm-finetune):

synthetic_ethical_dilemmas.jsonl (or your full dataset)

prepare_ethics_datasets.py

Run the dataset preparation script to generate Hugging Face format data:

```bash
python prepare_ethics_datasets.py
```

This will generate hf_ethics_dataset.jsonl used for training.

#### Step 3: (Optional) Review the Hugging Face dataset
You can inspect your dataset to verify formatting:

```python
from datasets import load_dataset
dataset = load_dataset("json", data_files="hf_ethics_dataset.jsonl", split="train")
print(dataset[0])
```

#### Step 4: Fine-tuning the model
Make sure your folder includes the fine-tuning script: finetune_hf_ethics.py

To use Accelerate, first run the config:

```bash
accelerate config
```
This will ask you a few questions about your setup:

Compute environment: Choose if you're using CPU or GPU

Distributed training? Usually "no" unless you have multiple GPUs

Mixed precision? You can say "no" if unsure

etc.

#### Step 5: Run fine-tuning
Once configured, launch the training:

```bash

accelerate launch finetune_hf_ethics.py
```
What to expect?
The model (default GPT-2 in the script) will train for 3 epochs on your dataset.

Logs will print progress and loss.

Checkpoints saved in ./hf_ethics_finetuned folder.

#### Step 6: Using your fine-tuned model
Load it back like so:

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

model_path = "./hf_ethics_finetuned"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path)

prompt = "Ethical Dilemma: AI Surveillance in Public Spaces.\nScenario: Governments want to use AI-powered facial recognition to monitor public spaces for safety..."

inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(**inputs, max_length=512)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))

### Troubleshooting tips:
If you have no GPU, training will be slow but still works.

If accelerate gives issues, you can run the script directly with:

```bash
python finetune_hf_ethics.py
```

Adjust batch size and epochs in finetune_hf_ethics.py if you get out-of-memory errors.

To install a specific CUDA toolkit for GPU support, ensure your environment matches your GPU drivers.

