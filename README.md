# Prompt and Parameter Co-Optimization for Large Language Models

## 🌟 Overview

This repository contains the official implementation of **MetaTuner**, proposed in the ICLR 2026 paper:

**Prompt and Parameter Co-Optimization for Large Language Models**

![MetaTuner Framework](./assets/method.png)

MetaTuner jointly optimizes two complementary components for large language models:

- **prompt optimization**, which improves task behavior through explicit natural language prompts
- **parameter optimization**, which adapts the model through trainable parameters

Instead of treating these two directions independently, MetaTuner unifies them in a single framework. Given an input query, the framework uses:

- a **shared meta encoder** to extract query-aware representations
- a **prompt decoder** to generate input-sensitive prompts
- a **parameter decoder** to generate query-conditioned parameter updates

To bridge the discrete nature of prompt generation and the continuous nature of parameter learning, MetaTuner introduces a **supervised regularization objective** that enables effective joint optimization.

## 🗂️ Repository Structure

```text
metatuner_code/
├── cosmosqa/                    # CosmosQA training, inference, and evaluation
│   ├── evaluation/
│   ├── inference.py
│   ├── joint_model.py
│   └── train.py
├── gsm8k/                       # GSM8K training, inference, and evaluation
│   ├── evaluation/
│   ├── inference.py
│   ├── joint_model.py
│   └── train.py
├── hotpotqa/                    # HotpotQA training, inference, and evaluation
│   ├── evaluation/
│   ├── inference.py
│   ├── joint_model.py
│   └── train.py
├── math/                        # MATH training, inference, and evaluation
│   ├── evaluation/
│   ├── inference.py
│   ├── joint_model.py
│   └── train.py
├── ds_config_z0.json            # DeepSpeed ZeRO configuration
├── inference_model.py           # Utilities for local / LoRA / API-based inference
├── utils.py                     # JSONL read/write helpers
├── MetaTuner_ICLR26_camera_ready.pdf
└── README.md
```

## 🧩 Main Components

### 🔹 Joint MetaTuner Model

Each task directory contains a `joint_model.py` that implements the core MetaTuner architecture. The design combines:

- a prompt generation model
- a task solving model
- a shared meta representation for both modules
- hypernetwork-style conditioning for parameter adaptation

### 🔸 Training Pipeline

Each benchmark provides a dedicated `train.py` entrypoint. The training objective combines:

- standard language modeling loss for the answer generation model
- reward-guided cross-entropy for prompt generation
- weighted joint optimization through `combine_param1` and `combine_param2`

### 🔹 Inference and Evaluation

Each benchmark also includes:

- `inference.py` for MetaTuner inference
- `evaluation/run_eval.py` for standalone evaluation pipelines
- task-specific metrics under `evaluation/metrics.py`

## ⚡ Quick Start

### 1. Download Data

The processed data used in our experiments can be downloaded from: [Google Drive](https://drive.google.com/file/d/1VslAwhiOS9YJBdZ9gsJtdOPr6pdSWLzo/view?usp=drive_link)

### 2. Train MetaTuner

Run training from the repository root:

```bash
cd /path/to/metatuner_code/${DATASET}
python train.py \
  --model1_path "path_to_initial_prompt_generator" \
  --model2_path "path_to_initial_actor_model" \
  --tokenizer_path "path_to_initial_tokenizer" \
  --train_data_path "path_to_data/${DATASET}/train_rewrite.jsonl" \
  --deepspeed_config "../ds_config_z0.json" \
  --base_model_path "./adapters" \
  --model_name "metatuner_${DATASET}"
```

### 3. Run Inference

```bash
cd /path/to/metatuner_code/${DATASET}
python inference.py \
  --test_data_path "path_to_data/${DATASET}/test_rewrite.jsonl" \
  --base_output_path "path_to_outputs/${DATASET}/results" \
  --base_model_path "./adapters" \
  --model_name "metatuner_${DATASET}"
```


## 📄 Citation

If you find this work useful, please cite:

```bibtex
@misc{bo2026promptparametercooptimizationlarge,
      title={Prompt and Parameter Co-Optimization for Large Language Models},
      author={Xiaohe Bo and Rui Li and Zexu Sun and Quanyu Dai and Zeyu Zhang and Zihang Tian and Xu Chen and Zhenhua Dong},
      year={2026},
      eprint={2509.24245},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2509.24245},
}
```
