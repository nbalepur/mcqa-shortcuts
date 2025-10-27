# MCQA Shortcuts: Using LLMs to Answer MCQs without the Question

This repository is the official implementation of "**Test-Time Reasoners Are Strategic Multiple-Choice Test-Takers**"

**Authors:** Nishant Balepur, Atrey Desai, Rachel Rudinger

> **Abstract**: Large language models (LLMs) now give reasoning before answering, excelling in tasks like multiple-choice question answering (MCQA). Yet, a concern is that LLMs do not solve MCQs as intended, as work finds LLMs sans reasoning succeed in MCQA without using the question, i.e., choices-only. Such partial-input success is often deemed problematic, but reasoning traces could reveal if these strategies are truly shallow in choices-only settings. To study these strategies, reasoning LLMs solve MCQs in full and choices-only inputs; test-time reasoning often boosts accuracy on full and in choices-only half the time. While possibly due to shallow shortcuts, choices-only success is barely affected by the length of reasoning traces, and after finding traces pass faithfulness tests, we show they use less problematic strategies like inferring missing questions. In all, we challenge claims that partial-input success is always a flaw, so we discuss how reasoning traces could separate problematic data from less problematic reasoning.

This repository has tools for training, evaluating, and analyzing reasoning LLMs with test-time compute on MCQA benchmarks, with and without the question.

## 📋 Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [Parameter Reference](#parameter-reference)
- [Usage Examples](#usage-examples)
- [Analysis Tools](#analysis-tools)
- [Project Structure](#project-structure)
- [Citation](#citation)

## Installation

### Prerequisites
- Python >= 3.11
- [uv](https://github.com/astral-sh/uv) package manager

### Setup

```bash
# Clone the repository
git clone <repository-url>
cd mcqa-cheating

# Install dependencies using uv
uv pip install -e .
```

## Environment Variables

Fill in the `.env` file with the API tokens you need

## Quick Start

### 1. Run Inference

Run a model on MCQA datasets:

```bash
bash sample_scripts/run.sh
```

### 2. Train Models

Fine-tune models with LoRA and evaluate:

```bash
bash sample_scripts/train.sh
```

### 3. Analyze Results

Generate accuracy and reasoning length plots:

```bash
bash sample_scripts/accuracy.sh
bash sample_scripts/reasoning.sh
```

## Parameter Reference

### Main Experiment Parameters

| Parameter | Type | Options | Description |
|-----------|------|---------|-------------|
| `run_name` | string | any | Identifier for the experimental run |
| `models` | array | e.g., `"openai/gpt-5-mini"`, `"meta-llama/Llama-3-8B"` | List of model identifiers to evaluate |
| `datasets` | array | `"MMLU"`, `"ARC"`, `"Super_GPQA"` | MCQA benchmark datasets to test on |
| `generation_strategies` | array | `"prompt"`, `"train"` | Method for generating model responses |
| `experiments` | array | `"full"`, `"partial"` | Experiment type controlling information availability |
| `reasoning_types` | array | `"with_reasoning"`, `"no_reasoning"` | Whether to enable chain-of-thought reasoning |

#### Experiment Types Explained

- **`full`**: Model receives complete question and all answer choices
- **`partial`**: Model receives only answer choices (tests choices-only accuracy)

#### Generation Strategies

- **`prompt`**: Zero-shot Prompting without fine-tuning
- **`sft`**: Supervised Fine-Tuning with LoRA
- **`grpo`**: Group Relative Policy Optimization with LoRA

#### Reasoning Types

- **`with_reasoning`**: Model generates step-by-step reasoning before answering
- **`no_reasoning`**: Model directly predicts the answer

### Dataset Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `dataset_name` | string | `"nbalepur/cheating-reasoners-mcqa-large"` | HuggingFace dataset identifier |
| `train_split` | string | `"train"` | Training split name |
| `val_split` | string | `"val"` | Validation split name |
| `test_split` | string | `"test"` | Test split name |

### Directory Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `prompt_dir` | string | `"prompts/"` | Directory containing prompt templates |
| `res_dir` | string | `"results/"` | Directory for saving experimental results |
| `model_save_dir` | string | user-defined | Directory for saving trained model checkpoints |
| `cache_dir` | string | user-defined | HuggingFace cache directory |

### HuggingFace & Training Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `device_map` | string | `"auto"` | Device allocation strategy for model loading |
| `HF_HOME` | env var | user-defined | HuggingFace home directory |
| `HF_DATASETS_CACHE` | env var | user-defined | HuggingFace datasets cache location |

### Command Line Arguments (Python Scripts)

When running the Python scripts directly, use these arguments:

| Argument | Required | Type | Description |
|----------|----------|------|-------------|
| `--run_name` | Yes | string | Identifier for the run |
| `--model_name` | Yes | string | Model identifier (e.g., `"openai/gpt-5-mini"`) |
| `--generation_strategy` | Yes | string | `"prompt"` or `"train"` |
| `--dataset_name` | Yes | string | HuggingFace dataset path |
| `--dataset_type` | Yes | string | Dataset benchmark name |
| `--train_split` | Yes | string | Training data split |
| `--val_split` | Yes | string | Validation data split |
| `--test_split` | Yes | string | Test data split |
| `--device_map` | Yes | string | Device allocation strategy |
| `--prompt_type` | Yes | string | `"full"` or `"partial"` |
| `--reasoning` | Yes | string | `"with_reasoning"` or `"no_reasoning"` |
| `--model_save_dir` | Yes | string | Model checkpoint directory |
| `--prompt_dir` | Yes | string | Prompt templates directory |
| `--cache_dir` | Yes | string | Cache directory |
| `--res_dir` | Yes | string | Results output directory |

## Analysis Tools

### Accuracy Analysis (Figure 1)

Generate accuracy comparison plots across different experimental conditions:

```bash
uv run python3 -m analysis.accuracy
```

This produces visualizations comparing:
- Full vs. partial information accuracy
- With vs. without reasoning
- Across different models and datasets

Output: `analysis/plots/accuracy.pdf`

### Reasoning Length Analysis (Figure 2)

Analyze the length of generated reasoning chains:

```bash
uv run python3 -m analysis.reasoning_length
```

This generates statistics and plots showing:
- Distribution of reasoning lengths
- Correlation between reasoning length and accuracy
- Differences across experimental conditions

Output: `analysis/plots/reasoning_length.pdf`

## Project Structure

```
mcqa-cheating/
├── model/                          # Core model training and inference
│   ├── endpoints/                  # Entry points for training, testing, merging
│   │   ├── train.py               # Model fine-tuning with LoRA
│   │   ├── test.py                # Model inference and evaluation
│   │   └── merge.py               # LoRA weight merging
│   ├── generation_loader.py       # Model loading and generation utilities
│   ├── rewards.py                 # Reward functions for training
│   ├── training_args.py           # Training configuration
│   └── utils.py                   # Helper functions
├── prompts/                        # Prompt engineering
│   ├── prompt_builder.py          # Constructs prompts from templates
│   ├── prompt_data_loader.py      # Loads and processes dataset
│   ├── prompt_template_loader.py  # Manages prompt templates
│   └── prompt_templates/          # Template files
│       ├── reasoning_enabled/     # Templates with reasoning enabled
│       └── reasoning_disabled/    # Templates without reasoning
├── analysis/                       # Result analysis and visualization
│   ├── accuracy.py                # Accuracy analysis
│   ├── reasoning_length.py        # Reasoning length analysis
│   └── plots/                     # Generated visualizations
├── sample_scripts/                 # Example scripts for running experiments
│   ├── run.sh                     # Inference script
│   ├── train.sh                   # Training script
│   ├── accuracy.sh                # Accuracy analysis
│   └── reasoning.sh               # Reasoning analysis
├── results/                        # Experimental outputs (JSONL files)
├── pyproject.toml                 # Project dependencies
└── README.md                      # This file
```

## Results Format

Results are saved as JSONL files with the following structure:

```json
{
  "prompt": "The full input prompt...",
  "response": "Model's generated response...",
  "reasoning_trace": "Step-by-step reasoning (if applicable)...",
  "prompt_idx": 0,
  "cost": 0.0001
}
```

## Citation

If you find this code or our results useful, please cite:

```
@misc{balepur2025testtimereasonersstrategicmultiplechoice,
      title={Test-Time Reasoners Are Strategic Multiple-Choice Test-Takers}, 
      author={Nishant Balepur and Atrey Desai and Rachel Rudinger},
      year={2025},
      eprint={2510.07761},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2510.07761}, 
}
```

## Contact

For questions or issues, please open an issue on the repository or contact nbalepur@umd.edu.

Cursor generated this README, so apologies for any oversights 🫡
