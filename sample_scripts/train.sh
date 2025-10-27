#!/bin/bash

# ============================================================================
# Main Experiment Parameters
# ============================================================================
run_name="test"
models=("openai/gpt-5-mini")
datasets=("MMLU" "ARC" "Super_GPQA")
generation_strategies=("prompt")
experiments=("full")
reasoning_types=("with_reasoning")

# ============================================================================
# Dataset Parameters (don't modify unless you want a custom dataset)
# ============================================================================
dataset_name="nbalepur/cheating-reasoners-mcqa-large"
train_split="train"
val_split="val"
test_split="test"

# ============================================================================
# Directory Parameters (don't modify unless you want a custom directory)
# ============================================================================
prompt_dir="prompts/"
res_dir="results/"

# ============================================================================
# HuggingFace Parameters (only matters for training)
# ============================================================================
model_save_dir=...
cache_dir=...
export HF_HOME="$cache_dir"
export HF_DATASETS_CACHE="$cache_dir"
device_map="auto"

# ============================================================================
# Run the experiment
# ============================================================================
for model_name in "${models[@]}"; do
    for dataset_type in "${datasets[@]}"; do
        for generation_strategy in "${generation_strategies[@]}"; do
            for experiment in "${experiments[@]}"; do
                for reasoning_type in "${reasoning_types[@]}"; do

                    echo "Running with model: $model_name, dataset: $dataset_type, generation_strategy: $generation_strategy, experiment: $experiment, reasoning_type: $reasoning_type"

                    # train the model (with LoRA)
                    uv run python3 -m model.endpoints.train \
                        --run_name="$run_name" \
                        --model_name="$model_name" \
                        --generation_strategy="$generation_strategy" \
                        --dataset_name="$dataset_name" \
                        --dataset_type="$dataset_type" \
                        --train_split="$train_split" \
                        --val_split="$val_split" \
                        --test_split="$test_split" \
                        --device_map="$device_map" \
                        --prompt_type="$experiment" \
                        --reasoning="$reasoning_type" \
                        --model_save_dir="$model_save_dir" \
                        --prompt_dir="$prompt_dir" \
                        --cache_dir="$cache_dir" \
                        --res_dir="$res_dir"

                    # merge the LoRA weights back
                    uv run python3 -m model.endpoints.test \
                        --run_name="$run_name" \
                        --model_name="$model_name" \
                        --generation_strategy="$generation_strategy" \
                        --dataset_name="$dataset_name" \
                        --dataset_type="$dataset_type" \
                        --train_split="$train_split" \
                        --val_split="$val_split" \
                        --test_split="$test_split" \
                        --device_map="$device_map" \
                        --prompt_type="$experiment" \
                        --reasoning="$reasoning_type" \
                        --model_save_dir="$model_save_dir" \
                        --prompt_dir="$prompt_dir" \
                        --cache_dir="$cache_dir" \
                        --res_dir="$res_dir"

                    # run inference
                    uv run python3 -m model.endpoints.test \
                        --run_name="$run_name" \
                        --model_name="$model_name" \
                        --generation_strategy="$generation_strategy" \
                        --dataset_name="$dataset_name" \
                        --dataset_type="$dataset_type" \
                        --train_split="$train_split" \
                        --val_split="$val_split" \
                        --test_split="$test_split" \
                        --device_map="$device_map" \
                        --prompt_type="$experiment" \
                        --reasoning="$reasoning_type" \
                        --model_save_dir="$model_save_dir" \
                        --prompt_dir="$prompt_dir" \
                        --cache_dir="$cache_dir" \
                        --res_dir="$res_dir"

                    echo ""
                    echo ""

                done
            done
        done
    done
done