# Unified training arguments for all model endpoints
import argparse
import os
from dotenv import load_dotenv
from model.enums import RewardType, PromptType, DatasetType, GenerationStrategy, ReasoningType


def enum_type(enum):
    """Helper function to create enum type converter for argparse"""
    enum_members = {e.name: e for e in enum}

    def converter(input):
        out = []
        for x in input.split():
            if x in enum_members:
                out.append(enum_members[x])
            else:
                raise argparse.ArgumentTypeError(f"You used {x}, but value must be one of {', '.join(enum_members.keys())}")
        return out[0]

    return converter


def load_environment_tokens():
    """Load tokens from environment variables using python-dotenv"""
    # Load environment variables from .env file
    load_dotenv()
    
    # Set tokens from environment variables
    hf_token = os.getenv('HUGGINGFACE_TOKEN', os.getenv('HF_TOKEN', ''))
    wandb_token = os.getenv('WANDB_TOKEN', os.getenv('WANDB_KEY', ''))
    wandb_name = os.getenv('WANDB_NAME', '')
    
    return hf_token, wandb_token, wandb_name


def setup_training_args():
    """Setup and return unified training arguments parser"""
    # Load tokens from environment
    hf_token, wandb_token, wandb_name = load_environment_tokens()
    
    parser = argparse.ArgumentParser()
    
    # Run identification
    parser.add_argument(
        "--run_name",
        type=str,
        help="String to identify this run",
        default="default",
    )
    
    # Model configuration
    parser.add_argument(
        "--model_name",
        type=str,
        help="Name of the model on the official API (huggingface, OpenAI, etc)",
        default="meta-llama/Llama-2-7b-hf",
    )
    parser.add_argument(
        "--generation_strategy",
        type=enum_type(GenerationStrategy),
        help="How to train the model",
        default="grpo",
    )
    parser.add_argument(
        "--load_in_8bit",
        action='store_true',
        help="Should we load the model in 8 bit?",
        default=False,
    )
    parser.add_argument(
        "--load_in_4bit",
        action='store_true',
        help="Should we load the model in 4 bit?",
        default=False,
    )
    parser.add_argument(
        "--device_map",
        type=str,
        help="Where to load the model ('cuda', 'auto', 'cpu')",
        default="auto",
    )
    
    # Dataset configuration
    parser.add_argument(
        "--dataset_name",
        type=str,
        help="Local path or huggingface path pointing to the dataset",
        default="nbalepur/cheating-reasoners",
    )
    parser.add_argument(
        "--dataset_type",
        type=enum_type(DatasetType),
        help="Name of the dataset ('dataset' column)",
        default="arc",
    )
    parser.add_argument(
        "--train_split",
        type=str,
        help="Split of the dataset to use for training",
        default="train",
    )
    parser.add_argument(
        "--val_split",
        type=str,
        help="Split of the dataset to use for validation",
        default="train",
    )
    parser.add_argument(
        "--test_split",
        type=str,
        help="Split of the dataset to use for testing",
        default="train",
    )

    # Reward and prompt configuration
    parser.add_argument(
        "--reward_type",
        type=enum_type(RewardType),
        help="Reward function to use",
        default="mcqa",
    )
    parser.add_argument(
        "--prompt_type",
        type=enum_type(PromptType),
        help="Prompt type to use",
        default="mcqa",
    )
    parser.add_argument(
        "--reasoning",
        type=enum_type(ReasoningType),
        help="Reasoning type: 'no_reasoning', 'low_reasoning', 'with_reasoning', or 'high_reasoning'",
        default="with_reasoning",
    )
    
    # Training parameters (learning rate is hardcoded in generators)
    
    parser.add_argument(
        "--wandb_name",
        type=str,
        help="Name of the weights and biases run",
        default=wandb_name,
    )
    
    # Directory paths
    parser.add_argument(
        "--cache_dir",
        type=str,
        help="Absolute directory of the cache folder for models",
        default="./",
    )
    parser.add_argument(
        "--prompt_dir",
        type=str,
        help="Absolute directory of any prompt templates",
        default="./",
    )
    parser.add_argument(
        "--res_dir",
        type=str,
        help="Absolute directory of the results folder",
        default="./",
    )
    parser.add_argument(
        "--model_save_dir",
        type=str,
        help="Absolute directory of the output results folder",
        default="./",
    )
    
    args = parser.parse_args()
    
    # Add tokens to args object
    args.hf_token = hf_token
    args.wandb_token = wandb_token
    # wandb_name is already set from environment or command line
    
    print(args)
    return args