from enum import Enum

class RewardType(Enum):
    mcqa = 'mcqa'

class PromptType(Enum):
    full = 'full'
    partial = 'partial'

class DatasetType(Enum):
    Super_GPQA = 'Super_GPQA'
    ARC = 'ARC'
    MMLU = 'MMLU'

class GenerationStrategy(Enum):
    grpo = 'grpo'
    sft = 'sft'
    prompt = 'prompt'
    prompt_hf = 'prompt_hf'

class ReasoningType(Enum):
    high_reasoning = 'high_reasoning'
    low_reasoning = 'low_reasoning'
    with_reasoning = 'with_reasoning'
    no_reasoning = 'no_reasoning'