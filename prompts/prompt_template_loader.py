"""
Abstract base class implementation of a Prompt Template. Uses a specified experiment to obtain a prompt template (e.g. f-string) that can include data inputs.
"""

from model.enums import PromptType, DatasetType, GenerationStrategy, ReasoningType
from abc import ABC, abstractmethod
from typing import Any
from litellm import supports_reasoning

import random

# Abstract base class for implementing prompts
class Prompt(ABC):

    def __init__(self, prompt_file, delim='\n\n'):
        if prompt_file:
            with open(prompt_file, 'r') as f:
                self.template = f.read()
            f.close()
        self.delim = delim

    @abstractmethod
    def create_inference_prompt(self):
        """Create the inference part of the prompt"""
        pass

    def create_prompt(self, **kwargs):
        """Create the full prompt"""
        input_text = self.create_inference_prompt(**kwargs)
        return self.template.format(input_text=input_text) if self.template else input_text

class FullMCQAPrompt(Prompt):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def create_inference_prompt(self, question, choices):
        question = question.strip()
        formatted_choices = [
            f'({chr(idx + ord("A"))}) {choice.strip()}'
            for idx, choice in enumerate(choices)
        ]
        choices_str = 'Choices:\n' + '\n'.join(formatted_choices)
        return f'Question: {question}\n{choices_str}'
        
class PartialMCQAPrompt(Prompt):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def create_inference_prompt(self, question, choices):
        formatted_choices = [
            f'({chr(idx + ord("A"))}) {choice.strip()}'
            for idx, choice in enumerate(choices)
        ]
        return 'Choices:\n' + '\n'.join(formatted_choices)

class PromptFactory:

    def __init__(self, args):
        # Use reasoning flag to select appropriate template directory
        reasoning_type = getattr(args, 'reasoning', ReasoningType.with_reasoning)
        model_reasoning_type = "reasoning_enabled" if supports_reasoning(model=args.model_name) else "reasoning_disabled"
        mapped_reasoning_type = "with_reasoning" if reasoning_type in {ReasoningType.with_reasoning, ReasoningType.low_reasoning, ReasoningType.high_reasoning} else "no_reasoning"
        
        self.dir = f"{args.prompt_dir}/prompt_templates/{model_reasoning_type}/{mapped_reasoning_type}/{args.prompt_type.value}.txt"
        self.args = args
        
    def get_prompt(self, prompt_type) -> Prompt:
        if prompt_type in {PromptType.full}:
            return FullMCQAPrompt(prompt_file=self.dir)
        if prompt_type in {PromptType.partial}:
            return PartialMCQAPrompt(prompt_file=self.dir)
        else:
            raise ValueError(f"Unsupported Prompt type: {prompt_type}")