from model.enums import GenerationStrategy, RewardType, PromptType, ReasoningType
from model.rewards import RewardFactory

from abc import ABC, abstractmethod
from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer
from transformers import AutoTokenizer, AutoModelForCausalLM, StoppingCriteria
from peft import LoraConfig, PeftModel
import time
import os
import litellm
import traceback
import copy
import torch

from openai import OpenAI


class Generator(ABC):

    MIN_TOKENS = 3
    MAX_TOKENS = 81920
    TEMP = 1.0
    
    @abstractmethod
    def train(self, save_dir):
        """Train the model"""
        pass

    @abstractmethod
    def save(self, save_dir):
        """Save the model"""
        pass

    @abstractmethod
    def merge(self, adapter_dir, save_dir):
        """Merge the PEFT model and save it"""
        pass

    @abstractmethod
    def load(self, save_dir):
        """Load the model"""
        pass

    @abstractmethod
    def upload(self, save_dir):
        """Save the model (upload to the hub)"""
        pass

    @abstractmethod
    def generate(self, prompt):
        """Generate with the model (should only be done after loading)"""
        pass

class HuggingfacePromptGenerator(Generator):
    """Prompt-based generation using LiteLLM API"""

    def __init__(self, args):
        self.args = args
        
        # Use model name directly (assumes correct LiteLLM format)
        self.model_name = self.args.model_name

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, cache_dir=args.cache_dir)
        self.model = AutoModelForCausalLM.from_pretrained(self.model_name, device_map="auto", cache_dir=args.cache_dir)

    @staticmethod
    def is_response_failed(response_text: str) -> bool:
        """Check if a response failed by looking for the <answer letter>[letter]</answer letter> pattern.
        
        Args:
            response_text: The generated response string
            
        Returns:
            True if the response failed (no valid answer found), False otherwise
        """
        if not response_text:
            return True
        
        # Look for <answer> tags and extract content
        import re
        matches = re.findall(r'<answer letter>.*?</answer letter>', response_text, re.DOTALL)
        if not matches:
            return True
        
        # Get the last answer tag content and clean it
        last_answer = matches[-1].replace('<answer letter>', '').replace('</answer letter>', '').strip()
        last_answer = last_answer.replace('(', '').replace(')', '').replace('[', '').replace(']', '').replace('.', '').strip()
        
        # Check if we have a valid single letter answer
        if not last_answer or len(last_answer) == 0:
            return True
        
        # Check if the first character is a letter
        first_char = last_answer[0]
        if not first_char.isalpha():
            return True
        
        return False

    def train(self, run_name, save_dir, train_dataset, val_dataset):
        # No training for prompt-based generation
        pass

    def save(self, save_dir):
        # No model to save for prompt-based generation
        pass

    def merge(self, adapter_dir, save_dir):
        # No adapter to merge for prompt-based generation
        pass

    def load(self, save_dir):
        # No model loading needed for API-based generation
        print(f"PromptGenerator configured to use model: {self.model_name}", flush=True)
        pass

    def generate(self, prompt: str, max_retries: int = 5):
        """Generate response with automatic retry for failed responses.
        
        Args:
            prompt: The input prompt
            max_retries: Maximum number of retries for failed responses
            
        Returns:
            Dictionary with response, cost, and reasoning_trace
        """
        
        # Try to generate a valid response
        for attempt in range(max_retries):
            try:
                messages = [{"role": "user", "content": str(prompt)}]
                input_ids = self.tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
                ).to("cuda")

                eos = getattr(self.tokenizer, "eos_token_id", None) or getattr(self.model.generation_config, "eos_token_id", None)
                pad = getattr(self.tokenizer, "pad_token_id", None) or eos

                with torch.no_grad():
                    outputs = self.model.generate(
                        input_ids=input_ids,
                        max_new_tokens=1024,
                        eos_token_id=eos,
                        pad_token_id=pad,
                        use_cache=True,
                    ).to("cpu")

                # Keep 2D
                new_tokens = outputs[:, input_ids.shape[1]:]
                response_content = self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)[0]
                
                # Check if response contains valid answer pattern
                if self.is_response_failed(response_content):
                    print(f"Attempt {attempt + 1}/{max_retries}: Response missing valid answer pattern, retrying...", flush=True)
                    print(response_content, flush=True)
                    print(flush=True)
                    continue
                
                # Response is valid, extract cost and reasoning trace
                cost = 0.0
                
                return {
                    'response': response_content,
                    'cost': cost,
                    'reasoning_trace': ''
                }
                
            except Exception as e:
                print(f"Attempt {attempt + 1}/{max_retries} failed in LiteLLM generation: {e}", flush=True)
                print(f"Traceback: {traceback.format_exc()}", flush=True)
                if attempt == max_retries - 1:  # Last attempt
                    return {
                        'response': f"Error: {e}",
                        'cost': 0.0,
                        'reasoning_trace': ""
                    }
                time.sleep(2**attempt)  # Wait before retry

        # If we get here, all attempts failed to produce a valid response
        return {
            'response': "Error: Unable to generate valid response after all attempts",
            'cost': 0.0,
            'reasoning_trace': ""
        }

    def upload(self, save_dir):
        # No model to upload for API-based generation
        print("PromptGenerator uses API calls - no model to upload", flush=True)
        pass

class PromptGenerator(Generator):
    """Prompt-based generation using LiteLLM API"""

    def __init__(self, args):
        self.args = args
        if litellm is None:
            raise ImportError("litellm is required for PromptGenerator. Install with: pip install litellm")
        
        # Set API keys from args if available
        if hasattr(args, 'hf_token') and args.hf_token:
            os.environ["HUGGINGFACE_API_KEY"] = args.hf_token
        
        # Set OpenAI API key if available in environment
        openai_key = os.getenv('OPENAI_API_KEY')
        if openai_key:
            os.environ["OPENAI_API_KEY"] = openai_key
            
        # Set Anthropic API key if available in environment  
        anthropic_key = os.getenv('ANTHROPIC_API_KEY')
        if anthropic_key:
            os.environ["ANTHROPIC_API_KEY"] = anthropic_key
        
        # Use model name directly (assumes correct LiteLLM format)
        self.model_name = self.args.model_name

        if 'sonnet' in self.model_name:
            self.MAX_TOKENS = 64000
        if 'haiku' in self.model_name or 'command-r' in self.model_name:
            self.MAX_TOKENS = 8192
        if 'opus' in self.model_name or 'command-a-reasoning' in self.model_name:
            self.MAX_TOKENS = 32000
        if 'gpt-4.1' in self.model_name:
            self.MAX_TOKENS = 32768

    @staticmethod
    def is_response_failed(response_text: str) -> bool:
        """Check if a response failed by looking for the <answer letter>[letter]</answer letter> pattern.
        
        Args:
            response_text: The generated response string
            
        Returns:
            True if the response failed (no valid answer found), False otherwise
        """
        if not response_text:
            return True
        
        # Look for <answer> tags and extract content
        import re
        matches = re.findall(r'<answer letter>.*?</answer letter>', response_text, re.DOTALL)
        if not matches:
            return True
        
        # Get the last answer tag content and clean it
        last_answer = matches[-1].replace('<answer letter>', '').replace('</answer letter>', '').strip()
        last_answer = last_answer.replace('(', '').replace(')', '').replace('[', '').replace(']', '').replace('.', '').strip()
        
        # Check if we have a valid single letter answer
        if not last_answer or len(last_answer) == 0:
            return True
        
        # Check if the first character is a letter
        first_char = last_answer[0]
        if not first_char.isalpha():
            return True
        
        return False

    def train(self, run_name, save_dir, train_dataset, val_dataset):
        # No training for prompt-based generation
        pass

    def save(self, save_dir):
        # No model to save for prompt-based generation
        pass

    def merge(self, adapter_dir, save_dir):
        # No adapter to merge for prompt-based generation
        pass

    def load(self, save_dir):
        # No model loading needed for API-based generation
        print(f"PromptGenerator configured to use model: {self.model_name}", flush=True)
        pass

    def generate(self, prompt: str, max_retries: int = 5):
        """Generate response with automatic retry for failed responses.
        
        Args:
            prompt: The input prompt
            max_retries: Maximum number of retries for failed responses
            
        Returns:
            Dictionary with response, cost, and reasoning_trace
        """
        
        # Try to generate a valid response
        for attempt in range(max_retries):
            try:
                messages = [{"role": "user", "content": str(prompt)}]

                llm_args = {
                    "model": self.model_name,
                    "messages": messages,
                    "max_tokens": self.MAX_TOKENS,
                    "temperature": self.TEMP,
                }

                if self.model_name in {'together_ai/deepseek/DeepSeek-R1'}:
                    self.generate_deepseek(messages)
                    
                elif self.model_name in {'openai/gpt-5-2025-08-07', 'openai/gpt-5-mini-2025-08-07', 'openai/gpt-5-nano-2025-08-07'}:

                    open_ai_reasoning_map = {
                        ReasoningType.with_reasoning: "medium",
                        ReasoningType.low_reasoning: "low",
                        ReasoningType.high_reasoning: "high",
                        ReasoningType.no_reasoning: "minimal"
                    }

                    gpt_llm_args = copy.deepcopy(llm_args)
                    gpt_llm_args["input"] = gpt_llm_args["messages"]
                    del gpt_llm_args["messages"]
                    response = litellm.responses(**gpt_llm_args, reasoning={"effort": open_ai_reasoning_map[self.args.reasoning], "summary": "detailed"})
                    response = litellm.get_responses(response_id=response.id)
                    outputs = response.output
                    response_content = [o for o in outputs if o.type == "message"][0].content[0].text
                    reasoning_content = '\n<nishant delimeter>\n'.join(
                        s.text
                        for o in outputs if o.type == "reasoning"
                        for s in (o.summary if isinstance(o.summary, list) else [o.summary])
                    )
                    num_reasoning_tokens = response.usage.output_tokens_details.reasoning_tokens
                    reasoning_content += f'\n<nishant end delimeter>\nReasoning tokens: {num_reasoning_tokens}'

                else:

                    reasoning_map = {
                        ReasoningType.with_reasoning: "medium",
                        ReasoningType.low_reasoning: "low",
                        ReasoningType.high_reasoning: "high",
                    }

                    if self.args.reasoning == ReasoningType.no_reasoning:
                        if self.model_name in {'gemini/gemini-2.5-pro'}:
                            llm_args['thinking'] = {"type": "enabled", "budget_tokens": 128}
                        elif self.model_name in {'anthropic/claude-sonnet-4-20250514', 'anthropic/claude-opus-4-1-20250805'}:
                            llm_args['thinking'] = {"type": "disabled"}
                        elif litellm.supports_reasoning(model=self.model_name):
                            llm_args['reasoning_effort'] = "disable"
                    elif litellm.supports_reasoning(model=self.model_name):
                        llm_args['reasoning_effort'] = reasoning_map[self.args.reasoning]

                    response = litellm.completion(**llm_args)

                    if not response or not response.choices[0].message.content or response.choices[0].finish_reason != "stop":
                        print(f"Attempt {attempt + 1}/{max_retries}: Invalid response format, retrying...", flush=True)
                        continue
                    
                    response_content = response.choices[0].message.content
                    reasoning_content = ""
                    
                    try:    
                        reasoning_content = response.choices[0].message.reasoning_content
                    except Exception as _:
                        pass

                if self.is_response_failed(response_content):
                    print(f"Attempt {attempt + 1}/{max_retries}: Response missing valid answer pattern, retrying...", flush=True)
                    print(response_content, flush=True)
                    print(flush=True)
                    continue
                
                # Response is valid, extract cost and reasoning trace
                cost = 0.0
                if hasattr(response, '_hidden_params') and response._hidden_params:
                    cost = response._hidden_params.get('response_cost', 0.0)
                elif hasattr(response, 'usage') and response.usage:
                    cost = getattr(response.usage, 'total_cost', 0.0)
                
                return {
                    'response': response_content,
                    'cost': cost,
                    'reasoning_trace': reasoning_content
                }
                
            except Exception as e:
                print(f"Attempt {attempt + 1}/{max_retries} failed in LiteLLM generation: {e}", flush=True)
                print(f"Traceback: {traceback.format_exc()}", flush=True)
                if attempt == max_retries - 1:  # Last attempt
                    return {
                        'response': f"Error: {e}",
                        'cost': 0.0,
                        'reasoning_trace': ""
                    }
                time.sleep(2**attempt)  # Wait before retry

        # If we get here, all attempts failed to produce a valid response
        return {
            'response': "Error: Unable to generate valid response after all attempts",
            'cost': 0.0,
            'reasoning_trace': ""
        }

    def upload(self, save_dir):
        # No model to upload for API-based generation
        print("PromptGenerator uses API calls - no model to upload", flush=True)
        pass

 

class SFTGenerator(Generator):
    """Supervised Fine-Tuning"""

    def __init__(self, args):
        self.args = args
        pass

    def modify_dataset(self, ds):
        ds_ = ds.map(lambda batch: {
            'messages': [p + [{'content': f'<answer letter>\n({ans})\n</answer letter>', 'role': 'assistant'}] for p, ans in zip(batch['prompt'], batch['answer'])],
        }, batched=True)
        ds_ = ds_.remove_columns([col for col in ds.features if col != 'messages'])
        return ds_

    def train(self, run_name, save_dir, train_dataset, val_dataset):
        self.tokenizer = AutoTokenizer.from_pretrained(self.args.model_name, cache_dir=self.args.cache_dir)   
        train_dataset, val_dataset = self.modify_dataset(train_dataset), self.modify_dataset(val_dataset)

        model = AutoModelForCausalLM.from_pretrained(
            self.args.model_name,
            load_in_8bit=self.args.load_in_8bit,
            load_in_4bit=self.args.load_in_4bit,
            device_map="auto",
            cache_dir=self.args.cache_dir
        )

        peft_config = LoraConfig(
            r=64,
            lora_alpha=128,
            lora_dropout=0.05,
            bias="none",
            target_modules = [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
            task_type="CAUSAL_LM",
        )

        sft_config = SFTConfig(
            max_seq_length=256,
            eos_token="<|im_end|>",
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            output_dir=save_dir,
            num_train_epochs=1,
            overwrite_output_dir=True,
            logging_steps=100,
            eval_steps=100,
            eval_strategy='steps',
            save_strategy='steps',
            save_total_limit=2,
            load_best_model_at_end=True,
            report_to='wandb',
            learning_rate=0.00005,
            run_name=run_name,
        )

        # Initialize Trainer
        self.trainer = SFTTrainer(
            model=model,
            args=sft_config,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            peft_config=peft_config,
        )
        self.trainer.train()

    def save(self, save_dir):
        self.trainer.save_model(save_dir)

    def merge(self, adapter_dir, save_dir):
        start_time = time.time()
        model = AutoModelForCausalLM.from_pretrained(self.args.model_name,
                                                    cache_dir=self.args.cache_dir,
                                                    device_map="cpu")

        print(f'loaded base model in {time.time() - start_time} seconds', flush=True)

        start_time = time.time()
        model = PeftModel.from_pretrained(model, adapter_dir, device_map='cpu')
        print(f'loaded PEFT model in {time.time() - start_time} seconds', flush=True)

        start_time = time.time()
        model = model.merge_and_unload()
        print(f'merged model in {time.time() - start_time} seconds', flush=True)

        start_time = time.time()
        model.save_pretrained(save_dir)
        print(f'done saving in {time.time() - start_time} seconds', flush=True)

    def load(self, save_dir):
        self.tokenizer = AutoTokenizer.from_pretrained(self.args.model_name, cache_dir=self.args.cache_dir)
        self.model = AutoModelForCausalLM.from_pretrained(
            save_dir,
            load_in_8bit=self.args.load_in_8bit,
            load_in_4bit=self.args.load_in_4bit,
            cache_dir=self.args.cache_dir,
            device_map="auto"
        )
        pass

    def generate(self, prompt):
        formatted_prompt = self.tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
        encoding = self.tokenizer(formatted_prompt, return_tensors='pt')
        input_ids = encoding['input_ids'].to('cuda')
        attention_mask = encoding['attention_mask'].to('cuda')

        eos = self.tokenizer.eos_token_id or self.model.generation_config.eos_token_id
        pad = self.tokenizer.pad_token_id or eos

        out = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            min_new_tokens=3,
            max_new_tokens=16,
            do_sample=False,
            eos_token_id=eos,
            pad_token_id=pad,
            return_dict_in_generate=False,
        ).detach().to('cpu')

        # keep batch dim so shape is (batch, new_len)
        new_tokens = out[:, input_ids.shape[1]:]

        decoded = self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        return {"response": decoded[0], "cost": 0.0}
    
    def upload(self, save_dir):
        self.model.push_to_hub(save_dir)
        self.tokenizer.push_to_hub(save_dir)


class GRPOGenerator(Generator):
    """Group Relative Policy Optimization"""

    def __init__(self, args):
        self.args = args
        reward_factory = RewardFactory(args)
        self.reward = reward_factory.get_reward(reward_type=RewardType.mcqa)
        pass

    def train(self, run_name, save_dir, train_dataset, val_dataset):
        self.tokenizer = AutoTokenizer.from_pretrained(self.args.model_name)

        peft_config = LoraConfig(
            r=64,
            lora_alpha=128,
            lora_dropout=0.05,
            bias="none",
            target_modules = [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
            task_type="CAUSAL_LM",
        )

        self.training_args = GRPOConfig(
            output_dir=save_dir,
            learning_rate=5e-5,
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=8,
            max_prompt_length=256,
            max_completion_length=1024,
            num_generations=8,
            optim="adamw_8bit",
            num_train_epochs=3,
            bf16=True,
            run_name=run_name,
            report_to=["wandb"],
            remove_unused_columns=False,
            logging_steps=10,
            overwrite_output_dir=True,
        )
        self.trainer = GRPOTrainer(
            model=self.args.model_name,
            reward_funcs=self.reward.get_rewards(),
            args=self.training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            peft_config=peft_config,
        )
        self.trainer.train()

    def save(self, save_dir):
        self.trainer.save_model(save_dir)

    def merge(self, adapter_dir, save_dir):
        start_time = time.time()
        model = AutoModelForCausalLM.from_pretrained(self.args.model_name,
                                                    cache_dir=self.args.cache_dir,
                                                    device_map="cpu")

        print(f'loaded base model in {time.time() - start_time} seconds', flush=True)

        start_time = time.time()
        model = PeftModel.from_pretrained(model, adapter_dir, device_map='cpu')
        print(f'loaded PEFT model in {time.time() - start_time} seconds', flush=True)

        start_time = time.time()
        model = model.merge_and_unload()
        print(f'merged model in {time.time() - start_time} seconds', flush=True)

        start_time = time.time()
        model.save_pretrained(save_dir)
        print(f'done saving in {time.time() - start_time} seconds', flush=True)

    def load(self, save_dir):
        self.tokenizer = AutoTokenizer.from_pretrained(self.args.model_name, cache_dir=self.args.cache_dir)
        self.model = AutoModelForCausalLM.from_pretrained(
            save_dir,
            load_in_8bit=self.args.load_in_8bit,
            load_in_4bit=self.args.load_in_4bit,
            cache_dir=self.args.cache_dir,
            device_map="auto"
        )
        pass

    def generate(self, prompt):
        formatted_prompt = self.tokenizer.apply_chat_template(
            prompt, tokenize=False, add_generation_prompt=True
        )
        enc = self.tokenizer(formatted_prompt, return_tensors='pt')
        input_ids = enc['input_ids'].to('cuda')
        attention_mask = enc['attention_mask'].to('cuda')

        eos = self.tokenizer.eos_token_id or getattr(self.model.generation_config, "eos_token_id", None)
        pad = self.tokenizer.pad_token_id or eos

        out = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            min_new_tokens=self.MIN_TOKENS,
            max_new_tokens=1024,
            do_sample=True,
            temperature=self.TEMP,
            eos_token_id=eos,
            pad_token_id=pad,
        ).detach().to('cpu')

        # keep it 2D so batch_decode is happy
        new_tokens = out[:, input_ids.shape[1]:]
        decoded = self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)[0]

        return {"response": decoded, "cost": 0.0}
        
    def upload(self, save_dir):
        self.model.push_to_hub(save_dir)
        self.tokenizer.push_to_hub(save_dir)

class GeneratorFactory:

    def __init__(self, args):
        self.args = args

    def get_generator(self, generation_strategy: GenerationStrategy):
        if generation_strategy == GenerationStrategy.grpo:
            return GRPOGenerator(self.args)
        elif generation_strategy == GenerationStrategy.sft:
            return SFTGenerator(self.args)
        elif generation_strategy == GenerationStrategy.prompt:
            return PromptGenerator(self.args)
        elif generation_strategy == GenerationStrategy.prompt_hf:
            return HuggingfacePromptGenerator(self.args)
        else:
            raise ValueError(f"Unsupported Generator type: {generation_strategy}. Supported types: grpo, sft, prompt")

    