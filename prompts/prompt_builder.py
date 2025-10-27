"""
Helper functions/class to retrieve prompts for a specific experiment. Prompts consist of two parts:
1) a prompt template (e.g. f-string)
2) a list of data inputs (keyword arguments) that can infill the prompt template
Combining (1) and (2), you get a list of prompts
"""

from prompts.prompt_template_loader import PromptFactory, PromptType
from prompts.prompt_data_loader import DataFetcherFactory
import datasets

class PromptBuilder:

    def __init__(self, args):
        self.args = args

    def build_dataset(self, inputs, outputs):
        combined_ds = datasets.Dataset.from_dict({'question': inputs, 'answer': outputs})
        combined_ds = combined_ds.map(
            lambda x: {
                "prompt": [
                    {"role": "user", "content": x["question"]},
                ],
                "ground_truth": x["answer"],
            }
        )
        return combined_ds

    def get_prompts(self, prompt_type: PromptType):

        # data inputs used to infill the prompt template
        data_factory = DataFetcherFactory()
        data_fetcher = data_factory.get_data_fetcher(prompt_type=prompt_type, args=self.args)

        prompt_data = data_fetcher.get_data()
        prompt_inputs, prompt_outputs = prompt_data['input'], prompt_data['output']
        prompt_train_inputs, prompt_val_inputs, prompt_test_inputs = prompt_inputs['train'], prompt_inputs['val'], prompt_inputs['test']

        # template for the prompt
        prompt_factory = PromptFactory(args=self.args)
        prompt_parser = prompt_factory.get_prompt(prompt_type)

        # construct prompts
        train_prompts = [None if p == None else prompt_parser.create_prompt(**p) for p in prompt_train_inputs]
        val_prompts = [None if p == None else prompt_parser.create_prompt(**p) for p in prompt_val_inputs]
        test_prompts = [None if p == None else prompt_parser.create_prompt(**p) for p in prompt_test_inputs]
        prompt_data = {'train': train_prompts, 'val': val_prompts, 'test': test_prompts}

        return {split: self.build_dataset(prompt_data[split], prompt_outputs[split]) for split in ['train', 'val', 'test']}