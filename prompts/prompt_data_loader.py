from model.enums import PromptType
import os
import datasets
from pathlib import Path
from datasets.utils.logging import disable_progress_bar
from typing import Any
disable_progress_bar()

from abc import ABC, abstractmethod

class DataFetcher(ABC):
    @abstractmethod
    def get_data(self):
        """Retrieve data from the source."""
        """Output: List of keyword arguments in dictionary form"""
        pass

    def collect_files(self, keywords, res_dir):
        """Collect all files with valid keywords"""
        valid_files = []
        directory = Path(res_dir)
        for file in directory.rglob('*'):
            if file.is_file():
                valid = True
                for substr in keywords:
                    if substr.strip() not in str(file):
                        valid = False
                        break
                if valid:
                    valid_files.append(file)
        return valid_files

class MCQADataFetcher(DataFetcher):
    """Loads the MCQA data to solve"""

    def __init__(self, args):
        self.args = args
        self.ds = self.load_hf_dataset(args.dataset_name, args.train_split, args.val_split, args.test_split, args.dataset_type.value)

    def load_hf_dataset(self, ds_name: str, train_split: str, val_split: str, test_split: str, ds_type: str) -> Any:
        if os.path.isdir(ds_name):
            ds = datasets.load_from_disk(ds_name)
        else:
            ds = datasets.load_dataset(ds_name)
        return {'train': ds[train_split].filter(lambda ex: ex['dataset'] == ds_type), 'val': ds[val_split].filter(lambda ex: ex['dataset'] == ds_type), 'test': ds[test_split].filter(lambda ex: ex['dataset'] == ds_type)}
            
    def get_data(self):
        inputs = {key: [{'question': q, 'choices': c} for q, c in list(zip(ds_['question'], ds_['choices']))] for key, ds_ in self.ds.items()}
        outputs = {'train': self.ds[self.args.train_split]['answer'], 'val': self.ds[self.args.val_split]['answer'], 'test': self.ds[self.args.test_split]['answer']}
        return {'input': inputs, 'output': outputs}

class DataFetcherFactory:

    @staticmethod
    def get_data_fetcher(args: Any, prompt_type: PromptType):
        if prompt_type in {PromptType.full, PromptType.partial}:
            return MCQADataFetcher(args=args)
        else:
            raise ValueError(f"Unsupported DataFetcher type: {prompt_type}")