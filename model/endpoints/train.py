"""
Model training endpoint for training models using various generation strategies.
Supports SFT, GRPO, and other training approaches.
"""

from model.generation_loader import GeneratorFactory
from prompts.prompt_builder import PromptBuilder
from model.training_args import setup_training_args
from model.utils import create_run_name, create_model_directories, setup_common_environment


def setup():
    """Setup training arguments."""
    return setup_training_args()


def main(args):
    """Main training function."""
    # Setup environment
    setup_common_environment(args)
    
    # Setup model directories
    run_name = create_run_name(args)
    model_dirs = create_model_directories(args, run_name)
    model_dir = model_dirs['base']
    model_dir_final = model_dirs['adapter']

    # load prompts
    prompt_builder = PromptBuilder(args)
    prompt_dataset = prompt_builder.get_prompts(prompt_type=args.prompt_type)

    generator_factory = GeneratorFactory(args)
    generator = generator_factory.get_generator(generation_strategy=args.generation_strategy)
    generator.train(run_name=run_name, save_dir=model_dir, train_dataset=prompt_dataset['train'], val_dataset=prompt_dataset['val'])
    generator.save(model_dir_final)

if __name__ == '__main__':
    args = setup()
    main(args)