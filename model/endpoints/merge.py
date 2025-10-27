"""
Model merge endpoint for merging PEFT adapters with base models.
"""

from model.generation_loader import GeneratorFactory
from model.training_args import setup_training_args
from model.utils import create_run_name, create_model_directories, setup_common_environment


def setup():
    """Setup training arguments."""
    return setup_training_args()


def main(args):
    """Main merge function."""
    # Setup environment
    setup_common_environment(args)
    
    # Setup model directories
    run_name = create_run_name(args)
    model_dirs = create_model_directories(args, run_name)
    model_dir_adapter = model_dirs['adapter']
    model_dir_final = model_dirs['final']

    generator_factory = GeneratorFactory(args)
    generator = generator_factory.get_generator(generation_strategy=args.generation_strategy)
    generator.merge(adapter_dir=model_dir_adapter, save_dir=model_dir_final)

if __name__ == '__main__':
    args = setup()
    main(args)