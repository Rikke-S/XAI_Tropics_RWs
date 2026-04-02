# Import packages
import yaml
import wandb

# Import functions from other files
from Code.main_pipeline import main_pipeline
from Code.train_helper_funcs import set_seed, set_deterministic

# Load config files for the experiment info and hyperparameter sweep options
with open("Configs/hparams_config.yaml") as f:
    sweep_config = yaml.safe_load(f)
with open("Configs/base_config.yaml") as f:
    base_config = yaml.safe_load(f)

# Ensure that everything is reproducible
set_seed(42)

# Ensure that all operations are deterministic on GPU (if used) for reproducibility
set_deterministic()

# Use weights & biases (wandb) to initialize the sweep and track metrics
# For example, training and validation loss + accuracy will be logged
wandb.login()


#model, test_acc, true_labels, preds_labels, probs_labels, optimizer = main_pipeline(base_config)


# Initialize the sweep
sweep_id = wandb.sweep(sweep_config, project="USAtl_sweeps")

# Define the function to run
def run_sweep():
    main_pipeline(base_config)
    
# Activate a sweep agent
# The pipeline function will be ran 100 times
wandb.agent(sweep_id, run_sweep, count=100)


