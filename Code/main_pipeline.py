# Import packages
import wandb
import torch

# Import functions from other files
from Code.data_prep import prepare_data
from Code.model import ConvNet
from Code.train import train_eval_model, eval_model
from Code.train_helper_funcs import get_loss_function, get_optimizer

# Fetching the device that will be used for this training run
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device", device)


# Wrap workflow into a pipeline function
def main_pipeline(base_config):
    # Initialize a new wandb run that tracks the experiment and logs the model performance
    with wandb.init(project="USAtl_sweeps", config=base_config):
        # Access all hyperparameters through wandb.config, so logging matches execution!
        # This will be set by the Sweep Controller
        config = wandb.config

        # Step 1: Prepare the data
        train_data_loader, val_data_loader, test_data_loader, input_size, class_weights = prepare_data(config.data)

        # Step 2: Setup the model and define loss and optimizer
        model = ConvNet(input_size, config.model).to(device)
        loss_func = get_loss_function(config, class_weights=class_weights.to(device))
        optimizer = get_optimizer(model, config.train)

        # Step 3: Train and evaluate the model
        model, best_val_acc, best_epoch = train_eval_model(model, train_data_loader, val_data_loader, optimizer, loss_func, config.train)

        # Step 4: Test its final performance
        test_loss, test_acc, true_labels, preds_labels, probs_labels  = eval_model(model, test_data_loader, loss_func)
        print(f"Accuracy of the model: {100.0*test_acc:4.2f}%")

    return model, test_acc, true_labels, preds_labels, probs_labels, optimizer  


