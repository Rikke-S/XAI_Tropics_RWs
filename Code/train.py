# --- This script defines the training loop, including evaluation ---

# Import packages
import os
import torch
from tqdm import tqdm
import wandb

# Import functions from other files
from Code.train_helper_funcs import save_model, load_model  # cross-file import
#from Scripts.model import ConvNet  # optional if needed for device transfer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Define a function that trains the model and evaluates it on the validation data after every so many epochs (best model is saved)
def train_eval_model(model, train_data_loader, val_data_loader, optimizer, loss_func, config):
    best_val_acc = -1.0
    best_epoch = -1

    # Ensure the folder exists where to save the model
    os.makedirs(config['path_models'], exist_ok=True)
    
    # Tell wandb to watch what the model gets up to: gradients, weights, and more
    wandb.watch(model, loss_func, log="all", log_freq=500)

    # Loop though the epochs and show a progress bar
    for epoch in tqdm(range(1, config['epochs'] + 1), desc="Epochs"):
        
        model.train() # Set model to train mode
        
        running_loss = 0.0
        running_true = 0.0
        running_tot  = 0.0

        for data_inputs, data_labels in tqdm(train_data_loader, leave=False, desc="Training"):
            ## Step 1: Move data to device (only strictly necessary if we use GPU)
            data_inputs, data_labels = data_inputs.to(device), data_labels.to(device)

            ## Step 2: Forward pass --> Run the model on the inputs
            preds = model(data_inputs)

            ## Step 3: Compute loss --> Compare the output to the correct answers
            loss = loss_func(preds, data_labels)

            ## Step 4: Backward pass --> Optimizer updates the weights using the gradients
            # Before calculating the gradients, we need to ensure that they are all zero. 
            # The gradients would not be overwritten, but actually added to the existing ones.
            optimizer.zero_grad() 
            loss.backward()
            
            ## Step 5: Update the parameters
            optimizer.step()

            batch_size = data_labels.size(0)
            # Calculate the train accuracy
            with torch.no_grad():
                pred_labels = preds.argmax(dim=1)
                true_preds = (pred_labels == data_labels).sum().item()
                
            # Keep track of the train loss and accuracy
            running_loss += loss.item() * batch_size
            running_true += true_preds
            running_tot += batch_size

        # Calculate the averages for this epoch and print
        avg_train_loss = running_loss / running_tot
        avg_train_acc  = running_true / running_tot
        print(f"Epoch: {epoch} | Average train loss: {avg_train_loss:.4f} | Average train accuracy: {avg_train_acc:.4f}")

        log_metrics = {"train_loss": avg_train_loss,
                       "train_acc": avg_train_acc}

        # Validate the model after every so many(=val_every) epochs
        if epoch % config['val_every'] == 0:
            # Evaluate how well the model performs
            val_loss, val_acc, true_labels, preds_labels, probs_labels  = eval_model(model, val_data_loader, loss_func)

            # Save and print the metrics
            log_metrics["val_loss"] = val_loss
            log_metrics["val_acc"] = val_acc
            print(f"Epoch: {epoch} | Validation loss: {val_loss:.4f} | Validation accuracy: {val_acc:.4f}")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = epoch
                
                # Save the best model
                model_path = os.path.join(config['path_models'], "best_model.pt")
                save_model(model, model_path)

                # Save the predictions
                torch.save({"true_labels": torch.cat(true_labels),
                            "preds_labels": torch.cat(preds_labels),
                            "probs_labels": torch.cat(probs_labels),
                           }, f"{config['path_models']}/best_val_predictions_{wandb.run.id}.pt")

        # Log the metrics
        wandb.log(log_metrics, step=epoch)
    
    # Load best model after training
    model_path = os.path.join(config['path_models'], f"best_model_{wandb.run.id}.pt")
    load_model(model, model_path)
    print(f"Best Epoch: {best_epoch}, Accuracy of the best model: {best_val_acc:.4f}")
    return model, best_val_acc, best_epoch

        
# Define a function that evaluates the model on the validation data (return the model accuracy) 
def eval_model(model, data_loader, loss_func):
    # Set model to evaluation mode
    model.eval() 
    tot_loss, true_preds, tot_preds = 0., 0., 0.

    true_labels = []
    preds_labels = []
    probs_labels = []
    
    with torch.no_grad(): # Deactivate gradients for the following code
        for data_inputs, data_labels in data_loader:
            ## Step 1: Move data to device (only strictly necessary if we use GPU)
            data_inputs, data_labels = data_inputs.to(device), data_labels.to(device)
            num_preds = data_labels.size(0) # number of samples in this batch

            ## Step 2: Forward pass --> Run the model on the inputs
            preds = model(data_inputs)

            ## Step 3: Compute loss --> Compare the output to the correct answers
            loss = loss_func(preds, data_labels)
            tot_loss += loss.item() * num_preds

            # Keep records of predictions for the accuracy metric (true_preds=TP+TN, num_preds=TP+TN+FP+FN)
            pred_labels = preds.argmax(dim=1)
            probs = torch.softmax(preds, dim=1)
            true_preds += (pred_labels == data_labels).sum().item()
            tot_preds += num_preds

            # Save the predictions
            true_labels.append(data_labels.cpu())
            preds_labels.append(pred_labels.cpu())
            probs_labels.append(probs.cpu())
        
    val_loss = tot_loss / tot_preds
    val_acc = true_preds / tot_preds
    return val_loss, val_acc, true_labels, preds_labels, probs_labels    