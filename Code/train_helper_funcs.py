# --- This script contains helper functions needed to save/load the trained models ---

# Import packages
import os
import random
import torch
import torch.nn as nn
import numpy as np

# Define a function that sets the seed (ensuring operations in np and torch are reproducible)
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

# Define a function that ensures deterministic GPU operations
def set_deterministic():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# Define a function that saves the parameters of the model
def save_model(model, path):
    torch.save(model.state_dict(), path) # any extension needed??? Which one???

# Define a function that loads the parameters of the model
def load_model(model, path):
    model.load_state_dict(torch.load(path))

# Define a function that defines the loss function given the info from the config file
def get_loss_function(config, class_weights=None):
    loss_func = config.train['loss_func']

    if loss_func == "cross_entropy":
        if config.data['class_handling'] == "weighted":
            if class_weights is None:
                raise ValueError("class_weights must be provided for weighted loss")
            return nn.CrossEntropyLoss(weight=class_weights)
        else:
            return nn.CrossEntropyLoss()
    else:
        raise ValueError(f"Unknown loss function: {loss_func}")

# Define a function that defines the optimizer given the info from the config file
def get_optimizer(model, config):
    optimizer = config['optimizer'] 
    learning_rate = config['learning_rate'] 
    weight_decay = config['weight_decay']

    # # Set different learning rates for the feature extrator and classifier
    # feature_extractor_lr = config.get("feature_lr", 1e-5)
    # classifier_lr = config.get("classifier_lr", 1e-3)
    
    # param_groups = [
    #     {"params": model.feature_extractor.parameters(), "lr": feature_extractor_lr},
    #     {"params": model.classifier.parameters(), "lr": classifier_lr},
    # ]
    # # In optimizer: model.paramters() should be param_groups

    if optimizer == "adam":
        return torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    elif optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    elif optimizer == "sgd":
        return torch.optim.SGD(model.parameters(), lr=learning_rate, 
                               momentum=0.9, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer}")
