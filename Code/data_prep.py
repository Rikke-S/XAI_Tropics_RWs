# --- This script handles the data: defining a dataset class, loading, preprocessing, creating DataLoaders ---

# Import packages
import os
import xarray as xr
import numpy as np
import torch
import random
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler, Subset
import torch.nn.functional as F

###########################################################################
#### Main function that loads the data and creates Pytorch DataLoaders ####
###########################################################################

def prepare_data(config):
    batch_size = config['batch_size']

    # --- Load the data ---
    inputs, labels = get_samples(config)

    # --- Split the data into train, validation and test sets ---
    # Get timeperiod and ratios
    years = np.arange(config['start_year'], config['end_year']+1)
    train_ratio = config["train_ratio"]
    val_ratio = config["val_ratio"]
    
    # Split the data
    train_inputs, val_inputs, test_inputs = split_data(years, train_ratio, val_ratio, inputs)
    train_labels, val_labels, test_labels = split_data(years, train_ratio, val_ratio, labels)

    # --- Define transforms ---
    # Compute normalization from training data
    mean, std = compute_mean_std(train_inputs)
    mean = torch.tensor(mean)
    std = torch.tensor(std)

    # Transforms for the training dataset
    train_transform = apply_augmentations(config['augmentations'], mean, std)
    
    # Transforms for the validation and test datasets (just normalization)
    val_transform = Compose([Normalize(mean, std)])

    # --- Convert to Torch datasets ---
    train_dataset = Torch_Dataset(train_inputs, train_labels, transform=train_transform)
    val_dataset   = Torch_Dataset(val_inputs, val_labels, transform=val_transform)
    test_dataset  = Torch_Dataset(test_inputs, test_labels, transform=val_transform)

    # --- Define strategies to handle class imbalance ---
    # Compute class weights (for weighted loss and weighted sampler
    labels_tensor = torch.tensor(train_labels.values)
    class_counts = torch.bincount(labels_tensor)
    class_weights = 1.0 / class_counts.float()
    class_weights = class_weights / class_weights.sum() * len(class_counts)

    # Create samplers for oversampling / undersampling
    sampler = None
    shuffle = True
    
    if config['class_handling'] == "oversample":
        sample_weights = class_weights[labels_tensor]
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )
        shuffle = False
    elif config['class_handling'] == "undersample":
        min_count = class_counts.min()
        indices = []
        for c in range(len(class_counts)):
            class_idx = (labels_tensor == c).nonzero(as_tuple=True)[0]
            class_idx = class_idx[torch.randperm(len(class_idx))[:min_count]]
            indices.append(class_idx)
        indices = torch.cat(indices)
        train_dataset = Subset(train_dataset, indices)

    # --- Convert to DataLoaders ---
    # We create DataLoaders, which is a Python iterable over a dataset for automatic batching, multi-process data loading etc. 
    # It stacks the __getitem__ outputs as tensors over the first dimension to form a batch.
    train_data_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle, sampler=sampler, num_workers=4, pin_memory=True)
    val_data_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    test_data_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    # --- Extract the input_size for the model ---
    batch_inputs, batch_labels = next(iter(train_data_loader)) 
    _, C, H, W = batch_inputs.shape
    input_size = (C, H, W)

    return train_data_loader, val_data_loader, test_data_loader, input_size, class_weights

###########################################################################
########################### Helper functions  #############################
###########################################################################

# Dataset Class: Define a class that takes a dataset and prepares it for easy handling during training
# We wrap the datasets into PyTorch datasets, by specifying two functions: __getitem__, and __len__. 
class Torch_Dataset(Dataset):
    def __init__(self, input_dataset, labels_dataset, transform=None, n_channels=3):
        # Ensure input is a numpy array
        self.inputs = input_dataset.values if hasattr(input_dataset, 'values') else input_dataset
        self.labels = labels_dataset.values if hasattr(labels_dataset, 'values') else labels_dataset
        self.n_channels = n_channels
        self.transform = transform

        # Ensure inputs have shape (N, longitude, latitude), where N is equal to time
        if self.inputs.ndim == 2:  # single sample (only lon, lat dimensions)
            self.inputs = self.inputs[None, :, :]  # add sample dimension

        assert len(self.labels) == self.inputs.shape[0], "Inputs and labels must have the same number of samples"

    def __len__(self):
        # Returns the size of the dataset
        return self.inputs.shape[0]

    def __getitem__(self, idx):
        # Returns the  i-th data point in the dataset
        data_label = torch.tensor(self.labels[idx], dtype=torch.long)
        data_input = torch.tensor(self.inputs[idx], dtype=torch.float32).unsqueeze(0)

        # Repeat channels if needed
        if self.n_channels != 1:
            data_input = data_input.repeat(self.n_channels, 1, 1)  # (channel, longitude, latitude)

        # Transform the data if needed (including normalization and data augmentations)
        if self.transform:
            data_input = self.transform(data_input)
        
        return data_input, data_label

  
# Define a function that loads the data given the information in the config file
def get_samples(config):
    # Define the variables
    input_var, label_var = config['input_var'], config['target_var']
    
    # Define the input and target regions
    lat_min, lat_max = config['region_bnds']  # Latitude band bounds of the input fields, lat_max, lat_min
    region = config['region']                 # Define the region of interest: US-Atlantic (USAtl) or Eurasia (EUAsia)
    
    # Define the temporal info
    start_year, end_year = config['start_year'], config['end_year']
    months = config['months']
    
    # Build the filenames
    preprocessing_steps = config['preprocessing']
    file_inputs = f"{input_var}_{lat_max}to{abs(lat_min)}_{start_year}to{end_year}_{months}_{preprocessing_steps}.nc"
    file_labels = f"{label_var}_corr_ts_{region}.nc"
    
    # Open the data
    inputs = xr.open_dataarray(os.path.join(config['path_data'], input_var.upper(), file_inputs))
    labels = xr.open_dataarray(os.path.join(config['path_data'], file_labels))
    
    # Apply any smoothening to the inputs if required 
    smooth_window = config['smooth_window']
    inputs = apply_smoothening(inputs, smooth_window)
    
    # Align the inputs and outputs based on the lag
    lag = config['lag_days']
    labels_shifted = labels.assign_coords(time = labels.time - np.timedelta64(lag, "D"))
    inputs_aligned, labels_aligned = xr.align(inputs, labels_shifted, join="inner")
    labels_aligned = labels_aligned.assign_coords(time = labels_aligned.time + np.timedelta64(lag, "D"))

    # Classify the labels
    class_labels = classify_corr(labels_aligned, 0.5)

    return inputs_aligned, class_labels


# Define a function that smoothens the data, using a multi-day centered rolling mean.
def apply_smoothening(data, window_size):
    # Don't apply any smoothening if the window-size is 0
    if window_size == 0:
        return data

    data_smooth = data.groupby('time.year').map(calc_rolling_mean(days=window_size)).dropna(dim='time', how='any')
    return data_smooth

# Define a function to apply rolling mean within each group (year)
def calc_rolling_mean(days):
    def apply_rolling_mean(group):
        return group.rolling(time=days, center=True).mean()
    return apply_rolling_mean

# Define a function that classifies the correlations based on a threshold
def classify_corr(timeseries, threshold):
    """
    Define a function that classifies the pattern correlation values into three classes: 
    0 = weak correlation, 1 = strong positive corr (> threshold), 2 = strong negative corr (< -threshold).
    """
    classes = xr.where(timeseries > threshold, 1, 0)
    classes = xr.where(timeseries < -threshold, 2, classes)
    return classes


# Define a functions that normalizes the data
def compute_mean_std(train_inputs):
    # Calculate statistics
    mean = float(train_inputs.mean().values)
    std = float(train_inputs.std().values)
    return mean, std


# Define a function that splits the data based on a selection of years
def split_data(years, train_ratio, val_ratio, data):
    n_years = len(years)
    train_end = int(n_years * train_ratio)
    val_end = int(n_years * (train_ratio + val_ratio))

    # Define the years in each dataset
    train_years = years[:train_end]
    val_years   = years[train_end:val_end]
    test_years  = years[val_end:]

    # Select the data for each split
    train_data = data.sel(time=data.time.dt.year.isin(train_years))
    val_data   = data.sel(time=data.time.dt.year.isin(val_years))
    test_data  = data.sel(time=data.time.dt.year.isin(test_years))

    return train_data, val_data, test_data


###########################################################################
########################## Data augmentations #############################
###########################################################################

class AddGaussianNoise:
    def __init__(self, std=0.1):
        self.std = std

    def __call__(self, x):
        return x + torch.randn_like(x) * self.std

class RandomAmplitudeScaling:
    def __init__(self, min_factor=0.95, max_factor=1.05):
        self.min_factor = min_factor
        self.max_factor = max_factor

    def __call__(self, x):
        factor = random.uniform(self.min_factor, self.max_factor)
        return x * factor

class GaussianSmoothing:
    def __init__(self, kernel_size=3, sigma=1.0):
        self.kernel_size = kernel_size

        k = torch.arange(-(kernel_size//2), kernel_size//2 + 1).float()
        k = torch.exp(-(k**2)/(2*sigma**2))
        k = k / k.sum()

        kernel2d = k[:, None] @ k[None, :]
        self.kernel = kernel2d

    def __call__(self, x):
        c, h, w = x.shape
        x = x.unsqueeze(0)

        kernel = self.kernel.to(x.device).unsqueeze(0).unsqueeze(0)
        kernel = kernel.repeat(c, 1, 1, 1)

        x = F.conv2d(x, kernel, padding=self.kernel_size//2, groups=c)

        return x.squeeze(0)

class Normalize:
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, x):
        return (x - self.mean) / self.std

class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, x):
        for t in self.transforms:
            x = t(x)
        return x

def apply_augmentations(augmentations, mean, std):
    base = [Normalize(mean, std)]

    if augmentations == "none":
        aug = []
    elif augmentations == "noise_scaling":
        aug = [AddGaussianNoise(std=0.1),
               RandomAmplitudeScaling(0.97, 1.03)]
    elif augmentations == "noise_scaling_smoothing":
        aug = [AddGaussianNoise(std=0.1),
               RandomAmplitudeScaling(0.97, 1.03),
               GaussianSmoothing(kernel_size=3, sigma=1.0)]
    else:
        raise ValueError(f"Unknown augmentation: {config['augmentations']}")

    return Compose(aug + base)
    