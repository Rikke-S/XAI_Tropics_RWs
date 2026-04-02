# --- This script defines the model architecture and any feature extractors ---

# Import packages
import torch
import torch.nn as nn
import torchvision

# Model Class: Define the models architecture (feature extractor & classifier) & load pretrained model (its weights)
# For this prediction task, we use a convolutional neural network (ConvNet); one that has been pretrained on images (VGG16)
class ConvNet(nn.Module):
    def __init__(self, input_size, model_config, pretrained=True):  # kernel_sizes is not needed here because of the pretrained model
        super(ConvNet, self).__init__()
        
        # Load pretrained model
        weights = "IMAGENET1K_V1" if pretrained else None  # loads all pretrained weights
        model = torchvision.models.vgg16(weights=weights) 
        
        # Keep only the feature extraction part
        self.feature_extractor = model.features

        # Determine which parts of the model will be trained
        freeze_until_layer = model_config['freeze_layers'] 
        if freeze_until_layer == "all":
            freeze_until_layer = len(self.feature_extractor)

        for p in self.feature_extractor[:freeze_until_layer].parameters():
            p.requires_grad = False
        for p in self.feature_extractor[freeze_until_layer:].parameters():
            p.requires_grad = True

        # Perform optional adaptive pooling
        pool_lat = model_config['pool_lat']
        pool_lon = model_config['pool_lon']
        self.avgpool = nn.AdaptiveAvgPool2d(output_size=(pool_lat,pool_lon))
     
        # Determine the flattened size based on the size of the input
        with torch.no_grad():
            test = torch.zeros(1, *input_size)
            test_features = self.feature_extractor(test)
            test_features = self.avgpool(test_features)
            flattened_size = test_features.view(1, -1).shape[1]

        # Add optional dropout layer
        dropout_p = model_config['dropout_p'] 
        self.dropout = nn.Dropout(p=dropout_p) if dropout_p > 0 else nn.Identity()
        
        # Define own classifier part
        fc_size = model_config['fc_layer_size'] 
        num_classes = model_config['num_classes']
        
        self.classifier = nn.Sequential(
            nn.Linear(flattened_size, fc_size), 
            nn.ReLU(),
            self.dropout,
            nn.Linear(fc_size, num_classes),
        )
        
    def forward(self, x):
        x = self.feature_extractor(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x