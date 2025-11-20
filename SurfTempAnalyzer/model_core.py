"""
Module: model_core.py
Description: This module contains the deep learning models and training utilities.
It defines the UNet architecture for segmentation, the HistoryModel (CNN+LSTM) for 
temporal analysis, and the GradCAM implementation for model interpretability.
It also includes a Trainer class for managing the training loop.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class UNet(nn.Module):
    """
    U-Net architecture for semantic segmentation.
    """
    def __init__(self, in_channels=1, out_channels=1):
        """
        Initialize U-Net.

        Args:
            in_channels (int): Number of input channels.
            out_channels (int): Number of output channels (classes).
        """
        super(UNet, self).__init__()
        
        def double_conv(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True)
            )

        self.dconv_down1 = double_conv(in_channels, 64)
        self.dconv_down2 = double_conv(64, 128)
        self.dconv_down3 = double_conv(128, 256)
        self.dconv_down4 = double_conv(256, 512)

        self.maxpool = nn.MaxPool2d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        self.dconv_up3 = double_conv(256 + 512, 256)
        self.dconv_up2 = double_conv(128 + 256, 128)
        self.dconv_up1 = double_conv(64 + 128, 64)

        self.conv_last = nn.Conv2d(64, out_channels, 1)

    def forward(self, x):
        """
        Forward pass.

        Args:
            x (torch.Tensor): Input tensor of shape (batch, channels, height, width).

        Returns:
            torch.Tensor: Output mask of shape (batch, out_channels, height, width).
        """
        conv1 = self.dconv_down1(x)
        x = self.maxpool(conv1)

        conv2 = self.dconv_down2(x)
        x = self.maxpool(conv2)

        conv3 = self.dconv_down3(x)
        x = self.maxpool(conv3)

        x = self.dconv_down4(x)

        x = self.upsample(x)
        x = torch.cat([x, conv3], dim=1)

        x = self.dconv_up3(x)
        x = self.upsample(x)
        x = torch.cat([x, conv2], dim=1)

        x = self.dconv_up2(x)
        x = self.upsample(x)
        x = torch.cat([x, conv1], dim=1)

        x = self.dconv_up1(x)
        
        out = self.conv_last(x)
        return torch.sigmoid(out)

class HistoryModel(nn.Module):
    def __init__(self, input_shape, hidden_size=128, num_layers=2):
        """
        CNN + LSTM model for history-dependent analysis.
        
        Args:
            input_shape (tuple): (channels, height, width) of a single frame.
            hidden_size (int): LSTM hidden size.
            num_layers (int): Number of LSTM layers.
        """
        super(HistoryModel, self).__init__()
        c, h, w = input_shape
        
        # CNN Feature Extractor
        self.cnn = nn.Sequential(
            nn.Conv2d(c, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)) # Output 64x4x4
        )
        
        cnn_out_size = 64 * 4 * 4
        
        # LSTM
        self.lstm = nn.LSTM(cnn_out_size, hidden_size, num_layers, batch_first=True)
        
        # Prediction Head (Reconstruct next frame or predict scalar)
        # Here we predict the next frame (simplified decoder)
        self.fc = nn.Linear(hidden_size, c * h * w)
        self.output_shape = (c, h, w)

    def forward(self, x):
        """
        Forward pass.

        Args:
            x (torch.Tensor): Input tensor of shape (batch, seq_len, channels, height, width).

        Returns:
            torch.Tensor: Predicted output of shape (batch, channels, height, width).
        """
        # x shape: (batch, seq_len, c, h, w)
        b, s, c, h, w = x.size()
        
        # Process each frame with CNN
        c_out = []
        for t in range(s):
            feat = self.cnn(x[:, t])
            c_out.append(feat.view(b, -1))
        
        c_out = torch.stack(c_out, dim=1) # (batch, seq_len, features)
        
        # LSTM
        lstm_out, _ = self.lstm(c_out)
        
        # Predict based on last hidden state
        last_out = lstm_out[:, -1, :]
        pred = self.fc(last_out)
        
        return pred.view(b, *self.output_shape)

class GradCAM:
    """
    Basic Grad-CAM implementation.
    """
    def __init__(self, model, target_layer):
        """
        Initialize GradCAM.

        Args:
            model (nn.Module): The model to interpret.
            target_layer (nn.Module): The target layer to compute gradients for.
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        
        # Hook for gradients
        target_layer.register_full_backward_hook(self.save_gradient)

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def __call__(self, x, class_idx=None):
        """
        Generate CAM.

        Args:
            x (torch.Tensor): Input tensor.
            class_idx (int): Target class index (optional).

        Returns:
            None: Placeholder for basic implementation.
        """
        # Forward pass
        self.model.eval()
        output = self.model(x)
        
        if class_idx is None:
            class_idx = output.argmax(dim=1)
            
        # Backward pass
        self.model.zero_grad()
        
        # Target for backprop
        if output.dim() == 4: # Image output (segmentation/prediction)
             # Sum of all pixels for the target class/channel
             target = output.sum()
        else:
             target = output[:, class_idx].sum()
             
        target.backward()
        
        # Get activations
        activations = self.target_layer_output # Need to capture this in forward hook too
        
        # This is a simplified implementation. 
        # For full GradCAM we need forward hooks to capture activations.
        # Let's refine this class in a separate step or use a library if allowed, 
        # but I'll implement a basic version here properly.
        return None

# Refined GradCAM
class GradCAM_Refined:
    """
    Refined Grad-CAM implementation for visual explanations.
    """
    def __init__(self, model, target_layer):
        """
        Initialize GradCAM.

        Args:
            model (nn.Module): The model to interpret.
            target_layer (nn.Module): The target layer to compute gradients for.
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate_cam(self, x):
        """
        Generate Class Activation Map.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            np.ndarray: Heatmap of shape (height, width).
        """
        # Forward
        output = self.model(x)
        
        # Backward (scalar target)
        self.model.zero_grad()
        target = output.mean()
        target.backward()
        
        # Global Average Pooling of gradients
        pooled_gradients = torch.mean(self.gradients, dim=[0, 2, 3])
        
        # Weight activations
        activations = self.activations.detach()
        for i in range(activations.shape[1]):
            activations[:, i, :, :] *= pooled_gradients[i]
            
        # Average heatmap
        heatmap = torch.mean(activations, dim=1).squeeze()
        heatmap = F.relu(heatmap)
        
        # Normalize
        heatmap /= torch.max(heatmap)
        
        return heatmap.cpu().numpy()

class Trainer:
    """
    Trainer class for handling model training and evaluation.
    """
    def __init__(self, model, criterion, optimizer, device='cpu'):
        """
        Initialize Trainer.

        Args:
            model (nn.Module): The model to train.
            criterion (nn.Module): Loss function.
            optimizer (torch.optim.Optimizer): Optimizer.
            device (str): Device to run on ('cpu' or 'cuda').
        """
        self.model = model.to(device)
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device

    def train_epoch(self, dataloader):
        """
        Train for one epoch.

        Args:
            dataloader (DataLoader): Training data loader.

        Returns:
            float: Average loss for the epoch.
        """
        self.model.train()
        total_loss = 0
        for inputs, targets in dataloader:
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
        return total_loss / len(dataloader)

    def evaluate(self, dataloader):
        """
        Evaluate the model.

        Args:
            dataloader (DataLoader): Validation data loader.

        Returns:
            float: Average loss.
        """
        self.model.eval()
        total_loss = 0
        with torch.no_grad():
            for inputs, targets in dataloader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                total_loss += loss.item()
        return total_loss / len(dataloader)
