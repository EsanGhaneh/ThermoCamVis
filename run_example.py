"""
Script: run_example.py
Description: This script demonstrates the usage of the SurfTempAnalyzer package.
It shows how to load data, normalize it, visualize a temperature map, 
initialize the models (UNet, HistoryModel), and generate a Grad-CAM heatmap.
"""

import os
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from SurfTempAnalyzer import DataLoader, plot_temperature_map, plot_overlay, plot_gradcam, UNet, HistoryModel, GradCAM_Refined

def main():
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    # 1. Load Data
    print("Loading data...")
    # Assuming RawData is in the current directory or specified path
    data_dir = r'd:\1_PhD_projects\9_khansarisGroup\termoghraphyData\RawData'
    loader = DataLoader(data_dir)
    # Load only first 10 frames for demo
    data = loader.load_data(limit=10)
    
    if data.size == 0:
        print("No data loaded. Please check the data directory.")
        return

    print(f"Data loaded. Shape: {data.shape}")
    
    # Normalize
    normalized_data = loader.normalize(data)
    
    # 2. Visualize
    print("Visualizing frame 0...")
    frame_path = output_dir / "frame_0.png"
    plot_temperature_map(normalized_data[0], title="Frame 0 Temperature", save_path=str(frame_path))
    print(f"Saved {frame_path}")

    # 3. Model Usage (Dummy)
    print("Initializing models...")
    unet = UNet(in_channels=1, out_channels=1)
    history_model = HistoryModel(input_shape=(1, 64, 64)) # Assuming resized or small input for demo
    
    # Dummy input for UNet
    # Resize frame 0 to 64x64 for demo if needed, or use original size
    # For this example, we'll just use a random tensor of correct shape for the model
    dummy_input = torch.randn(1, 1, 64, 64) 
    print("Running UNet forward pass...")
    mask_pred = unet(dummy_input)
    print(f"UNet output shape: {mask_pred.shape}")
    
    # 4. Grad-CAM
    print("Generating Grad-CAM...")
    # Target layer: last conv layer of the encoder (dconv_down4)
    target_layer = unet.dconv_down4[0] 
    grad_cam = GradCAM_Refined(unet, target_layer)
    
    cam = grad_cam.generate_cam(dummy_input)
    
    gradcam_path = output_dir / "gradcam.png"
    plot_gradcam(dummy_input[0, 0].numpy(), cam, title="Grad-CAM", save_path=str(gradcam_path))
    print(f"Saved {gradcam_path}")

    print("Example run completed successfully.")

if __name__ == "__main__":
    main()
