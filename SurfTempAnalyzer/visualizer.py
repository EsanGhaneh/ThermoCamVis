"""
Module: visualizer.py
Description: This module provides visualization utilities for thermal data.
It includes functions to plot 2D temperature maps, overlay binary masks (e.g., object detection),
and visualize Grad-CAM heatmaps for model interpretability.
"""

import matplotlib.pyplot as plt
import numpy as np
import cv2
import os
from pathlib import Path

def plot_temperature_map(frame, title=None, cmap='jet', save_path=None):
    """
    Plot a 2D temperature map.

    Args:
        frame (np.ndarray): 2D temperature array.
        title (str): Plot title.
        cmap (str): Colormap.
        save_path (str): Path to save the plot (optional).
    """
    plt.figure(figsize=(8, 6))
    plt.imshow(frame, cmap=cmap)
    plt.colorbar(label='Temperature')
    if title:
        plt.title(title)
    plt.xlabel('X')
    plt.ylabel('Y')
    
    if save_path:
        _ensure_dir(save_path)
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()

def plot_overlay(frame, mask, title=None, alpha=0.5, save_path=None):
    """
    Overlay a binary mask on the temperature map.

    Args:
        frame (np.ndarray): 2D temperature array.
        mask (np.ndarray): Binary mask (0 or 1).
        title (str): Plot title.
        alpha (float): Transparency of the mask overlay.
        save_path (str): Path to save the plot (optional).
    """
    plt.figure(figsize=(8, 6))
    plt.imshow(frame, cmap='gray')
    
    # Create a colored mask
    colored_mask = np.zeros((*mask.shape, 4))
    colored_mask[mask == 1] = [1, 0, 0, alpha] # Red overlay
    
    plt.imshow(colored_mask)
    
    if title:
        plt.title(title)
    
    if save_path:
        _ensure_dir(save_path)
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()

def plot_gradcam(frame, cam_map, title=None, alpha=0.5, save_path=None):
    """
    Overlay Grad-CAM heatmap on the input frame.

    Args:
        frame (np.ndarray): 2D input frame (normalized).
        cam_map (np.ndarray): Grad-CAM heatmap (normalized 0-1).
        title (str): Plot title.
        alpha (float): Transparency of the heatmap.
        save_path (str): Path to save the plot (optional).
    """
    plt.figure(figsize=(8, 6))
    plt.imshow(frame, cmap='gray')
    
    # Resize CAM to match frame size if needed
    if cam_map.shape != frame.shape:
        cam_map = cv2.resize(cam_map, (frame.shape[1], frame.shape[0]))
    
    # Apply colormap to CAM
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_map), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    # Overlay
    plt.imshow(heatmap, alpha=alpha)
    
    if title:
        plt.title(title)
    
    if save_path:
        _ensure_dir(save_path)
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()

def _ensure_dir(save_path):
    """Create parent directory for save_path if it does not exist."""
    path = Path(save_path)
    if path.parent and not path.parent.exists():
        os.makedirs(path.parent, exist_ok=True)
