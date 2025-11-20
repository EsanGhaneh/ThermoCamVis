"""
Package: SurfTempAnalyzer
Description: A package for history-dependent surface temperature analysis.
Exposes key components: DataLoader, Visualizer functions, and Model classes.
"""

from .data_loader import DataLoader
from .visualizer import plot_temperature_map, plot_overlay, plot_gradcam
from .model_core import UNet, HistoryModel, GradCAM, GradCAM_Refined, Trainer
