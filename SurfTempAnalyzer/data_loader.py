"""
Module: data_loader.py
Description: This module handles the loading and preprocessing of thermal imaging data.
It provides the DataLoader class to read sequential data files (e.g., CSVs) from a directory,
sort them, and load them into a numpy array. It also includes methods for data normalization.
"""

import os
import glob
import numpy as np
import pandas as pd
from tqdm import tqdm
import imageio.v2 as imageio

class DataLoader:
    def __init__(self, data_dir, file_pattern="*", sort_files=True):
        """
        Initialize the DataLoader.

        Args:
            data_dir (str): Path to the directory containing data files.
            file_pattern (str): Glob pattern to match files (default: "*").
            sort_files (bool): Whether to sort files by name (default: True).
        """
        self.data_dir = data_dir
        self.file_paths = glob.glob(os.path.join(data_dir, file_pattern))
        if sort_files:
            # Try to sort numerically if filenames are numbers
            try:
                self.file_paths.sort(key=lambda x: int(os.path.basename(x).split('.')[0]))
            except ValueError:
                self.file_paths.sort()
        
        print(f"Found {len(self.file_paths)} files in {data_dir}")

    def load_data(self, limit=None):
        """
        Load data from files.

        Args:
            limit (int): Maximum number of files to load (optional).

        Returns:
            np.ndarray: Array of shape (num_frames, height, width).
        """
        data_list = []
        paths = self.file_paths[:limit] if limit else self.file_paths

        # Iterate through the file paths, showing a progress bar
        for file_path in tqdm(paths, desc="Loading data"):
            try:
                if self._is_image(file_path):
                    # Image files (e.g., PNG frames without extensions)
                    img = imageio.imread(file_path)
                    data_list.append(np.array(img))
                else:
                    # Tabular data (CSV/TSV/etc.)
                    df = pd.read_csv(file_path, header=None, sep=None, engine='python')
                    data_list.append(df.values)
            except Exception as e:
                print(f"Error reading {file_path}: {e}")
        
        if not data_list:
            return np.array([])
            
        # Stack into 3D array
        try:
            return np.stack(data_list)
        except ValueError as e:
            print(f"Error stacking data (inconsistent shapes?): {e}")
            return np.array(data_list, dtype=object)

    def _is_image(self, file_path):
        """Return True if file looks like an image (by extension or signature)."""
        ext = os.path.splitext(file_path)[1].lower()
        known_exts = [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"]
        if ext in known_exts:
            return True

        # Handle files without extensions by checking magic bytes
        try:
            with open(file_path, "rb") as f:
                sig = f.read(8)
            if sig.startswith(b"\x89PNG"):
                return True
            if sig.startswith((b"\xff\xd8\xff",)):  # JPEG
                return True
            if sig.startswith((b"II*\x00", b"MM\x00*")):  # TIFF
                return True
        except Exception:
            return False
        return False

    def normalize(self, data, method='minmax'):
        """
        Normalize the data.

        Args:
            data (np.ndarray): Input data.
            method (str): 'minmax' or 'zscore'.

        Returns:
            np.ndarray: Normalized data.
        """
        if method == 'minmax':
            min_val = np.nanmin(data)
            max_val = np.nanmax(data)
            if max_val - min_val == 0:
                return np.zeros_like(data)
            return (data - min_val) / (max_val - min_val)
        elif method == 'zscore':
            mean_val = np.nanmean(data)
            std_val = np.nanstd(data)
            if std_val == 0:
                return np.zeros_like(data)
            return (data - mean_val) / (std_val)
        else:
            raise ValueError(f"Unknown normalization method: {method}")
