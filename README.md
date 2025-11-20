# ThermoCamVis

Surface temperature analysis toolkit for infrared frames. This repo includes:
- Data loading for raw thermal image sequences
- Visualization helpers (temperature maps, overlays, Grad-CAM)
- Example UNet/HistoryModel demo with Grad-CAM interpretability

## Project Structure
- `SurfTempAnalyzer/` – library package
  - `data_loader.py` – loads frames (PNG/JPEG/TIFF or tabular) with optional normalization
  - `visualizer.py` – plotting utilities (temperature maps, overlays, Grad-CAM); auto-creates save dirs
  - `model_core.py` – UNet, HistoryModel, GradCAM/GradCAM_Refined, Trainer
  - `__init__.py` – package exports
- `run_example.py` – end-to-end demo: load data, normalize, visualize frame 0, run UNet forward, generate Grad-CAM, save to `outputs/`
- `whatDataLookLike.py` – quick frame browser; plots every Nth numeric PNG in `RawData`
- `requirements.txt` – Python dependencies
- `setup.py` – package metadata
- `RawData/` – place raw thermal frames (currently numeric PNGs)
- `outputs/` – generated artifacts (created by scripts)

## Setup
```bash
python -m venv .venv
source .venv/bin/activate  # on Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

## Usage
- Run the demo pipeline:
```bash
python run_example.py
```
Outputs: `outputs/frame_0.png` and `outputs/gradcam.png`.

- Inspect raw frames visually:
```bash
python whatDataLookLike.py
```

## Notes
- `DataLoader` auto-detects images by extension or magic bytes and falls back to CSV parsing for tabular files.
- Visualization functions create parent directories automatically when `save_path` is provided.

## Contributing
Issues and PRs are welcome. Please include a brief description, reproduction steps, and any screenshots of visual outputs.
