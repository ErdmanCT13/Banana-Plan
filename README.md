# Banana Plan

PoC for few-shot floor plan segmentation using Gemini image generation plus OpenCV-based mask extraction.

## What It Does

The pipeline uses the images in [`exemplars`](./exemplars) as few-shot examples for Gemini. The model is asked to return a version of the target floor plan with the desired region highlighted. OpenCV then:

- extracts the highlighted region into a binary mask
- preserves the original base floor plan separately
- exports the isolated masked region as both RGB and transparent PNG artifacts

## Config

Edit [`config.json`](./config.json) to set:

- Gemini API key and model settings
- per-mask exemplar directories, prompts, enabled flags, and extraction modes
- input and output paths
- OpenCV thresholds for highlight extraction
- room-color clustering and small-island cleanup thresholds for `color_instances`

The repo also includes [`config.example.json`](./config.example.json) as a template you can copy after cloning.

## Usage

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Create your local config from the example:

```powershell
Copy-Item config.example.json config.json
```

Then edit `config.json` and set `gemini.api_key`.

Run the full few-shot flow:

```powershell
python run_segmentation.py --target path\to\target-floorplan.png
```

If `paths.target_image` is already set in `config.json`, you can also just run:

```powershell
python run_segmentation.py
```

Run a single configured mask type:

```powershell
python run_segmentation.py --mask-type rooms
```

## Output

Each run writes artifacts under a fresh timestamped directory such as `outputs/<image-name>_20260411_173500/`. Inside that run directory, each enabled mask type gets its own subdirectory such as `rooms/` or `walls/`, and the run root also includes:

- `combined_highlight_mask.png`
- `combined_highlight_mask_binary.png`
- `combined_overlay_preview.png`

Each mask-type subdirectory includes:

- `model_highlighted.png`
- `base_floorplan.png`
- `highlight_mask.png`
- `color_mask_preview.png`
- `masked_region.png`
- `masked_region_rgba.png`
- `overlay_preview.png`
- `instance_preview.png` when instance extraction is enabled
- `instances/` with per-instance masks, regions, RGBA exports, and `manifest.json` when instance extraction is enabled
- `masked_region_crop.png` when a valid mask is found
