from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from banana_plan.config import AppConfig, SUPPORTED_MASK_TYPES, load_config
from banana_plan.gemini_client import generate_highlighted_floorplan
from banana_plan.masking import MaskArtifacts, save_mask_artifacts


def _resolve_override(root_dir: Path, raw_path: str | None) -> Path | None:
    if not raw_path:
        return None
    path = Path(raw_path)
    if not path.is_absolute():
        path = root_dir / path
    return path.resolve()


def _create_run_dir(config: AppConfig, target_image: Path) -> Path:
    safe_name = target_image.stem.lower().replace(" ", "_")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = config.paths.output_dir / f"{safe_name}_{timestamp}"
    suffix = 1
    while candidate.exists():
        candidate = config.paths.output_dir / f"{safe_name}_{timestamp}_{suffix}"
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def _write_generated_image(config: AppConfig, mask_type: str, target_image: Path, output_dir: Path) -> tuple[Path, str]:
    image_bytes, response_text = generate_highlighted_floorplan(config, mask_type, target_image)
    output_dir.mkdir(parents=True, exist_ok=True)
    generated_path = output_dir / "model_highlighted.png"
    generated_path.write_bytes(image_bytes)

    if response_text:
        (output_dir / "model_response.txt").write_text(response_text, encoding="utf-8")

    return generated_path, response_text


def _print_summary(artifacts: MaskArtifacts) -> None:
    print("Artifacts written:")
    print(f"  highlighted image: {artifacts.highlighted_image}")
    print(f"  base floor plan: {artifacts.base_floorplan}")
    print(f"  highlight mask: {artifacts.highlight_mask}")
    print(f"  color mask preview: {artifacts.color_mask_preview}")
    print(f"  masked region: {artifacts.masked_region}")
    print(f"  masked region with alpha: {artifacts.masked_region_rgba}")
    print(f"  overlay preview: {artifacts.overlay_preview}")
    if artifacts.instance_preview is not None:
        print(f"  instance preview: {artifacts.instance_preview}")
    if artifacts.instances_dir is not None:
        print(f"  instances dir: {artifacts.instances_dir}")
    if artifacts.instance_manifest is not None:
        print(f"  instance manifest: {artifacts.instance_manifest}")
    if artifacts.crop_preview is not None:
        print(f"  cropped preview: {artifacts.crop_preview}")


def _load_color_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Unable to read image at {path}")
    return image


def _write_combined_mask(
    run_dir: Path,
    color_masks: list[np.ndarray],
    base_image: np.ndarray | None,
) -> tuple[Path | None, Path | None, Path | None]:
    if not color_masks:
        return None, None, None

    combined_binary_mask = np.zeros(color_masks[0].shape[:2], dtype=np.uint8)
    combined_color_mask = np.zeros_like(color_masks[0])
    for color_mask in color_masks:
        occupied = np.any(color_mask > 0, axis=2)
        combined_binary_mask[occupied] = 255
        combined_color_mask[occupied] = color_mask[occupied]

    combined_mask_path = run_dir / "combined_highlight_mask.png"
    combined_binary_path = run_dir / "combined_highlight_mask_binary.png"
    cv2.imwrite(str(combined_mask_path), combined_color_mask)
    cv2.imwrite(str(combined_binary_path), combined_binary_mask)

    combined_overlay_path: Path | None = None
    if base_image is not None and base_image.shape[:2] == combined_color_mask.shape[:2]:
        overlay = base_image.copy()
        occupied = np.any(combined_color_mask > 0, axis=2)
        overlay[occupied] = combined_color_mask[occupied]
        combined_overlay = cv2.addWeighted(base_image, 0.55, overlay, 0.45, 0)
        combined_overlay_path = run_dir / "combined_overlay_preview.png"
        cv2.imwrite(str(combined_overlay_path), combined_overlay)

    return combined_mask_path, combined_binary_path, combined_overlay_path


def _resolve_mask_types(config: AppConfig, raw_mask_type: str | None) -> list[str]:
    enabled_mask_types = [mask_type for mask_type in SUPPORTED_MASK_TYPES if config.masks[mask_type].enabled]
    if raw_mask_type is None or raw_mask_type == "all":
        if not enabled_mask_types:
            raise RuntimeError("No mask types are enabled in config.json.")
        return enabled_mask_types

    if raw_mask_type not in config.masks:
        raise RuntimeError(f"Unsupported mask type '{raw_mask_type}'.")
    if not config.masks[raw_mask_type].enabled:
        raise RuntimeError(f"Mask type '{raw_mask_type}' is disabled in config.json.")
    return [raw_mask_type]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Few-shot floor plan segmentation PoC using Gemini image generation plus OpenCV mask extraction."
    )
    parser.add_argument("--target", help="Override the target image path from config.")
    parser.add_argument(
        "--mask-type",
        choices=[*SUPPORTED_MASK_TYPES, "all"],
        help="Run one enabled mask type or all enabled mask types from config.",
    )
    args = parser.parse_args()

    config = load_config()
    target_image = _resolve_override(config.root_dir, args.target) or config.paths.target_image
    if target_image is None:
        raise RuntimeError("A target image is required. Set paths.target_image or pass --target.")
    mask_types = _resolve_mask_types(config, args.mask_type)
    run_dir = _create_run_dir(config, target_image)
    combined_masks: list[np.ndarray] = []
    combined_base_image: np.ndarray | None = None

    for mask_type in mask_types:
        mask_output_dir = run_dir / mask_type
        highlighted_image, _ = _write_generated_image(config, mask_type, target_image, mask_output_dir)

        artifacts = save_mask_artifacts(
            highlighted_image_path=highlighted_image,
            output_dir=mask_output_dir,
            masking_config=config.masking,
            mask_config=config.masks[mask_type],
            target_image_path=target_image,
        )
        combined_masks.append(_load_color_image(artifacts.color_mask_preview))
        if combined_base_image is None:
            combined_base_image = _load_color_image(artifacts.base_floorplan)
        print(f"\nMask type: {mask_type}")
        _print_summary(artifacts)

    combined_mask_path, combined_binary_path, combined_overlay_path = _write_combined_mask(
        run_dir,
        combined_masks,
        combined_base_image,
    )
    print(f"\nRun directory: {run_dir}")
    if combined_mask_path is not None:
        print(f"Combined mask: {combined_mask_path}")
    if combined_binary_path is not None:
        print(f"Combined binary mask: {combined_binary_path}")
    if combined_overlay_path is not None:
        print(f"Combined overlay preview: {combined_overlay_path}")


if __name__ == "__main__":
    main()
