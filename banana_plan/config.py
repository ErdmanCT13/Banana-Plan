from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.json"
EXAMPLE_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.example.json"
SUPPORTED_MASK_TYPES = ("walls", "rooms")


@dataclass(frozen=True)
class GeminiConfig:
    api_key: str
    model: str
    temperature: float


@dataclass(frozen=True)
class PathConfig:
    output_dir: Path
    target_image: Path | None


@dataclass(frozen=True)
class MaskTargetConfig:
    enabled: bool
    exemplars_dir: Path
    prompt: str
    extraction_mode: str


@dataclass(frozen=True)
class MaskingConfig:
    saturation_threshold: int
    value_threshold: int
    chroma_threshold: int
    min_component_area: int
    morph_kernel_size: int
    color_cluster_distance: float
    color_island_area: int
    color_island_kernel_size: int


@dataclass(frozen=True)
class AppConfig:
    root_dir: Path
    gemini: GeminiConfig
    paths: PathConfig
    masks: dict[str, MaskTargetConfig]
    masking: MaskingConfig


DEFAULT_MASK_PROMPTS = {
    "walls": (
        "Given these exemplars, highlight all of the walls in this image. "
        "Be careful to only highlight the walls. Avoid accidentally highlighting "
        "windows, doors, or anything that isn't a wall. Use a solid orange fill "
        "for walls and leave everything else unchanged."
    ),
    "rooms": (
        "Given these exemplars, highlight all enclosed room interiors in this image. "
        "Highlight the usable room areas and avoid walls, doors, windows, labels, "
        "or exterior space. Fill each separate room with a distinct solid color, "
        "ensure adjacent rooms use different colors, and avoid gradients, patterns, "
        "or transparency."
    ),
}

DEFAULT_MASK_EXEMPLAR_DIRS = {
    "walls": "exemplars",
    "rooms": "exemplars/structural/rooms",
}

DEFAULT_EXTRACTION_MODES = {
    "walls": "binary",
    "rooms": "color_instances",
}


def _resolve_optional_path(root_dir: Path, raw_value: str) -> Path | None:
    if not raw_value:
        return None
    path = Path(raw_value)
    if not path.is_absolute():
        path = root_dir / path
    return path.resolve()


def _read_section(data: dict[str, Any], key: str) -> dict[str, Any]:
    value = data.get(key, {})
    if not isinstance(value, dict):
        raise ValueError(f"Config section '{key}' must be a JSON object.")
    return value


def _load_masks(
    root_dir: Path,
    data: dict[str, Any],
    prompt_data: dict[str, Any],
    paths_data: dict[str, Any],
) -> dict[str, MaskTargetConfig]:
    masks_data = _read_section(data, "masks")
    masks: dict[str, MaskTargetConfig] = {}

    for mask_type in SUPPORTED_MASK_TYPES:
        raw_mask_data = masks_data.get(mask_type)
        if raw_mask_data is None:
            raw_mask_data = {}
        if not isinstance(raw_mask_data, dict):
            raise ValueError(f"Config section 'masks.{mask_type}' must be a JSON object.")

        default_enabled = mask_type == "walls" and "masks" not in data
        legacy_exemplars_dir = str(paths_data.get("exemplars_dir", DEFAULT_MASK_EXEMPLAR_DIRS[mask_type]))
        legacy_prompt = str(prompt_data.get("instruction", DEFAULT_MASK_PROMPTS[mask_type]))
        exemplars_dir = _resolve_optional_path(
            root_dir,
            str(raw_mask_data.get("exemplars_dir", legacy_exemplars_dir if mask_type == "walls" else DEFAULT_MASK_EXEMPLAR_DIRS[mask_type])),
        )
        if exemplars_dir is None:
            raise ValueError(f"Mask '{mask_type}' must define an exemplars_dir.")

        prompt = str(raw_mask_data.get("prompt", legacy_prompt if mask_type == "walls" else DEFAULT_MASK_PROMPTS[mask_type])).strip()
        if not prompt:
            raise ValueError(f"Mask '{mask_type}' must define a prompt.")

        masks[mask_type] = MaskTargetConfig(
            enabled=bool(raw_mask_data.get("enabled", default_enabled)),
            exemplars_dir=exemplars_dir,
            prompt=prompt,
            extraction_mode=str(raw_mask_data.get("extraction_mode", DEFAULT_EXTRACTION_MODES[mask_type])).strip(),
        )

    return masks


def load_config() -> AppConfig:
    config_path = CONFIG_PATH.resolve()
    if not config_path.exists():
        raise FileNotFoundError(
            f"Missing config file at {config_path}. Copy {EXAMPLE_CONFIG_PATH.name} to {CONFIG_PATH.name} and fill it in."
        )
    root_dir = config_path.parent

    with config_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    gemini_data = _read_section(data, "gemini")
    prompt_data = _read_section(data, "prompt")
    paths_data = _read_section(data, "paths")
    masking_data = _read_section(data, "masking")
    masks = _load_masks(root_dir, data, prompt_data, paths_data)

    api_key = str(gemini_data.get("api_key", "")).strip()

    output_dir = _resolve_optional_path(root_dir, str(paths_data.get("output_dir", "outputs")))
    if output_dir is None:
        raise ValueError("paths.output_dir must be configured.")

    return AppConfig(
        root_dir=root_dir,
        gemini=GeminiConfig(
            api_key=api_key,
            model=str(gemini_data.get("model", "gemini-2.0-flash-preview-image-generation")).strip(),
            temperature=float(gemini_data.get("temperature", 0.2)),
        ),
        paths=PathConfig(
            output_dir=output_dir,
            target_image=_resolve_optional_path(root_dir, str(paths_data.get("target_image", ""))),
        ),
        masks=masks,
        masking=MaskingConfig(
            saturation_threshold=int(masking_data.get("saturation_threshold", 40)),
            value_threshold=int(masking_data.get("value_threshold", 100)),
            chroma_threshold=int(masking_data.get("chroma_threshold", 25)),
            min_component_area=int(masking_data.get("min_component_area", 100)),
            morph_kernel_size=int(masking_data.get("morph_kernel_size", 5)),
            color_cluster_distance=float(masking_data.get("color_cluster_distance", 14.0)),
            color_island_area=int(masking_data.get("color_island_area", 24)),
            color_island_kernel_size=int(masking_data.get("color_island_kernel_size", 3)),
        ),
    )
