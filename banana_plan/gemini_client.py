from __future__ import annotations

import mimetypes
from pathlib import Path

from banana_plan.config import AppConfig, MaskTargetConfig


def _guess_mime_type(path: Path) -> str:
    mime_type, _ = mimetypes.guess_type(path.name)
    return mime_type or "image/png"


def _build_prompt(config: AppConfig, mask_config: MaskTargetConfig) -> str:
    return (
        "You are performing floor plan segmentation from few-shot image exemplars.\n"
        f"Task: {mask_config.prompt}\n"
        "Return exactly one edited image.\n"
        "Keep the floor plan geometry, labels, and linework intact.\n"
        "Do not add extra decorations, text, legends, or multiple variants.\n"
        "Preserve the source image except for the requested highlighting."
    )


def generate_highlighted_floorplan(config: AppConfig, mask_type: str, target_image: Path) -> tuple[bytes, str]:
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise RuntimeError(
            "The google-genai package is required for model generation. Install requirements.txt first."
        ) from exc

    mask_config = config.masks[mask_type]
    exemplar_paths = sorted(
        path
        for path in mask_config.exemplars_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
    )
    if not exemplar_paths:
        raise RuntimeError(f"No exemplar images found in {mask_config.exemplars_dir}")
    if not config.gemini.api_key:
        raise RuntimeError("No Gemini API key configured. Set gemini.api_key in config.json.")

    parts = [types.Part.from_text(text=_build_prompt(config, mask_config))]
    for index, exemplar_path in enumerate(exemplar_paths, start=1):
        parts.append(
            types.Part.from_text(
                text=f"Few-shot exemplar {index}. Learn the highlighted region pattern from this example."
            )
        )
        parts.append(
            types.Part.from_bytes(
                data=exemplar_path.read_bytes(),
                mime_type=_guess_mime_type(exemplar_path),
            )
        )

    parts.append(types.Part.from_text(text="Target floor plan image to segment."))
    parts.append(
        types.Part.from_bytes(
            data=target_image.read_bytes(),
            mime_type=_guess_mime_type(target_image),
        )
    )

    client = genai.Client(api_key=config.gemini.api_key)
    response = client.models.generate_content(
        model=config.gemini.model,
        contents=[types.Content(role="user", parts=parts)],
        config=types.GenerateContentConfig(
            temperature=config.gemini.temperature,
            response_modalities=["TEXT", "IMAGE"],
        ),
    )

    image_bytes: bytes | None = None
    text_fragments: list[str] = []
    for candidate in response.candidates or []:
        content = getattr(candidate, "content", None)
        if not content:
            continue
        for part in content.parts or []:
            inline_data = getattr(part, "inline_data", None)
            if inline_data is not None and getattr(inline_data, "data", None):
                image_bytes = inline_data.data
                break
            text_value = getattr(part, "text", None)
            if text_value:
                text_fragments.append(text_value.strip())
        if image_bytes:
            break

    if image_bytes is None:
        extra_text = "\n".join(fragment for fragment in text_fragments if fragment)
        raise RuntimeError(f"Gemini did not return an image. Response text:\n{extra_text}")

    return image_bytes, "\n".join(fragment for fragment in text_fragments if fragment)
