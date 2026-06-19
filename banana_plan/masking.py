from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

import cv2
import numpy as np

from banana_plan.config import MaskTargetConfig, MaskingConfig


@dataclass(frozen=True)
class MaskArtifacts:
    output_dir: Path
    highlighted_image: Path
    base_floorplan: Path
    highlight_mask: Path
    color_mask_preview: Path
    masked_region: Path
    masked_region_rgba: Path
    crop_preview: Path | None
    overlay_preview: Path
    instance_preview: Path | None
    instances_dir: Path | None
    instance_manifest: Path | None


@dataclass(frozen=True)
class MaskInstance:
    mask: np.ndarray
    area: int
    preview_color_bgr: tuple[int, int, int]


def _load_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Unable to read image at {path}")
    return image


def _normalize_kernel_size(raw_size: int) -> int:
    size = max(1, raw_size)
    if size % 2 == 0:
        size += 1
    return size


def _connected_components(mask: np.ndarray) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    component_mask = (mask > 0).astype(np.uint8)
    return cv2.connectedComponentsWithStats(component_mask, connectivity=8)


def _filter_small_components(mask: np.ndarray, min_component_area: int) -> np.ndarray:
    num_labels, labels, stats, _ = _connected_components(mask)
    filtered = np.zeros(mask.shape, dtype=np.uint8)
    for index in range(1, num_labels):
        area = int(stats[index, cv2.CC_STAT_AREA])
        if area >= min_component_area:
            filtered[labels == index] = 255
    return filtered


def _extract_raw_highlight_mask(image_bgr: np.ndarray, config: MaskingConfig) -> np.ndarray:
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    chroma = np.max(image_bgr, axis=2) - np.min(image_bgr, axis=2)

    return (
        ((saturation >= config.saturation_threshold) | (chroma >= config.chroma_threshold))
        & (value >= config.value_threshold)
    ).astype(np.uint8) * 255


def _color_bin_keys(image_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    hue_bins = (hsv[:, :, 0] // 16).astype(np.int32)
    sat_bins = (hsv[:, :, 1] // 64).astype(np.int32)
    val_bins = (hsv[:, :, 2] // 64).astype(np.int32)
    return hue_bins * 10_000 + sat_bins * 100 + val_bins


def _clean_mask(mask: np.ndarray, config: MaskingConfig) -> np.ndarray:
    kernel_size = _normalize_kernel_size(config.morph_kernel_size)
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)
    return _filter_small_components(cleaned, config.min_component_area)


def extract_highlight_mask(image_bgr: np.ndarray, config: MaskingConfig) -> np.ndarray:
    raw_mask = _extract_raw_highlight_mask(image_bgr, config)
    return _clean_mask(raw_mask, config)


def _component_instances(
    mask: np.ndarray,
    min_component_area: int,
    preview_color_bgr: tuple[int, int, int],
) -> list[MaskInstance]:
    num_labels, labels, stats, _ = _connected_components(mask)
    instances: list[MaskInstance] = []
    for index in range(1, num_labels):
        area = int(stats[index, cv2.CC_STAT_AREA])
        if area < min_component_area:
            continue
        instance_mask = np.zeros(mask.shape, dtype=np.uint8)
        instance_mask[labels == index] = 255
        instances.append(
            MaskInstance(
                mask=instance_mask,
                area=area,
                preview_color_bgr=preview_color_bgr,
            )
        )
    return instances


def _median_bgr(image_bgr: np.ndarray, mask: np.ndarray) -> tuple[int, int, int]:
    pixels = image_bgr[mask > 0]
    if pixels.size == 0:
        return (0, 140, 255)
    median = np.median(pixels, axis=0)
    return tuple(int(channel) for channel in median)


def _assign_color_clusters(image_bgr: np.ndarray, foreground_mask: np.ndarray, config: MaskingConfig) -> np.ndarray:
    foreground = foreground_mask > 0
    labels = np.full(foreground_mask.shape, -1, dtype=np.int32)
    if not np.any(foreground):
        return labels

    color_keys = _color_bin_keys(image_bgr)
    lab_image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    unique_keys = np.unique(color_keys[foreground])
    bins: list[tuple[int, int, np.ndarray]] = []
    for color_key in unique_keys:
        bin_mask = foreground & (color_keys == int(color_key))
        bins.append((int(color_key), int(np.count_nonzero(bin_mask)), np.median(lab_image[bin_mask], axis=0)))

    bins.sort(key=lambda item: item[1], reverse=True)
    cluster_centers: list[np.ndarray] = []
    cluster_weights: list[int] = []
    key_to_cluster: dict[int, int] = {}

    for color_key, pixel_count, representative_lab in bins:
        best_cluster_index: int | None = None
        best_distance: float | None = None
        for cluster_index, center in enumerate(cluster_centers):
            distance = float(np.linalg.norm(representative_lab - center))
            if distance > config.color_cluster_distance:
                continue
            if best_distance is None or distance < best_distance:
                best_cluster_index = cluster_index
                best_distance = distance

        if best_cluster_index is None:
            key_to_cluster[color_key] = len(cluster_centers)
            cluster_centers.append(representative_lab.copy())
            cluster_weights.append(pixel_count)
            continue

        key_to_cluster[color_key] = best_cluster_index
        total_weight = cluster_weights[best_cluster_index] + pixel_count
        cluster_centers[best_cluster_index] = (
            (cluster_centers[best_cluster_index] * cluster_weights[best_cluster_index])
            + (representative_lab * pixel_count)
        ) / total_weight
        cluster_weights[best_cluster_index] = total_weight

    for color_key, cluster_index in key_to_cluster.items():
        labels[foreground & (color_keys == color_key)] = cluster_index

    return labels


def _merge_small_color_islands(labels: np.ndarray, foreground_mask: np.ndarray, config: MaskingConfig) -> np.ndarray:
    if config.color_island_area <= 0:
        return labels

    cleaned = labels.copy()
    kernel_size = _normalize_kernel_size(config.color_island_kernel_size)
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    foreground = foreground_mask > 0
    cluster_ids = [int(cluster_id) for cluster_id in np.unique(cleaned[foreground]) if cluster_id >= 0]

    for cluster_id in cluster_ids:
        cluster_mask = ((cleaned == cluster_id) & foreground).astype(np.uint8)
        num_labels, component_labels, stats, _ = cv2.connectedComponentsWithStats(cluster_mask, connectivity=8)
        for component_index in range(1, num_labels):
            area = int(stats[component_index, cv2.CC_STAT_AREA])
            if area > config.color_island_area:
                continue

            component_mask = component_labels == component_index
            border_mask = cv2.dilate(component_mask.astype(np.uint8), kernel, iterations=1) > 0
            neighbor_labels = cleaned[border_mask & foreground & ~component_mask]
            neighbor_labels = neighbor_labels[neighbor_labels >= 0]
            if neighbor_labels.size == 0:
                continue

            neighbor_ids, neighbor_counts = np.unique(neighbor_labels, return_counts=True)
            replacement_cluster = int(neighbor_ids[np.argmax(neighbor_counts)])
            cleaned[component_mask] = replacement_cluster

    return cleaned


def extract_mask_instances(
    image_bgr: np.ndarray,
    masking_config: MaskingConfig,
    mask_config: MaskTargetConfig,
) -> list[MaskInstance]:
    foreground_mask = extract_highlight_mask(image_bgr, masking_config)
    if not np.any(foreground_mask):
        return []

    if mask_config.extraction_mode == "binary":
        return _component_instances(foreground_mask, masking_config.min_component_area, (0, 140, 255))

    if mask_config.extraction_mode != "color_instances":
        raise RuntimeError(f"Unsupported extraction mode '{mask_config.extraction_mode}'.")

    color_labels = _assign_color_clusters(image_bgr, foreground_mask, masking_config)
    color_labels = _merge_small_color_islands(color_labels, foreground_mask, masking_config)

    instances: list[MaskInstance] = []
    for color_key in np.unique(color_labels[foreground_mask > 0]):
        if int(color_key) < 0:
            continue
        color_mask = np.zeros_like(foreground_mask)
        color_mask[(foreground_mask > 0) & (color_labels == int(color_key))] = 255
        instances.extend(
            _component_instances(
                color_mask,
                masking_config.min_component_area,
                _median_bgr(image_bgr, color_mask),
            )
        )

    if instances:
        return instances

    return _component_instances(foreground_mask, masking_config.min_component_area, (0, 140, 255))


def _merge_instances(mask_shape: tuple[int, int], instances: list[MaskInstance]) -> np.ndarray:
    merged = np.zeros(mask_shape, dtype=np.uint8)
    for instance in instances:
        merged[instance.mask > 0] = 255
    return merged


def _build_rgba_region(base_image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    rgba = cv2.cvtColor(base_image, cv2.COLOR_BGR2BGRA)
    rgba[:, :, 3] = mask
    return rgba


def _build_color_mask(mask_shape: tuple[int, int], instances: list[MaskInstance]) -> np.ndarray:
    color_mask = np.zeros((*mask_shape, 3), dtype=np.uint8)
    for instance in instances:
        color_mask[instance.mask > 0] = instance.preview_color_bgr
    return color_mask


def _build_overlay_preview(base_image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    overlay = base_image.copy()
    overlay[mask > 0] = (0, 140, 255)
    return cv2.addWeighted(base_image, 0.55, overlay, 0.45, 0)


def _build_instance_preview(base_image: np.ndarray, instances: list[MaskInstance]) -> np.ndarray:
    overlay = base_image.copy()
    for instance in instances:
        overlay[instance.mask > 0] = instance.preview_color_bgr
    return cv2.addWeighted(base_image, 0.4, overlay, 0.6, 0)


def _mask_bounding_box(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    points = cv2.findNonZero(mask)
    if points is None:
        return None
    x, y, width, height = cv2.boundingRect(points)
    return x, y, width, height


def save_mask_artifacts(
    highlighted_image_path: Path,
    output_dir: Path,
    masking_config: MaskingConfig,
    mask_config: MaskTargetConfig,
    target_image_path: Path | None = None,
) -> MaskArtifacts:
    output_dir.mkdir(parents=True, exist_ok=True)

    highlighted_image = _load_image(highlighted_image_path)
    base_image = highlighted_image
    if target_image_path is not None:
        candidate = _load_image(target_image_path)
        if candidate.shape[:2] == highlighted_image.shape[:2]:
            base_image = candidate

    instances = extract_mask_instances(highlighted_image, masking_config, mask_config)
    mask = _merge_instances(highlighted_image.shape[:2], instances)
    color_mask_preview = _build_color_mask(highlighted_image.shape[:2], instances)
    masked_region = cv2.bitwise_and(base_image, base_image, mask=mask)
    masked_region_rgba = _build_rgba_region(base_image, mask)
    overlay_preview = _build_overlay_preview(base_image, mask)
    instance_preview = _build_instance_preview(base_image, instances) if instances else None

    base_floorplan_path = output_dir / "base_floorplan.png"
    legacy_black_white_path = output_dir / "black_white_floorplan.png"
    mask_path = output_dir / "highlight_mask.png"
    color_mask_preview_path = output_dir / "color_mask_preview.png"
    masked_region_path = output_dir / "masked_region.png"
    masked_region_rgba_path = output_dir / "masked_region_rgba.png"
    overlay_preview_path = output_dir / "overlay_preview.png"
    instance_preview_path = output_dir / "instance_preview.png"
    instances_dir = output_dir / "instances"
    instance_manifest_path = instances_dir / "manifest.json"

    if legacy_black_white_path.exists():
        legacy_black_white_path.unlink()

    cv2.imwrite(str(base_floorplan_path), base_image)
    cv2.imwrite(str(mask_path), mask)
    cv2.imwrite(str(color_mask_preview_path), color_mask_preview)
    cv2.imwrite(str(masked_region_path), masked_region)
    cv2.imwrite(str(masked_region_rgba_path), masked_region_rgba)
    cv2.imwrite(str(overlay_preview_path), overlay_preview)
    if instance_preview is not None:
        cv2.imwrite(str(instance_preview_path), instance_preview)

    if instances:
        instances_dir.mkdir(parents=True, exist_ok=True)
        manifest: list[dict[str, object]] = []
        for index, instance in enumerate(instances, start=1):
            stem = f"instance_{index:03d}"
            instance_mask_path = instances_dir / f"{stem}_mask.png"
            instance_region_path = instances_dir / f"{stem}_region.png"
            instance_rgba_path = instances_dir / f"{stem}_rgba.png"

            instance_region = cv2.bitwise_and(base_image, base_image, mask=instance.mask)
            instance_rgba = _build_rgba_region(base_image, instance.mask)

            cv2.imwrite(str(instance_mask_path), instance.mask)
            cv2.imwrite(str(instance_region_path), instance_region)
            cv2.imwrite(str(instance_rgba_path), instance_rgba)

            manifest.append(
                {
                    "id": stem,
                    "area": instance.area,
                    "preview_color_bgr": list(instance.preview_color_bgr),
                    "mask": instance_mask_path.name,
                    "region": instance_region_path.name,
                    "rgba": instance_rgba_path.name,
                }
            )
        instance_manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    else:
        instances_dir = None
        instance_manifest_path = None
        instance_preview_path = None

    crop_preview_path: Path | None = None
    bbox = _mask_bounding_box(mask)
    if bbox is not None:
        x, y, width, height = bbox
        crop = masked_region[max(y - 8, 0) : y + height + 8, max(x - 8, 0) : x + width + 8]
        crop_preview_path = output_dir / "masked_region_crop.png"
        cv2.imwrite(str(crop_preview_path), crop)

    return MaskArtifacts(
        output_dir=output_dir,
        highlighted_image=highlighted_image_path,
        base_floorplan=base_floorplan_path,
        highlight_mask=mask_path,
        color_mask_preview=color_mask_preview_path,
        masked_region=masked_region_path,
        masked_region_rgba=masked_region_rgba_path,
        crop_preview=crop_preview_path,
        overlay_preview=overlay_preview_path,
        instance_preview=instance_preview_path,
        instances_dir=instances_dir,
        instance_manifest=instance_manifest_path,
    )
