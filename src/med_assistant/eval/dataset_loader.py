"""Dataset loaders for synthetic cases and optional public MedMNIST/BreakHis image folders."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from med_assistant.domain.schemas import CaseInput, ImageModalityType

_IMAGE_GEN_VERSION = "v2_realistic_synthetic"


def _draw_base_chest_xray(rng: np.random.Generator) -> Image.Image:
    """Create a recognizable synthetic PA chest X-ray silhouette (ribs, spine, dark lungs, heart)."""
    img = Image.new("RGB", (224, 224), color=(18, 20, 24))
    draw = ImageDraw.Draw(img)

    # Outer thoracic soft-tissue contour
    draw.rounded_rectangle([18, 16, 206, 212], radius=40, fill=(85, 90, 98))

    # Right and left radiolucent (dark) lung fields
    draw.ellipse([32, 30, 104, 182], fill=(26, 30, 36))
    draw.ellipse([120, 30, 192, 182], fill=(26, 30, 36))

    # Mediastinum / vertebral spine column & cardiac silhouette
    draw.rectangle([103, 20, 121, 195], fill=(135, 140, 148))
    draw.ellipse([92, 110, 152, 184], fill=(145, 150, 158))

    # Diaphragm domes
    draw.pieslice([24, 158, 112, 225], start=180, end=360, fill=(115, 120, 128))
    draw.pieslice([112, 162, 200, 225], start=180, end=360, fill=(115, 120, 128))

    # Subtle horizontal rib arcs across both lungs
    for y in range(42, 162, 20):
        draw.arc([34, y, 104, y + 18], start=190, end=350, fill=(62, 66, 74), width=2)
        draw.arc([120, y, 190, y + 18], start=190, end=350, fill=(62, 66, 74), width=2)

    blurred = img.filter(ImageFilter.GaussianBlur(radius=1.4))
    arr = np.asarray(blurred, dtype=np.float32) / 255.0
    arr += rng.normal(0.0, 0.015, size=arr.shape).astype(np.float32)
    arr = np.clip(arr, 0.0, 1.0)
    return Image.fromarray(np.uint8(arr * 255))


def ensure_synthetic_sample_images(
    output_dir: Path = Path("data/sample_images"),
    force_regenerate: bool = False,
) -> dict[str, Path]:
    """Generate recognizable synthetic X-ray and H&E histology PNGs for educational demo."""
    output_dir.mkdir(parents=True, exist_ok=True)
    version_marker = output_dir / ".image_version"
    needs_regen = force_regenerate or (
        not version_marker.exists()
        or version_marker.read_text(encoding="utf-8").strip() != _IMAGE_GEN_VERSION
    )

    rng = np.random.default_rng(42)
    paths: dict[str, Path] = {}

    # 1. Normal Chest X-ray: clear symmetrical dark lung fields
    xray_norm = output_dir / "synthetic_xray_normal.png"
    if needs_regen or not xray_norm.exists():
        norm_img = _draw_base_chest_xray(rng)
        norm_img.save(xray_norm)
    paths["normal_xray"] = xray_norm

    # 2. Pneumonia Opacity Chest X-ray: focal cloudy consolidation in right mid/lower lung zone
    xray_pneu = output_dir / "synthetic_xray_pneumonia.png"
    if needs_regen or not xray_pneu.exists():
        pneu_img = _draw_base_chest_xray(rng)
        overlay = Image.new("RGB", (224, 224), color=(0, 0, 0))
        odraw = ImageDraw.Draw(overlay)
        # Bright patchy consolidation inside right lung field (x: 40..98, y: 78..148)
        odraw.ellipse([42, 82, 98, 146], fill=(185, 190, 195))
        odraw.ellipse([50, 96, 92, 136], fill=(225, 228, 232))
        overlay = overlay.filter(ImageFilter.GaussianBlur(radius=7.0))
        arr_base = np.asarray(pneu_img, dtype=np.float32)
        arr_ov = np.asarray(overlay, dtype=np.float32)
        combined = np.clip(arr_base + 0.85 * arr_ov, 0, 255).astype(np.uint8)
        Image.fromarray(combined).save(xray_pneu)
    paths["pneumonia_xray"] = xray_pneu

    # 3. Histology Malignant-like: H&E pink stroma with dense pleomorphic dark-purple nuclei clusters
    hist_mal = output_dir / "synthetic_histology_malignant.png"
    if needs_regen or not hist_mal.exists():
        hist_img = Image.new("RGB", (224, 224), color=(232, 182, 208))
        hdraw = ImageDraw.Draw(hist_img)
        # Fibrous stromal streaks
        for _ in range(25):
            x0, y0 = int(rng.integers(0, 200)), int(rng.integers(0, 200))
            hdraw.line(
                [x0, y0, x0 + int(rng.integers(15, 45)), y0 + int(rng.integers(-20, 20))],
                fill=(218, 150, 188),
                width=3,
            )
        # Hyperchromatic irregular nuclear clusters (central tumor nest + scattered atypia)
        for _ in range(140):
            cx = int(np.clip(rng.normal(112, 38), 16, 208))
            cy = int(np.clip(rng.normal(112, 38), 16, 208))
            rx = int(rng.integers(4, 10))
            ry = int(rng.integers(4, 9))
            hdraw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(72, 24, 108))
            hdraw.ellipse([cx - 2, cy - 2, cx + 2, cy + 2], fill=(42, 10, 68))

        hist_img = hist_img.filter(ImageFilter.GaussianBlur(radius=0.6))
        hist_img.save(hist_mal)
    paths["malignant_histology"] = hist_mal

    if needs_regen:
        version_marker.write_text(_IMAGE_GEN_VERSION, encoding="utf-8")

    return paths


def load_medmnist_eval_manifest(
    manifest_path: Path = Path("data/medmnist/medmnist_eval_manifest.json"),
) -> dict | None:
    """Load held-out MedMNIST CNN evaluation metadata if available."""
    if not manifest_path.exists():
        return None
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def load_synthetic_cases(
    cases_path: Path = Path("data/sample_synthetic_cases.json"),
    images_dir: Path = Path("data/sample_images"),
) -> list[CaseInput]:
    """Load explicitly labeled MedMNIST/BreakHis/synthetic cases and ensure fallback images exist."""
    ensure_synthetic_sample_images(images_dir)
    raw = json.loads(cases_path.read_text(encoding="utf-8"))
    cases = [CaseInput(**item) for item in raw]
    # If a public MedMNIST/BreakHis file isn't downloaded on a fresh clone, fall back to synthetic PNG
    fallback_map = ensure_synthetic_sample_images(images_dir)
    for c in cases:
        if c.image_path and not Path(c.image_path).exists():
            if c.image_modality == ImageModalityType.HISTOLOGY:
                c.image_path = str(fallback_map["malignant_histology"])
            elif c.ground_truth_image_label == "pneumonia_opacity":
                c.image_path = str(fallback_map["pneumonia_xray"])
            else:
                c.image_path = str(fallback_map["normal_xray"])
    return cases


def load_public_image_folder(
    folder: Path, modality: ImageModalityType, limit: int = 20
) -> list[CaseInput]:
    """Optional loader for MedMNIST/BreakHis images organized as <folder>/<label>/*.png."""
    cases: list[CaseInput] = []
    if not folder.exists():
        return cases
    for label_dir in sorted(folder.iterdir()):
        if not label_dir.is_dir():
            continue
        for img_file in sorted(label_dir.glob("*"))[:limit]:
            if img_file.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
                continue
            cases.append(
                CaseInput(
                    case_id=f"public_{label_dir.name}_{img_file.stem}",
                    title=f"Public {modality.value} sample ({label_dir.name})",
                    is_synthetic=True,
                    synthetic_label="PUBLIC_DATASET_NON_PAIRED_IMAGE",
                    image_path=str(img_file),
                    image_modality=modality,
                    ground_truth_image_label=label_dir.name.lower(),
                )
            )
    return cases
