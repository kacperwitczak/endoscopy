"""GastroNet representation exploration: sampling, patch features, PCA and galleries."""

import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.data.preprocessing import PreprocessConfig, preprocess
from src.utils.config import PROJECT_ROOT, load_config


def exploration_records(config_path, split="train", splits_path=None):
    if split not in {"train", "validation", "test", "all"}:
        raise ValueError("Unknown split")
    if split != "all":
        path = (
            Path(splits_path)
            if splits_path
            else PROJECT_ROOT / "data/splits/splits.json"
        )
        if not path.is_file():
            raise FileNotFoundError(
                "Saved splits missing; explicitly select split='all' for inventory exploration"
            )
        rows = json.loads(path.read_text(encoding="utf-8"))["splits"][split]
    else:
        inventory = PROJECT_ROOT / "data/manifests/inventory.json"
        if inventory.is_file():
            rows = json.loads(inventory.read_text(encoding="utf-8"))
            if isinstance(rows, dict):
                rows = rows["records"]
        else:
            from src.data.audit import scan

            rows = scan(load_config(config_path))
    return sorted(
        (r for r in rows if not r.get("error") and r.get("domain") in {"CE", "ENDO"}),
        key=lambda r: r["path"],
    )


def sample_records(
    records, labels_by_domain=None, per_class=2, seed=42, distinct_videos=True
):
    if isinstance(per_class, bool) or not isinstance(per_class, int) or per_class < 1:
        raise ValueError("per_class must be a positive integer")
    groups = defaultdict(list)
    for row in records:
        labels = (labels_by_domain or {}).get(row["domain"])
        if labels is None or row.get("label") in labels:
            groups[(row["domain"], row.get("label") or "unknown")].append(row)
    rng = random.Random(seed)
    chosen = []
    for key in sorted(groups):
        pool = sorted(groups[key], key=lambda r: r["path"])
        rng.shuffle(pool)
        selected, seen = [], set()
        for row in pool:
            group = row.get("patient_id") or row.get("video_id") or row["path"]
            if distinct_videos and group in seen:
                continue
            selected.append(row)
            seen.add(group)
            if len(selected) == per_class:
                break
        chosen.extend(selected)
    if not chosen:
        raise ValueError("No matching images in selected split/classes")
    return sorted(chosen, key=lambda r: (r["domain"], r.get("label") or "", r["path"]))


def prepare_input(image, size=256, geometry="pad", patch_size=16):
    if (
        isinstance(patch_size, bool)
        or not isinstance(patch_size, int)
        or patch_size < 1
    ):
        raise ValueError("Patch size must be a positive integer")
    if (
        isinstance(size, bool)
        or not isinstance(size, int)
        or size < patch_size
        or size % patch_size
    ):
        raise ValueError(f"Image size must be a positive multiple of {patch_size}")
    image = image.convert("RGB")
    if geometry == "pad":
        model_image, info = preprocess(image, PreprocessConfig(size=size))
    elif geometry == "stretch":
        model_image = image.resize((size, size), Image.Resampling.BILINEAR)
        info = {"mode": "stretch", "original_size": image.size, "size": size}
    else:
        raise ValueError("Geometry must be pad or stretch")
    tensor = torch.from_numpy(
        np.array(model_image, dtype=np.float32).transpose(2, 0, 1) / 255
    )
    tensor = (
        tensor - tensor.new_tensor([0.485, 0.456, 0.406])[:, None, None]
    ) / tensor.new_tensor([0.229, 0.224, 0.225])[:, None, None]
    return model_image, tensor, info


def valid_patches(image, patch_size=16, black_threshold=12, occupancy=0.5):
    array = np.asarray(image)
    h, w = array.shape[:2]
    if h % patch_size or w % patch_size or not 0 < occupancy <= 1:
        raise ValueError("Invalid patch grid or occupancy")
    nonblack = array.max(axis=2) > black_threshold
    fractions = nonblack.reshape(
        h // patch_size, patch_size, w // patch_size, patch_size
    ).mean(axis=(1, 3))
    return fractions >= occupancy


def unpack_features(output, height, width, patch_size=16):
    if height % patch_size or width % patch_size:
        raise ValueError("Input dimensions must be divisible by patch size")
    cls = output["x_norm_clstoken"]
    patches = output["x_norm_patchtokens"]
    extra = output.get("x_norm_regtokens")
    gh, gw = height // patch_size, width // patch_size
    if (
        patches.ndim != 3
        or patches.shape[1] != gh * gw
        or cls.shape != (patches.shape[0], patches.shape[-1])
    ):
        raise ValueError("CLS/patch feature dimensions disagree with image grid")
    if extra is None:
        extra = patches[:, :0]
    if (
        extra.ndim != 3
        or extra.shape[0] != cls.shape[0]
        or extra.shape[2] != cls.shape[1]
    ):
        raise ValueError("Register token dimensions disagree")
    values = {
        "cls": cls,
        "registers": extra,
        "patches": patches.reshape(patches.shape[0], gh, gw, patches.shape[-1]),
    }
    prenorm = output.get("x_prenorm")
    if prenorm is not None:
        start = 1 + extra.shape[1]
        if prenorm.shape != (cls.shape[0], start + gh * gw, cls.shape[-1]):
            raise ValueError("Prenorm token count includes unexpected extra tokens")
        values["prenorm_patch_norm"] = (
            prenorm[:, start:].norm(dim=-1).reshape(cls.shape[0], gh, gw)
        )
    if any(not torch.isfinite(tensor).all() for tensor in values.values()):
        raise ValueError("Nonfinite GastroNet representations")
    return {key: value.detach().float().cpu().numpy() for key, value in values.items()}


def extract_features(model, tensors, batch_size=4, device="cpu", patch_size=16):
    if batch_size < 1 or not tensors:
        raise ValueError("Nonempty inputs and positive batch size required")
    collected = defaultdict(list)
    with torch.inference_mode():
        for start in range(0, len(tensors), batch_size):
            batch = torch.stack(tensors[start : start + batch_size]).to(
                device=device, dtype=next(model.parameters()).dtype
            )
            unpacked = unpack_features(
                model.forward_features(batch),
                batch.shape[-2],
                batch.shape[-1],
                patch_size,
            )
            for key, value in unpacked.items():
                collected[key].append(value)
    return {key: np.concatenate(values) for key, values in collected.items()}


def extract_intermediate_features(
    model, tensors, indices, layers, device="cpu", patch_size=16
):
    """One forward per image for all requested layers; move results to CPU."""
    if not indices or not layers or len(set(layers)) != len(layers):
        raise ValueError("Nonempty image indices and distinct layer indices required")
    if any(not 0 <= i < len(tensors) for i in indices):
        raise ValueError("Image index outside selected sample")
    if layers != sorted(layers):
        raise ValueError(
            "Layer indices must be increasing (official output follows block order)"
        )
    parameter = next(model.parameters(), None)
    dtype = parameter.dtype if parameter is not None else torch.float32
    collected = {layer: [] for layer in layers}
    with torch.inference_mode():
        for index in indices:
            image = tensors[index]
            height, width = image.shape[-2:]
            if height % patch_size or width % patch_size:
                raise ValueError("Image size must be divisible by patch size")
            outputs = model.get_intermediate_layers(
                image.unsqueeze(0).to(device=device, dtype=dtype), n=layers
            )
            if len(outputs) != len(layers):
                raise ValueError("Model returned unexpected number of layers")
            for layer, output in zip(layers, outputs):
                if (
                    output.ndim != 3
                    or output.shape[0] != 1
                    or output.shape[1] != height // patch_size * (width // patch_size)
                ):
                    raise ValueError(
                        "Intermediate patch token dimensions disagree with input"
                    )
                if not torch.isfinite(output).all():
                    raise ValueError("Nonfinite intermediate representations")
                collected[layer].append(
                    output.detach()
                    .float()
                    .cpu()
                    .numpy()
                    .reshape(height // patch_size, width // patch_size, -1)
                )
    return {layer: np.stack(values) for layer, values in collected.items()}


def intermediate_layer_gallery(
    layer_features,
    images,
    valid,
    titles,
    indices,
    seed=42,
    rows_per_page=4,
    pca_mode="per_image",
    interpolation="nearest",
    final_features=None,
):
    """Original | layer PCA | optional final patch PCA and full CLS profile."""
    import matplotlib.pyplot as plt

    if rows_per_page < 1 or pca_mode not in {"per_image", "shared_per_layer"}:
        raise ValueError("Invalid page size or PCA mode")
    if interpolation not in {"nearest", "bilinear"}:
        raise ValueError("Invalid display interpolation")
    masks = valid[indices]
    columns = dict(layer_features)
    column_titles = {layer: f"Blok {layer} (PCA)" for layer in columns}
    cls = None
    if final_features is not None:
        patches = np.asarray(final_features["patches"])
        cls = np.asarray(final_features["cls"])
        if (
            patches.ndim != 4
            or patches.shape[:3] != valid.shape
            or cls.shape != (len(images), patches.shape[-1])
            or not np.isfinite(patches).all()
            or not np.isfinite(cls).all()
        ):
            raise ValueError("Final features disagree with image collection")
        columns["final"] = patches[indices]
        column_titles["final"] = "Finalne patche po LayerNorm (PCA)"
    colors = {}
    for layer, patches in columns.items():
        if patches.shape[:-1] != masks.shape:
            raise ValueError("Layer features disagree with selected image masks")
        if pca_mode == "shared_per_layer":
            colors[layer] = joint_patch_pca(patches, masks, seed)[0]
        else:
            colors[layer] = np.concatenate(
                [
                    joint_patch_pca(patches[i : i + 1], masks[i : i + 1], seed)[0]
                    for i in range(len(indices))
                ]
            )
    figures = []
    for start in range(0, len(indices), rows_per_page):
        stop = min(start + rows_per_page, len(indices))
        ncols = len(colors) + 1 + int(cls is not None)
        fig, axes = plt.subplots(
            stop - start,
            ncols,
            figsize=(3.2 * ncols, 3.2 * (stop - start)),
            squeeze=False,
        )
        for row, position in enumerate(range(start, stop)):
            index = indices[position]
            axes[row, 0].imshow(images[index])
            axes[row, 0].set_title(titles[index], fontsize=9)
            for ax, (layer, rgb) in zip(axes[row, 1:], colors.items()):
                ax.imshow(rgb[position], interpolation=interpolation)
                ax.set_title(column_titles[layer], fontsize=9)
            for ax in axes[row, : len(colors) + 1]:
                ax.axis("off")
            if cls is not None:
                ax = axes[row, -1]
                ax.plot(np.arange(cls.shape[-1]), cls[index], linewidth=0.6)
                ax.set_title(f"Finalny CLS po LayerNorm [{cls.shape[-1]}]", fontsize=9)
                ax.set_xlabel("Wymiar embeddingu", fontsize=8)
                ax.set_ylabel("WartoĹ›Ä‡", fontsize=8)
                ax.tick_params(labelsize=7)
        fig.tight_layout()
        figures.append(fig)
    return figures


def l2_normalize(values):
    values = np.asarray(values, dtype=np.float32)
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-12)


def tissue_patch_mean(patches, valid):
    if patches.shape[:-1] != valid.shape or np.any(valid.sum(axis=(1, 2)) == 0):
        raise ValueError(
            "Each image needs at least one valid patch; inspect black-frame filtering"
        )
    return (patches * valid[..., None]).sum(axis=(1, 2)) / valid.sum(axis=(1, 2))[
        :, None
    ]


def joint_patch_pca(patches, valid, seed=42):
    """One PCA basis and one colour scaling shared across ALL displayed images."""
    from sklearn.decomposition import PCA

    if patches.shape[:-1] != valid.shape or int(valid.sum()) < 3:
        raise ValueError("At least three valid patches required")
    normalized = l2_normalize(patches)
    pca = PCA(n_components=3, svd_solver="randomized", random_state=seed)
    pca.fit(normalized[valid])
    scores = pca.transform(normalized.reshape(-1, normalized.shape[-1])).reshape(
        *valid.shape, 3
    )
    low, high = np.percentile(scores[valid], [2, 98], axis=0)
    pca.color_limits_ = (low, high)
    colors = np.clip((scores - low) / np.maximum(high - low, 1e-8), 0, 1)
    colors[~valid] = 0
    return colors, pca


def project_patch_pca(patches, valid, pca):
    """Project another image/ROI into the SAME fitted PCA and colour scale."""
    if patches.shape[:-1] != valid.shape:
        raise ValueError("Patch grid and mask disagree")
    low, high = pca.color_limits_
    normalized = l2_normalize(patches)
    scores = pca.transform(normalized.reshape(-1, normalized.shape[-1])).reshape(
        *valid.shape, 3
    )
    colors = np.clip((scores - low) / np.maximum(high - low, 1e-8), 0, 1)
    colors[~valid] = 0
    return colors


def spatial_display(colors, valid, image, interpolation="bilinear", alpha=0.45):
    """Interpolate only the display; do not modify model tokens or metrics."""
    if colors.shape != (*valid.shape, 3) or not 0 <= alpha <= 1:
        raise ValueError("Invalid colour grid/mask or overlay alpha")
    if interpolation not in {"nearest", "bilinear"}:
        raise ValueError("Display interpolation must be nearest or bilinear")
    source = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    height, width = source.shape[:2]
    grid = (
        torch.from_numpy(np.asarray(colors, dtype=np.float32))
        .permute(2, 0, 1)
        .unsqueeze(0)
    )
    kwargs = {"align_corners": False} if interpolation == "bilinear" else {}
    resized = torch.nn.functional.interpolate(
        grid, size=(height, width), mode=interpolation, **kwargs
    )
    smooth = resized[0].permute(1, 2, 0).numpy().clip(0, 1)
    mask = torch.from_numpy(valid.astype(np.float32))[None, None]
    mask = (
        torch.nn.functional.interpolate(mask, size=(height, width), mode="nearest")[
            0, 0
        ]
        .numpy()
        .astype(bool)
    )
    smooth[~mask] = 0
    overlay = source.copy()
    overlay[mask] = (1 - alpha) * source[mask] + alpha * smooth[mask]
    return smooth, overlay


def crop_roi(image, box):
    """Crop an explicitly selected box in ORIGINAL image coordinates (0..1)."""
    if len(box) != 4 or not all(np.isfinite(v) for v in box):
        raise ValueError("ROI needs four finite relative coordinates")
    left, top, right, bottom = box
    if not 0 <= left < right <= 1 or not 0 <= top < bottom <= 1:
        raise ValueError("ROI must lie inside image and have positive area")
    pixels = (
        int(left * image.width),
        int(top * image.height),
        int(np.ceil(right * image.width)),
        int(np.ceil(bottom * image.height)),
    )
    return image.crop(pixels), pixels


def patch_similarity(source, target, row, col):
    if source.ndim != 3 or target.ndim != 3 or source.shape[-1] != target.shape[-1]:
        raise ValueError("Matching HxWxD patch representations required")
    if not 0 <= row < source.shape[0] or not 0 <= col < source.shape[1]:
        raise ValueError("Selected patch lies outside the image grid")
    query = l2_normalize(source[row, col])
    return np.einsum("hwd,d->hw", l2_normalize(target), query)


def nearest_indices(
    embeddings, records, query, k=5, domain=None, exclude_same_video=True
):
    if len(embeddings) != len(records) or not 0 <= query < len(records) or k < 1:
        raise ValueError("Invalid retrieval inputs")
    embeddings = l2_normalize(embeddings)
    scores = embeddings @ embeddings[query]
    candidates = []
    source = records[query]
    for i, row in enumerate(records):
        if (
            i == query
            or row["path"] == source["path"]
            or (domain and row["domain"] != domain)
        ):
            continue
        if source.get("pixel_sha256") and source["pixel_sha256"] == row.get(
            "pixel_sha256"
        ):
            continue
        same_video = (
            source.get("video_id")
            and source["video_id"] == row.get("video_id")
            and source["domain"] == row["domain"]
        )
        same_patient = source.get("patient_id") and source["patient_id"] == row.get(
            "patient_id"
        )
        if exclude_same_video and (same_video or same_patient):
            continue
        candidates.append(i)
    indices = sorted(candidates, key=lambda i: (-float(scores[i]), records[i]["path"]))[
        :k
    ]
    return [(i, float(scores[i])) for i in indices]
