from __future__ import annotations

import io
import importlib
import json
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from .schemas import InferenceRequest
from utils.dataset_profiles import (
    DEFAULT_DATASET_PROFILE,
    infer_dataset_profile_from_path,
    load_profile_inference_defaults,
    load_profile_mapping_from_base_config,
    resolve_dataset_profile_name,
)

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
RUNS_ROOT = Path(__file__).resolve().parent / "runs"
RUNS_ROOT.mkdir(parents=True, exist_ok=True)

_INFER_LOCK = threading.Lock()


def _resolve_path(value: str, workspace_root: Path) -> Path:
    p = Path(value).expanduser()
    if p.is_absolute():
        return p
    return (workspace_root / p).resolve()


def _as_workspace_rel(path: Path, workspace_root: Path) -> str:
    return path.resolve().relative_to(workspace_root.resolve()).as_posix()


def _safe_upload_name(name: str) -> str:
    base = Path(name).name.strip() or "upload"
    stem = Path(base).stem[:64] or "upload"
    suffix = Path(base).suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        suffix = ".png"
    return f"{stem}{suffix}"


def _collect_existing_files(patterns: list[str]) -> list[Path]:
    files: list[Path] = []
    seen: set[Path] = set()
    for pattern in patterns:
        for p in WORKSPACE_ROOT.glob(pattern):
            if not p.is_file():
                continue
            rp = p.resolve()
            if rp in seen:
                continue
            seen.add(rp)
            files.append(rp)
    return files


def _sort_by_mtime_desc(paths: list[Path]) -> list[Path]:
    return sorted(paths, key=lambda p: p.stat().st_mtime if p.exists() else 0.0, reverse=True)


def _list_runtime_devices() -> tuple[list[str], str]:
    default_device = "cpu"
    devices = ["cpu"]
    try:
        import torch  # Local import to keep startup lightweight if runtime changes.

        if torch.cuda.is_available():
            count = int(torch.cuda.device_count())
            cuda_devices = ["cuda"] + [f"cuda:{i}" for i in range(count)]
            devices = cuda_devices + devices
            default_device = "cuda"
    except Exception:
        pass
    return devices, default_device


def list_inference_options() -> dict[str, Any]:
    cfg_files = _sort_by_mtime_desc(_collect_existing_files(["configs/**/*.yaml"]))
    gt_files = _sort_by_mtime_desc(
        _collect_existing_files(
            [
                "Datasets/**/*gt*.json",
                "Datasets/**/*GT*.json",
                "CreateData/*gt*.json",
                "CreateData/*GT*.json",
            ]
        )
    )
    ckpt_files = _sort_by_mtime_desc(_collect_existing_files(["outputs/**/*.pt"]))

    stage1_files = [p for p in ckpt_files if "stage1" in _as_workspace_rel(p, WORKSPACE_ROOT).lower()]
    stage3_files = [p for p in ckpt_files if "stage3" in _as_workspace_rel(p, WORKSPACE_ROOT).lower()]

    base_config = WORKSPACE_ROOT / "configs" / "default.yaml"
    profile_mapping = load_profile_mapping_from_base_config(base_config) if base_config.exists() else {}
    profile_names = sorted(profile_mapping.keys())
    profile_defaults: dict[str, dict[str, Any]] = {}
    for name in profile_names:
        profile_defaults[name] = load_profile_inference_defaults(
            name,
            workspace_root=WORKSPACE_ROOT,
            mapping=profile_mapping,
        )

    devices, runtime_default_device = _list_runtime_devices()
    defaults = InferenceRequest()
    default_profile = resolve_dataset_profile_name(
        defaults.dataset_profile,
        hints=[defaults.gt_annotation_json],
        fallback=DEFAULT_DATASET_PROFILE,
    )
    profile_infer_defaults = profile_defaults.get(default_profile, {})
    default_gt = str(profile_infer_defaults.get("gt_annotation_json", defaults.gt_annotation_json))
    inferred_profile = infer_dataset_profile_from_path(default_gt)
    if inferred_profile:
        default_profile = inferred_profile

    default_device = defaults.device if defaults.device in devices else runtime_default_device
    default_stage1_ckpt = _as_workspace_rel(stage1_files[0], WORKSPACE_ROOT) if len(stage1_files) > 0 else defaults.stage1_checkpoint
    default_stage3_ckpt = _as_workspace_rel(stage3_files[0], WORKSPACE_ROOT) if len(stage3_files) > 0 else defaults.stage3_checkpoint

    merged_defaults = {
        "config": defaults.config,
        "dataset_profile": defaults.dataset_profile,
        "auto_apply_profile_defaults": defaults.auto_apply_profile_defaults,
        "gt_annotation_json": default_gt,
        "stage1_checkpoint": default_stage1_ckpt,
        "stage3_checkpoint": default_stage3_ckpt,
        "device": default_device,
        "max_new_tokens": defaults.max_new_tokens,
        "det_threshold": float(profile_infer_defaults.get("det_threshold", defaults.det_threshold)),
        "det_bbox_expand_ratio": float(profile_infer_defaults.get("det_bbox_expand_ratio", defaults.det_bbox_expand_ratio)),
        "min_face_size": int(profile_infer_defaults.get("min_face_size", defaults.min_face_size)),
        "max_faces": int(profile_infer_defaults.get("max_faces", defaults.max_faces)),
        "gate_mask_by_fake_prob": bool(profile_infer_defaults.get("gate_mask_by_fake_prob", defaults.gate_mask_by_fake_prob)),
        "mask_gate_fake_prob_threshold": float(
            profile_infer_defaults.get("mask_gate_fake_prob_threshold", defaults.mask_gate_fake_prob_threshold)
        ),
        "mask_threshold_mode": str(profile_infer_defaults.get("mask_threshold_mode", defaults.mask_threshold_mode)),
        "mask_threshold_quantile": float(
            profile_infer_defaults.get("mask_threshold_quantile", defaults.mask_threshold_quantile)
        ),
        "full_mask_threshold": float(profile_infer_defaults.get("full_mask_threshold", defaults.full_mask_threshold)),
        "image_fake_prob_threshold": float(
            profile_infer_defaults.get("image_fake_prob_threshold", defaults.image_fake_prob_threshold)
        ),
        "compare_include_gt_mask": bool(
            profile_infer_defaults.get("compare_include_gt_mask", defaults.compare_include_gt_mask)
        ),
    }

    return {
        "configs": [_as_workspace_rel(p, WORKSPACE_ROOT) for p in cfg_files],
        "gt_annotation_jsons": [_as_workspace_rel(p, WORKSPACE_ROOT) for p in gt_files],
        "stage1_checkpoints": [_as_workspace_rel(p, WORKSPACE_ROOT) for p in stage1_files],
        "stage3_checkpoints": [_as_workspace_rel(p, WORKSPACE_ROOT) for p in stage3_files],
        "devices": devices,
        "dataset_profiles": ["auto"] + profile_names,
        "profile_defaults": profile_defaults,
        "defaults": merged_defaults,
    }


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
    ]
    for fp in candidates:
        path = Path(fp)
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def _to_asset_url(path_str: str, runs_root: Path) -> str:
    p = Path(path_str)
    if not p.exists():
        return ""
    try:
        rel = p.resolve().relative_to(runs_root.resolve())
    except Exception:
        return ""
    return f"/assets/{rel.as_posix()}"


def _build_clear_face_visualization(result: dict[str, Any], run_dir: Path) -> str:
    image_path = Path(str(result.get("image", "")))
    if not image_path.exists():
        return ""

    faces = result.get("faces", [])
    canvas = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(canvas)

    font_main = _load_font(24)
    font_small = _load_font(19)

    for face in faces:
        bbox = face.get("bbox_xyxy", [])
        if not isinstance(bbox, list) or len(bbox) != 4:
            continue

        x0, y0, x1, y1 = [int(v) for v in bbox]
        label = str(face.get("stage1_pred_label", "REAL"))
        fake_prob = float(face.get("stage1_fake_prob", 0.0))
        real_prob = float(face.get("stage1_real_prob", 0.0))
        face_idx = int(face.get("face_index", 0))

        is_fake = label.upper() == "FAKE"
        color = (210, 40, 40) if is_fake else (18, 140, 84)
        fill = (248, 68, 68, 228) if is_fake else (34, 197, 94, 228)

        draw.rectangle([x0, y0, x1, y1], outline=color, width=5)

        line1 = f"Face #{face_idx}  {label}"
        line2 = f"fake={fake_prob:.3f}  real={real_prob:.3f}"

        l1_bbox = draw.textbbox((0, 0), line1, font=font_main)
        l2_bbox = draw.textbbox((0, 0), line2, font=font_small)
        tw = max(l1_bbox[2] - l1_bbox[0], l2_bbox[2] - l2_bbox[0]) + 20
        th = (l1_bbox[3] - l1_bbox[1]) + (l2_bbox[3] - l2_bbox[1]) + 18

        tx = max(2, x0)
        ty = y0 - th - 6
        if ty < 2:
            ty = min(canvas.height - th - 2, y1 + 6)

        draw.rounded_rectangle([tx, ty, tx + tw, ty + th], radius=10, fill=fill, outline=(255, 255, 255), width=2)
        draw.text((tx + 10, ty + 4), line1, fill=(255, 255, 255), font=font_main)
        draw.text((tx + 10, ty + 6 + (l1_bbox[3] - l1_bbox[1])), line2, fill=(255, 255, 255), font=font_small)

    out_dir = run_dir / "visualizations"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{image_path.stem}_pred_vis_clear.png"
    canvas.save(out_path)
    return str(out_path)


def _run_inference_core(req: InferenceRequest, *, image_path: Path, run_dir: Path, run_id: str) -> dict[str, Any]:
    config_path = _resolve_path(req.config, WORKSPACE_ROOT)
    stage1_ckpt = _resolve_path(req.stage1_checkpoint, WORKSPACE_ROOT)
    stage3_ckpt = _resolve_path(req.stage3_checkpoint, WORKSPACE_ROOT)
    gt_json = _resolve_path(req.gt_annotation_json, WORKSPACE_ROOT)

    infer_mod = importlib.import_module("scripts.infer_stage1_stage3_pure")

    state_keys = [
        "CONFIG",
        "DATASET_PROFILE",
        "APPLY_PROFILE_INFERENCE_DEFAULTS",
        "STAGE1_CHECKPOINT",
        "STAGE3_CHECKPOINT",
        "INPUT_IMAGE",
        "OUTPUT_DIR",
        "GT_ANNOTATION_JSON",
        "DEVICE",
        "MAX_NEW_TOKENS",
        "DET_THRESHOLD",
        "DET_BBOX_EXPAND_RATIO",
        "MIN_FACE_SIZE",
        "MAX_FACES",
        "COMPARE_INCLUDE_GT_MASK",
        "GATE_MASK_BY_FAKE_PROB",
        "MASK_GATE_FAKE_PROB_THRESHOLD",
        "MASK_THRESHOLD_MODE",
        "MASK_THRESHOLD_QUANTILE",
        "FULL_MASK_THRESHOLD",
        "IMAGE_FAKE_PROB_THRESHOLD",
    ]

    backup = {k: getattr(infer_mod, k) for k in state_keys}
    try:
        infer_mod.CONFIG = str(config_path)
        infer_mod.DATASET_PROFILE = str(req.dataset_profile)
        infer_mod.APPLY_PROFILE_INFERENCE_DEFAULTS = bool(req.auto_apply_profile_defaults)
        infer_mod.STAGE1_CHECKPOINT = str(stage1_ckpt)
        infer_mod.STAGE3_CHECKPOINT = str(stage3_ckpt)
        infer_mod.INPUT_IMAGE = str(image_path)
        infer_mod.OUTPUT_DIR = str(run_dir)
        infer_mod.GT_ANNOTATION_JSON = str(gt_json)
        infer_mod.DEVICE = str(req.device)

        infer_mod.MAX_NEW_TOKENS = int(req.max_new_tokens)
        infer_mod.DET_THRESHOLD = float(req.det_threshold)
        infer_mod.DET_BBOX_EXPAND_RATIO = float(req.det_bbox_expand_ratio)
        infer_mod.MIN_FACE_SIZE = int(req.min_face_size)
        infer_mod.MAX_FACES = int(req.max_faces)

        infer_mod.COMPARE_INCLUDE_GT_MASK = bool(req.compare_include_gt_mask)
        infer_mod.GATE_MASK_BY_FAKE_PROB = bool(req.gate_mask_by_fake_prob)
        infer_mod.MASK_GATE_FAKE_PROB_THRESHOLD = float(req.mask_gate_fake_prob_threshold)
        infer_mod.MASK_THRESHOLD_MODE = str(req.mask_threshold_mode)
        infer_mod.MASK_THRESHOLD_QUANTILE = float(req.mask_threshold_quantile)
        infer_mod.FULL_MASK_THRESHOLD = float(req.full_mask_threshold)
        infer_mod.IMAGE_FAKE_PROB_THRESHOLD = float(req.image_fake_prob_threshold)

        # Original script has global mutable states; serialize runs to avoid race conditions.
        with _INFER_LOCK:
            infer_mod.main()

        result_json = run_dir / f"{image_path.stem}_stage1_stage3_result.json"
        if not result_json.exists():
            raise RuntimeError(f"Result json not generated: {result_json}")

        with result_json.open("r", encoding="utf-8") as f:
            result = json.load(f)

        clear_vis_path = _build_clear_face_visualization(result, run_dir)
        if clear_vis_path:
            result["vis_path_clear"] = clear_vis_path

        for key in [
            "stage1_full_mask_path",
            "stage3_full_mask_path",
            "gt_full_mask_path",
            "vis_path",
            "vis_path_clear",
            "compare_path",
        ]:
            if key in result and result[key]:
                url = _to_asset_url(str(result[key]), RUNS_ROOT)
                if url:
                    result[f"{key}_url"] = url

        result["result_json_path"] = str(result_json)
        result["result_json_url"] = _to_asset_url(str(result_json), RUNS_ROOT)
        result["inference_runtime"] = {
            "config": str(config_path),
            "dataset_profile": str(req.dataset_profile),
            "stage1_checkpoint": str(stage1_ckpt),
            "stage3_checkpoint": str(stage3_ckpt),
            "gt_annotation_json": str(gt_json),
            "device": str(req.device),
            "max_new_tokens": int(req.max_new_tokens),
        }

        return {"run_id": run_id, "result": result}
    finally:
        for k, v in backup.items():
            setattr(infer_mod, k, v)


def run_inference(req: InferenceRequest) -> dict[str, Any]:
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    run_dir = RUNS_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    image_path = _resolve_path(req.image_path, WORKSPACE_ROOT)
    if not image_path.exists() or not image_path.is_file():
        raise FileNotFoundError(f"Input image not found: {image_path}")

    return _run_inference_core(req, image_path=image_path, run_dir=run_dir, run_id=run_id)


def run_inference_with_uploaded_image(req: InferenceRequest, *, image_bytes: bytes, filename: str) -> dict[str, Any]:
    if len(image_bytes) == 0:
        raise ValueError("Uploaded image is empty")

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    run_dir = RUNS_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # Verify image data and normalize unsupported formats.
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    upload_dir = run_dir / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    save_name = _safe_upload_name(filename)
    upload_path = upload_dir / save_name
    image.save(upload_path)

    req_with_saved_image = req.model_copy(update={"image_path": str(upload_path)})
    return _run_inference_core(req_with_saved_image, image_path=upload_path, run_dir=run_dir, run_id=run_id)
