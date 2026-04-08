from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .schemas import InferenceRequest
from .service import RUNS_ROOT, list_inference_options, run_inference_with_uploaded_image

BACKEND_ROOT = Path(__file__).resolve().parent
FRONTEND_ROOT = BACKEND_ROOT.parent / "frontend"

app = FastAPI(title="Stage1+Stage3 Forensics Demo API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/options")
def options() -> dict:
    try:
        return list_inference_options()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/infer")
async def infer(
    image: UploadFile = File(...),
    config: str = Form("configs/default.yaml"),
    dataset_profile: str = Form("auto"),
    auto_apply_profile_defaults: bool = Form(False),
    stage1_checkpoint: str = Form("outputs/stage1-3/stage1_best.pt"),
    stage3_checkpoint: str = Form("outputs/stage3/stage3_best.pt"),
    gt_annotation_json: str = Form("Datasets/Openforensics/Test-Dev_gt.json"),
    device: str = Form("cuda"),
    max_new_tokens: int = Form(192),
    det_threshold: float = Form(0.9),
    det_bbox_expand_ratio: float = Form(0.0),
    min_face_size: int = Form(40),
    max_faces: int = Form(16),
    gate_mask_by_fake_prob: bool = Form(True),
    mask_gate_fake_prob_threshold: float = Form(0.5),
    mask_threshold_mode: str = Form("fixed"),
    mask_threshold_quantile: float = Form(0.4),
    full_mask_threshold: float = Form(0.5),
    image_fake_prob_threshold: float = Form(0.5),
    compare_include_gt_mask: bool = Form(True),
) -> dict:
    try:
        req = InferenceRequest(
            image_path="",
            config=config,
            dataset_profile=dataset_profile,
            auto_apply_profile_defaults=auto_apply_profile_defaults,
            stage1_checkpoint=stage1_checkpoint,
            stage3_checkpoint=stage3_checkpoint,
            gt_annotation_json=gt_annotation_json,
            device=device,
            max_new_tokens=max_new_tokens,
            det_threshold=det_threshold,
            det_bbox_expand_ratio=det_bbox_expand_ratio,
            min_face_size=min_face_size,
            max_faces=max_faces,
            gate_mask_by_fake_prob=gate_mask_by_fake_prob,
            mask_gate_fake_prob_threshold=mask_gate_fake_prob_threshold,
            mask_threshold_mode=mask_threshold_mode,
            mask_threshold_quantile=mask_threshold_quantile,
            full_mask_threshold=full_mask_threshold,
            image_fake_prob_threshold=image_fake_prob_threshold,
            compare_include_gt_mask=compare_include_gt_mask,
        )
        image_bytes = await image.read()
        return run_inference_with_uploaded_image(req, image_bytes=image_bytes, filename=image.filename or "upload.png")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


app.mount("/assets", StaticFiles(directory=str(RUNS_ROOT)), name="assets")
app.mount("/", StaticFiles(directory=str(FRONTEND_ROOT), html=True), name="frontend")
