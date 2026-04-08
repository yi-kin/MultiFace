from __future__ import annotations

from pydantic import BaseModel, Field


class InferenceRequest(BaseModel):
    image_path: str = Field(default="", description="Input image path, absolute or workspace-relative")

    config: str = "configs/default.yaml"
    dataset_profile: str = "auto"
    auto_apply_profile_defaults: bool = False
    stage1_checkpoint: str = "outputs/stage1-3/stage1_best.pt"
    stage3_checkpoint: str = "outputs/stage3/stage3_best.pt"
    gt_annotation_json: str = "Datasets/Openforensics/Test-Dev_gt.json"
    device: str = "cuda"

    max_new_tokens: int = 192
    det_threshold: float = 0.9
    det_bbox_expand_ratio: float = 0.0
    min_face_size: int = 40
    max_faces: int = 16

    gate_mask_by_fake_prob: bool = True
    mask_gate_fake_prob_threshold: float = 0.5
    mask_threshold_mode: str = "fixed"
    mask_threshold_quantile: float = 0.4
    full_mask_threshold: float = 0.5
    image_fake_prob_threshold: float = 0.5
    compare_include_gt_mask: bool = True


class InferenceResponse(BaseModel):
    run_id: str
    result: dict
