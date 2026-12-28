"""Optional local frame inspection using Microsoft's Florence-2.

Frame captions and object detections are observations about individual sampled
frames only. This module does not infer motion, chronology between frames, emotion,
identity, or events occurring between samples.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class FrameVisualResult:
    timestamp_seconds: float
    image_path: str
    status: str
    caption: str | None
    objects: tuple[dict[str, Any], ...]
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "objects": list(self.objects)}


@dataclass(frozen=True)
class VisualAnalysisResult:
    status: str
    backend: str
    model: str | None
    frames_analyzed: int
    frames_failed: int
    frame_results: tuple[FrameVisualResult, ...]
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "backend": self.backend,
            "model": self.model,
            "frames_analyzed": self.frames_analyzed,
            "frames_failed": self.frames_failed,
            "frame_results": [item.to_dict() for item in self.frame_results],
            "error": self.error,
        }


@lru_cache(maxsize=2)
def _load_florence(model_id: str):
    """Load the explicitly configured model once per process."""
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=dtype, trust_remote_code=True,
    ).to(device)
    model.eval()
    return processor, model, device, dtype


def _run_task(processor, model, device, dtype, image, task: str) -> Any:
    import torch

    inputs = processor(text=task, images=image, return_tensors="pt")
    inputs = inputs.to(device)
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].to(dtype=dtype)
    with torch.inference_mode():
        generated = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=256,
            do_sample=False,
            num_beams=3,
        )
    raw = processor.batch_decode(generated, skip_special_tokens=False)[0]
    parsed = processor.post_process_generation(
        raw, task=task, image_size=(image.width, image.height),
    )
    return parsed.get(task, parsed)


def analyze_frames(
    frames: Iterable[Any],
    *,
    model_id: str | None = None,
) -> VisualAnalysisResult:
    """Caption and detect objects in extracted frames with a local model.

    The model is never downloaded implicitly: configure VOXA_VISION_MODEL or
    pass model_id explicitly. The recommended checkpoint is Microsoft's fine-tuned base model.
    """
    selected_model = model_id or os.getenv("VOXA_VISION_MODEL")
    if not selected_model:
        return VisualAnalysisResult(
            status="not_started", backend="florence2", model=None,
            frames_analyzed=0, frames_failed=0, frame_results=(),
            error="Set VOXA_VISION_MODEL to explicitly enable local visual analysis.",
        )

    if selected_model not in {"microsoft/Florence-2-base-ft", "microsoft/Florence-2-base"}:
        return VisualAnalysisResult(
            status="failed", backend="florence2", model=selected_model,
            frames_analyzed=0, frames_failed=0, frame_results=(),
            error="Unapproved model ID. Use an official Microsoft Florence-2 base checkpoint.",
        )

    frame_list = list(frames)
    if not frame_list:
        return VisualAnalysisResult(
            status="not_started", backend="florence2", model=selected_model,
            frames_analyzed=0, frames_failed=0, frame_results=(),
            error="No extracted frames were available.",
        )

    try:
        from PIL import Image
        processor, model, device, dtype = _load_florence(selected_model)
    except Exception as exc:
        return VisualAnalysisResult(
            status="unavailable", backend="florence2", model=selected_model,
            frames_analyzed=0, frames_failed=len(frame_list), frame_results=(),
            error=f"Could not load local vision dependencies/model: {exc}",
        )

    results: list[FrameVisualResult] = []
    for frame in frame_list:
        timestamp = float(getattr(frame, "timestamp_seconds", frame.get("timestamp_seconds", 0.0) if isinstance(frame, dict) else 0.0))
        image_path = str(getattr(frame, "path", frame.get("path", "") if isinstance(frame, dict) else ""))
        try:
            path = Path(image_path).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"Frame image does not exist: {image_path}")
            with Image.open(path) as source:
                image = source.convert("RGB")
            caption_data = _run_task(processor, model, device, dtype, image, "<DETAILED_CAPTION>")
            caption = caption_data.get("<DETAILED_CAPTION>", caption_data) if isinstance(caption_data, dict) else caption_data
            detection_data = _run_task(processor, model, device, dtype, image, "<OD>")
            if isinstance(detection_data, dict):
                boxes = detection_data.get("bboxes", [])
                labels = detection_data.get("labels", [])
            else:
                boxes, labels = [], []
            objects = tuple(
                {"label": str(label), "bbox_xyxy": [float(v) for v in box]}
                for label, box in zip(labels, boxes)
                if isinstance(box, (list, tuple)) and len(box) == 4
            )
            results.append(FrameVisualResult(
                timestamp_seconds=timestamp, image_path=image_path,
                status="completed", caption=str(caption).strip() if caption else None,
                objects=objects,
            ))
        except Exception as exc:
            results.append(FrameVisualResult(
                timestamp_seconds=timestamp, image_path=image_path,
                status="failed", caption=None, objects=(),
                error=f"{type(exc).__name__}: {exc}",
            ))

    succeeded = sum(item.status == "completed" for item in results)
    failed = len(results) - succeeded
    status = "completed" if failed == 0 else ("partial" if succeeded else "failed")
    return VisualAnalysisResult(
        status=status, backend="florence2", model=selected_model,
        frames_analyzed=succeeded, frames_failed=failed,
        frame_results=tuple(results),
    )
