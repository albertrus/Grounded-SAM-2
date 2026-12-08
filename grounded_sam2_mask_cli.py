"""Text prompt in, binary mask PNG out. Built for agent and pipeline use.

    python grounded_sam2_mask_cli.py --image house.jpg --prompt "lawn" \
        --output lawn_mask.png --json

Runs fully local with the original Grounding DINO (SwinT OGC) and SAM 2.1
checkpoints, so no cloud API token is needed. Picks CUDA, then Apple Silicon
(MPS), then CPU. Masks are full resolution. With --json, the last line on
stdout is a JSON summary that other tools can parse.
"""

import argparse
import json
import os
import sys
from pathlib import Path

# Let unsupported ops fall back to CPU on Apple Silicon instead of failing.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torchvision.ops import box_convert  # noqa: E402

ROOT = Path(__file__).resolve().parent
DEFAULTS = {
    "sam2_checkpoint": ROOT / "checkpoints/sam2.1_hiera_large.pt",
    "sam2_config": "configs/sam2.1/sam2.1_hiera_l.yaml",
    "gdino_config": ROOT / "grounding_dino/groundingdino/config/GroundingDINO_SwinT_OGC.py",
    "gdino_checkpoint": ROOT / "gdino_checkpoints/groundingdino_swint_ogc.pth",
}


def pick_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def normalize_prompt(prompt: str) -> str:
    """Grounding DINO wants lowercase phrases, each ending with a dot."""
    parts = [p.strip().lower() for p in prompt.replace(",", ".").split(".") if p.strip()]
    return " . ".join(parts) + " ."


class _Parser(argparse.ArgumentParser):
    """Exit 3 on bad arguments, so callers can tell them apart from 'nothing matched' (2)."""

    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(3, f"{self.prog}: error: {message}\n")


def _write(path, img) -> None:
    if not cv2.imwrite(str(path), img):
        raise OSError(f"Could not write mask to {path}")


def main(argv=None) -> int:
    ap = _Parser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--prompt", required=True, help='e.g. "lawn" or "trash can. hose."')
    ap.add_argument("--output", required=True, help="mask PNG path (white = matched)")
    ap.add_argument("--box-threshold", type=float, default=0.35)
    ap.add_argument("--text-threshold", type=float, default=0.25)
    ap.add_argument("--min-score", type=float, default=0.0, help="drop detections below this combined score")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--gdino-device", default="auto", choices=["auto", "cuda", "mps", "cpu"],
                    help="device for Grounding DINO; on Apple Silicon 'auto' uses CPU, which is more reliable")
    ap.add_argument("--per-instance-dir", help="also write one mask PNG per detection here")
    ap.add_argument("--json", action="store_true", help="print a JSON summary as the last stdout line")
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k.replace('_', '-')}", default=str(v))
    args = ap.parse_args(argv)

    from grounding_dino.groundingdino.util.inference import load_image, load_model, predict
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    device = pick_device(args.device)
    gdino_device = args.gdino_device
    if gdino_device == "auto":
        gdino_device = "cpu" if device == "mps" else device

    image_source, image = load_image(args.image)
    h, w = image_source.shape[:2]

    grounding = load_model(args.gdino_config, args.gdino_checkpoint, device=gdino_device)
    boxes, confidences, labels = predict(
        model=grounding, image=image, caption=normalize_prompt(args.prompt),
        box_threshold=args.box_threshold, text_threshold=args.text_threshold,
        device=gdino_device,
    )

    union = np.zeros((h, w), np.uint8)
    detections = []
    if len(boxes):
        xyxy = box_convert(boxes * torch.Tensor([w, h, w, h]), in_fmt="cxcywh", out_fmt="xyxy").numpy()
        sam = SAM2ImagePredictor(build_sam2(args.sam2_config, args.sam2_checkpoint, device=device))
        ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device == "cuda" else torch.inference_mode()
        with ctx:
            sam.set_image(image_source)
            masks, scores, _ = sam.predict(point_coords=None, point_labels=None,
                                           box=xyxy, multimask_output=False)
        if masks.ndim == 4:
            masks = masks.squeeze(1)
        scores = np.asarray(scores).reshape(-1)
        for i, (m, s, c, lab) in enumerate(zip(masks, scores, confidences.tolist(), labels)):
            combined = float(min(s, c))
            if combined < args.min_score:
                continue
            mb = (m > 0.5).astype(np.uint8) * 255
            union = np.maximum(union, mb)
            det = {"label": lab, "box": [round(float(v), 1) for v in xyxy[i]],
                   "dino": round(float(c), 3), "sam": round(float(s), 3), "score": round(combined, 3),
                   "coverage": round(float((mb > 0).mean()), 4)}
            if args.per_instance_dir:
                Path(args.per_instance_dir).mkdir(parents=True, exist_ok=True)
                p = Path(args.per_instance_dir) / f"{Path(args.output).stem}_{i:02d}.png"
                _write(p, mb)
                det["mask"] = str(p)
            detections.append(det)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    _write(args.output, union)
    summary = {
        "mask": args.output, "prompt": args.prompt, "device": device, "gdino_device": gdino_device,
        "detections": len(detections), "coverage": round(float((union > 0).mean()), 4),
        "score": max((d["score"] for d in detections), default=0.0), "instances": detections,
    }
    if args.json:
        print(json.dumps(summary))
    else:
        print(f"{len(detections)} detections, coverage {summary['coverage']:.1%}, mask -> {args.output}")
    return 0 if detections else 2


if __name__ == "__main__":
    sys.exit(main())
