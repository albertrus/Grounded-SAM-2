# Running on Apple Silicon (local, no cloud token)

This fork adds `grounded_sam2_mask_cli.py`, a one-command way to turn a text prompt
into a full-resolution mask PNG. It works on CUDA, Apple Silicon (MPS) and CPU.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch torchvision                 # MPS build is the default on macOS
SAM2_BUILD_CUDA=0 pip install -e .            # skip the CUDA extension on a Mac
pip install --no-build-isolation -e grounding_dino
pip install opencv-python supervision pycocotools
cd checkpoints && ./download_ckpts.sh && cd ..
cd gdino_checkpoints && ./download_ckpts.sh && cd ..

python grounded_sam2_mask_cli.py --image house.jpg --prompt "lawn" --output lawn.png --json
```

Notes:

- On a Mac, SAM 2 runs on MPS and Grounding DINO runs on CPU by default
  (`--gdino-device auto`), which avoids missing-op errors. `PYTORCH_ENABLE_MPS_FALLBACK=1`
  is set for you.
- The original Grounding DINO SwinT checkpoint is used, so everything stays local. The
  Grounding DINO 1.5/1.6 and DINO-X demos in this repo need a paid cloud API token.
- Exit code is 2 when nothing matched, so scripts can tell "no mask" from an error.
- `--min-score` drops weak detections; `--per-instance-dir` writes one mask per object.
