# Running on Apple Silicon (local, no cloud token)

This fork adds `grounded_sam2_mask_cli.py`, a one-command way to turn a text prompt
into a full-resolution mask PNG. It works on CUDA, Apple Silicon (MPS) and CPU.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch torchvision                 # MPS build is the default on macOS
SAM2_BUILD_CUDA=0 pip install -e .            # skip the CUDA extension on a Mac
pip install --no-build-isolation -e grounding_dino
pip install -r grounding_dino/requirements.txt   # its setup.py installs no dependencies
cd checkpoints && bash download_ckpts.sh && cd ..
# The Grounding DINO script needs wget (brew install wget), or download just the
# SwinT checkpoint the CLI uses with curl:
cd gdino_checkpoints && curl -L -O https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth && cd ..

python grounded_sam2_mask_cli.py --image house.jpg --prompt "lawn" --output lawn.png --json
```

Notes:

- On a Mac, SAM 2 runs on MPS and Grounding DINO runs on CPU by default
  (`--gdino-device auto`), which avoids missing-op errors. `PYTORCH_ENABLE_MPS_FALLBACK=1`
  is set for you.
- The original Grounding DINO SwinT checkpoint is used, so everything stays local. The
  Grounding DINO 1.5/1.6 and DINO-X demos in this repo need a paid cloud API token.
- Exit codes: 0 found something, 2 nothing matched, 3 bad arguments, 1 any other error
  (including a mask file that could not be written).
- `--min-score` drops weak detections; `--per-instance-dir` writes one mask per object.
