# PLACE_VPR_NetVLAD

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 1).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | trained here (short fixed budget) |
| Data | KITTI-MOTS frames + KITTI tracking OXTS positions (test sequences 0013-0020) |
| Verdict | **pass** - converged, above the untrained head |
| Metric | recall@1 (5 m) = **0.993** (reference: chance / trivial baseline = 0.9344) |
| Training loss, first 10 % → last 10 % | 0.07244 → 0.00014 |
| Compute | 0.02 GPU-h on one RTX 4090, seed 777 |
| Seed repeats (778-781) | 4/4 pass |

![training loss](results/curve.png)

## Notes

2301 train / 854 query / 854 database frames; steps 3000

## Method and Workshop deviations

See the docstring at the top of `code/place.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/place.py --model netvlad
python - <<'EOF'
import json; print(json.load(open("runs/place_netvlad/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
