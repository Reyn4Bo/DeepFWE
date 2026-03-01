# Deep Learning-Based Free-Water Correction for Single-Shell Diffusion MRI

PyTorch implementation of free-water elimination using dynamic head + spherical CNN.

## Setup
```bash
pip install -r requirements.txt
```

## Training
```bash
python scripts/train.py --config configs/hcp_ya.yaml
```

## Inference
```bash
python scripts/predict.py --config configs/hcp_ya.yaml --checkpoint checkpoints/best.pt --input /path/to/dwi.nii.gz --bval /path/to/bvals --bvec /path/to/bvecs --output /path/to/fw_map.nii.gz
```

## Fine-tuning on new dataset
```bash
python scripts/finetune.py --config configs/hcp_aging.yaml --pretrained checkpoints/best.pt
```
# DeepFWE
