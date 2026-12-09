#!/bin/sh
set -eu
base=/root/autodl-tmp/sg90
cd "$base/integrated-v1"
export PYTHONUNBUFFERED=1
while [ ! -f "$base/ready" ]; do sleep 2; done
py="$base/py/bin/python"
mkdir -p run
sha256sum train.py shared.py simulation/integrated/train.xml simulation/integrated/assets/*_hull_*.stl input-actor.npz > run/training-input.sha256
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > run/gpu.txt
"$py" train.py --backend mjlab --device cuda:0 --model simulation/integrated/train.xml --envs 128 --rollout 48 --episode-steps 140 --epochs 3 --minibatches 4 --iterations 48 --initial-std .18 --lr .000075 --save-every 4 --init-policy input-actor.npz --seed 713 --output run
