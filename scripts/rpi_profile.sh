#!/bin/bash
# Copy code to the RPi, run profiling/profile_rpi.py there under nohup, wait, fetch data/rpi.csv + meta.
# Usage: RPI_HOST=pi@<rpi-ip> scripts/rpi_profile.sh [configs/laptop5.yaml]
# Needs SSH key auth and ~/dpc-venv on the RPi (same torch/torchvision as requirements.txt).
set -euo pipefail
CFG=${1:-configs/laptop5.yaml}
HOST=${RPI_HOST:?set RPI_HOST, e.g. pi@<rpi-ip>}
DIR=dpc
VENV=dpc-venv
SSH="ssh -o BatchMode=yes $HOST"

# head weights only (features.*, ~80 MB) so the RPi does not download the full 548 MB checkpoint
W=$(mktemp --suffix=.pt)
trap 'rm -f "$W"' EXIT
.venv/bin/python -c "
import sys, torch
from torchvision.models import VGG19_Weights
sd = VGG19_Weights.IMAGENET1K_V1.get_state_dict(progress=False)
torch.save({k: v for k, v in sd.items() if k.startswith('features.')}, sys.argv[1])" "$W"

$SSH "mkdir -p ~/$DIR/configs"
scp -q -r common profiling "$HOST:~/$DIR/"
scp -q "$CFG" "$HOST:~/$DIR/configs/"
scp -q "$W" "$HOST:~/$DIR/head_weights.pt"
$SSH "cd ~/$DIR && rm -f done.flag rpi.csv rpi_meta.json && \
  nohup sh -c '~/$VENV/bin/python -m profiling.profile_rpi --config configs/$(basename "$CFG") --weights head_weights.pt; echo \$? > done.flag' \
  > profile.log 2>&1 &"
echo "started on $HOST; log: ~/$DIR/profile.log"

until $SSH "test -f ~/$DIR/done.flag"; do sleep 10; done
$SSH "tail -n 20 ~/$DIR/profile.log"
[ "$($SSH "cat ~/$DIR/done.flag")" = 0 ] || { echo "RPi run failed"; exit 1; }
scp -q "$HOST:~/$DIR/rpi.csv" "$HOST:~/$DIR/rpi_meta.json" data/
echo "fetched data/rpi.csv data/rpi_meta.json"
