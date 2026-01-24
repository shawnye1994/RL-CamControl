#!/usr/bin/env bash
set -euo pipefail
set -x
cd "$(dirname "${BASH_SOURCE[0]}")"

export TORCH_HOME=/robby/share/Gen/yexi/custom_torch_home

# 1) read videos_root_dir from YAML
VIDEOS_ROOT_DIR=$(
python - <<'PY'
import yaml
cfg = yaml.safe_load(open("train_config.yaml","r"))
print(cfg["videos_root_dir"])
PY
)

# 2) choose a local disk path (edit this to your cluster's local SSD mount)
LOCAL_DATASET="/local_workspace/real_videos"

# 3) stage once per node
mkdir -p "$LOCAL_DATASET"
MARKER="$LOCAL_DATASET/.staged_ok"
if [ ! -f "$MARKER" ]; then
  echo "[stage] rsync from $VIDEOS_ROOT_DIR -> $LOCAL_DATASET"
  rsync -a "${VIDEOS_ROOT_DIR}/" "${LOCAL_DATASET}/"
  touch "$MARKER"
else
  echo "[stage] already staged at $LOCAL_DATASET"
fi

python src/train.py --config train_config.yaml --videos_root_dir "$LOCAL_DATASET"
