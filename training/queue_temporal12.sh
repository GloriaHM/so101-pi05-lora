#!/usr/bin/env bash
# Run in a new directory containing temporal12.py. Arguments: V3 dir, frozen dir, Python.
set -euo pipefail
umask 077
V=$1
F=$2
PY=$3
exec 9>queue.lock
flock -n 9 || exit 10
[[ ! -e model && ! -e train.pid && -s temporal12.py ]] || exit 11
echo $$ >queue.pid
trap 'rc=$?; echo "$rc" >queue-exit-code; echo "$(date -Is) queue exit=$rc"' EXIT
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_XET=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
"$PY" - "$V" <<'PY'
import json, sys
from pathlib import Path
src = Path(sys.argv[1])
cfg = json.loads((src / 'train_config.json').read_text())
assert not cfg['resume'] and cfg['steps'] == 24395 and cfg['policy']['chunk_size'] == 50
assert cfg['policy']['freeze_vision_encoder'] and not cfg['policy']['train_expert_only']
assert 'language_model' in cfg['peft']['target_modules'] and cfg['peft']['r'] == 16
assert Path(cfg['dataset']['root']).is_dir() and Path(cfg['policy']['pretrained_path']).is_dir()
cfg.update(job_name='v3_temporal12_x2', output_dir=str(Path.cwd() / 'model'))
Path('train_config.json').write_text(json.dumps(cfg, indent=2))
code = (src / 'train.py').read_text()
key = '        peft_model = policy\n'
assert code.count(key) == 1
Path('train.py').write_text(code.replace(key, key + '\n    from temporal12 import install\n    install(policy)\n'))
compile(Path('train.py').read_text(), 'train.py', 'exec')
PY
pid=$(cat "$F/train.pid")
echo "$(date -Is) WAIT frozen launcher $pid"
while [[ ! -s "$F/train-exit-code" ]]; do
    if ! kill -0 "$pid" 2>/dev/null; then
        sleep 3
        [[ -s "$F/train-exit-code" ]] || { echo "Missing frozen exit status"; exit 12; }
    fi
    sleep 30
done
[[ $(cat "$F/train-exit-code") == 0 ]] || { echo 'Frozen training failed'; exit 13; }
[[ -s "$F/model/checkpoints/024395/pretrained_model/adapter_model.safetensors" ]] || { echo 'Missing frozen checkpoint'; exit 14; }
echo "$(date -Is) WAIT GPU idle"
while true; do
    busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
    if [[ -z "$busy" ]]; then break; fi
    sleep 30
done
echo "$(date -Is) START V3 temporal loss"
echo $$ >train.pid
rc=0
"$PY" -u train.py --config_path="$PWD/train_config.json" >train.log 2>&1 || rc=$?
echo "$rc" >train-exit-code
exit "$rc"
