"""Compare V3 and frozen-VLM checkpoints on the original 586 observations."""
import argparse
import json
from pathlib import Path

from offline_physical_mae_eval import (
    _load_adapters, _prepare_eval_samples, _run_model_predictions, _summarize_subset,
)


def main():
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from safetensors.torch import load_file
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("v3_dir", type=Path, help="Original run containing READY.json and train_config.json")
    args = parser.parse_args()
    run = args.v3_dir
    cfg = json.loads((run / "train_config.json").read_text())
    ds_id = cfg["dataset"]["repo_id"]
    root = Path(cfg["dataset"]["root"])
    ckpt = Path(cfg["output_dir"]) / "checkpoints/024395/pretrained_model"
    other = Path(cfg["output_dir"]).with_name("model_action_only") / "checkpoints/024395/pretrained_model"
    for pattern in ("policy_preprocessor*normalizer*.safetensors", "policy_postprocessor*normalizer*.safetensors"):
        file, = ckpt.glob(pattern)
        a, b = load_file(file), load_file(other / file.name)
        if a.keys() != b.keys() or any(not torch.equal(a[k], b[k]) for k in a):
            raise ValueError(f"Normalizer mismatch: {file.name}")

    reference = Path(__file__).with_name("offline_eval_v0_v2_v3.json")
    ids = set(json.loads(reference.read_text())["episode_sets"]["strict_3way_all_10ep"])
    valid = sorted(json.loads((run / "READY.json").read_text())["validation_indices"])
    episodes = json.loads((root / "clean_provenance.json").read_text())["episodes"]
    meta = {int(e["new_episode_index"]): e for e in episodes}
    indices = [i for i in valid if meta[i]["source_id"] in ids]
    if len(indices) != 10 or {meta[i]["source_id"] for i in indices} != ids or any(
        e["source_id"] in ids for i, e in meta.items() if i not in valid
    ):
        raise ValueError("Unexpected validation split or train/eval overlap")
    ds = LeRobotDataset(ds_id, root=root, episodes=valid,
                        delta_timestamps={"action": [i / 30 for i in range(50)]}, video_backend="pyav")
    samples = _prepare_eval_samples(ds, indices, 4, meta)
    if len(samples) != 586:
        raise ValueError(f"Expected 586 samples, got {len(samples)}")
    paths = {"v3_full": str(ckpt), "action_only": str(other)}
    policy, names, pre, post = _load_adapters(paths, root, dataset_id=ds_id)
    results = {}
    for slot in paths:
        policy.eval()
        pred, _ = _run_model_predictions(policy, names[slot], pre[slot], post[slot], samples, 8, seed=42)
        results[slot] = _summarize_subset(samples, pred, ids)
        print(slot, results[slot]["exec12"])
    out = other.parents[2] / "v3_vs_action_only.json"
    out.write_text(json.dumps(dict(checkpoints=paths, seed=42, results=results), indent=2))
    print(out)


if __name__ == "__main__":
    main()
