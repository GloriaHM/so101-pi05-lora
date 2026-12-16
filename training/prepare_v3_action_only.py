"""Derive the frozen-VLM arm from the original V3 training config."""
import argparse
import json
from pathlib import Path

JOB = "v3_action_only"
TARGET = (r".*\.gemma_expert\..*\.(self_attn\.(q_proj|v_proj)|mlp\.(gate|up|down)_proj)"
          r"|model\.(action_in_proj|action_out_proj)")


def validate_trainable(named_parameters):
    """Check actual PEFT tensors, including projections, before optimization."""
    layers = set()
    count = 0
    for name, param in named_parameters:
        if not param.requires_grad:
            continue
        prefix, _, leaf = name.partition(".lora_")
        if not (".gemma_expert." in prefix or prefix.endswith((".action_in_proj", ".action_out_proj"))) or not leaf.startswith(("A.", "B.")):
            raise ValueError(f"Unexpected trainable tensor: {name}")
        layers.add(prefix)
        count += param.numel()
    if (len(layers), count) != (92, 5710848):
        raise ValueError(f"Expected 92 action LoRA layers / 5710848 parameters, got {len(layers)} / {count}")
    print(f"Frozen VLM verified: {len(layers)} action layers, {count} trainable parameters", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("original", type=Path, help="Original V3 train_config.json")
    parser.add_argument("destination", type=Path, help="New action-only config")
    args = parser.parse_args()
    cfg = json.loads(args.original.read_text())
    policy, peft = cfg["policy"], cfg["peft"]
    if (cfg["resume"] or Path(policy["pretrained_path"]).name != "pi05_base"
            or not policy["freeze_vision_encoder"] or not policy["use_peft"]
            or peft["r"] != 16 or "language_model" not in peft["target_modules"]
            or peft["full_training_modules"] or cfg["steps"] != 24395):
        raise ValueError("Expected the original V3 base-training config")
    cfg["job_name"] = JOB
    cfg["output_dir"] = str(Path(cfg["output_dir"]).with_name("model_action_only"))
    policy["train_expert_only"] = True
    peft["target_modules"] = TARGET
    with args.destination.open("x") as out:
        json.dump(cfg, out, indent=2, ensure_ascii=False)
        out.write("\n")
    print(f"Config: {args.destination}, new output: {cfg['output_dir']}")


if __name__ == "__main__":
    main()
