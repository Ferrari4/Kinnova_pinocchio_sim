"""Single-GPU OpenVLA LoRA training on collect_vla_demos.py PNG/JSONL data.

Modes: check (no torch/model needed), train, compare (offline generated actions).
Base checkpoint is read-only; only adapters are saved to new directories.
No TensorFlow, RLDS conversion, distributed launcher or FlashAttention required.
"""
import argparse
from contextlib import nullcontext
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
from PIL import Image

KEY = "kinova_reach"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def child(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Dataset path escapes its directory: {name}")
    return path


def rpy_matrix(rpy):
    roll, pitch, yaw = np.asarray(rpy, dtype=float)
    cr, cp, cy = np.cos([roll, pitch, yaw])
    sr, sp, sy = np.sin([roll, pitch, yaw])
    return np.array([[cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr],
                     [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr],
                     [-sp, cp*sr, cp*cr]])


def rotation_angle(rotation):
    return float(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1)))


def rotation_metrics(predictions, targets):
    errors = [rotation_angle(rpy_matrix(pred) @ rpy_matrix(target).T)
              for pred, target in zip(predictions, targets)]
    return {"mean_rotation_error_deg": float(np.degrees(errors).mean())}


def load_dataset(folder, allow_incomplete=False):
    root = Path(folder).resolve()
    metadata = read_json(root / "dataset.json")
    if metadata.get("schema") not in ("kinova_reach_raw_v1", "kinova_reach_raw_v2"):
        raise ValueError("Expected a dataset from collect_vla_demos.py")
    orientation_mode = metadata.get("orientation_mode", "fixed")
    if orientation_mode not in ("fixed", "point-at-ball"):
        raise ValueError("Unknown orientation mode")
    if orientation_mode == "point-at-ball" and metadata["schema"] != "kinova_reach_raw_v2":
        raise ValueError("Pointing labels require the v2 dataset schema")
    if not metadata.get("complete"):
        if not allow_incomplete:
            raise ValueError("Collection is incomplete. If the collector has stopped, use --allow-incomplete to validate only successful episodes.")
        if any(ep.get("status") == "collecting" for ep in metadata["episodes"]):
            raise ValueError("An episode is still marked collecting; do not train while collection is active.")
    if metadata.get("gripper_actuated") is not False:
        raise ValueError("This trainer supports reaching with no gripper actuation")
    duration = float(metadata["action_duration_s"])
    step_limit = float(metadata["settings"]["step_m"])
    rotation_limit = (float(metadata["settings"]["rotation_step_rad"])
                      if orientation_mode == "point-at-ball" else 0.0)
    if orientation_mode == "point-at-ball":
        if (not np.isfinite(rotation_limit) or not 0 < rotation_limit <= 0.2
                or metadata.get("action_frame") != "world XYZ; left-composed RzRyRx rotation increment"):
            raise ValueError("Invalid rotation bound or action convention")
    if not np.isfinite(duration) or not np.isfinite(step_limit) or min(duration, step_limit) <= 0:
        raise ValueError("Invalid action timing/limit")
    samples = {"train": [], "validation": []}
    content_digest = hashlib.sha256((root / "dataset.json").read_bytes())
    episode_counts = {key: 0 for key in samples}
    seen = set()
    for ep in metadata["episodes"]:
        if not ep.get("success") or ep.get("status") != "success":
            continue
        split = ep["split"]
        if split not in samples or ep["directory"] in seen:
            raise ValueError("Invalid or duplicate episode/split")
        seen.add(ep["directory"])
        ep_dir = child(root, ep["directory"])
        ep_info = read_json(ep_dir / "episode.json")
        content_digest.update((ep_dir / "episode.json").read_bytes())
        content_digest.update((ep_dir / "steps.jsonl").read_bytes())
        if any(ep_info.get(k) != ep.get(k) for k in ("success", "status", "split", "samples")):
            raise ValueError(f"Episode metadata disagreement: {ep_dir}")
        records = [json.loads(line) for line in (ep_dir / "steps.jsonl").read_text().splitlines() if line.strip()]
        if not records or len(records) != ep["samples"]:
            raise ValueError(f"Sample count disagreement: {ep_dir}")
        for i, record in enumerate(records):
            if record.get("status") != "executed" or not record.get("quality", {}).get("passed"):
                raise ValueError(f"Failed step inside successful episode: {ep_dir}, step {i}")
            if record["step"] != i or not math.isclose(float(record["action_duration_s"]), duration):
                raise ValueError("Inconsistent step order or action duration")
            action = np.asarray(record["action"], dtype=float)
            if action.shape != (7,) or not np.all(np.isfinite(action)):
                raise ValueError("Expected seven finite action labels")
            if (np.linalg.norm(action[:3]) > step_limit + 1e-8 or abs(action[6]) > 1e-8
                    or np.any(np.abs(action[3:6]) > rotation_limit + 1e-8)
                    or rotation_angle(rpy_matrix(action[3:6])) > rotation_limit + 1e-7):
                raise ValueError("Action outside dataset translation/rotation/gripper bounds")
            instruction = record["instruction"].strip().lower()
            if not instruction:
                raise ValueError("Missing instruction")
            image = child(ep_dir, record["image"])
            if sha(image) != record["image_sha256"]:
                raise ValueError(f"Image checksum mismatch: {image}")
            with Image.open(image) as im:
                if im.mode != "RGB" or im.size != tuple(metadata["image_size"]):
                    raise ValueError(f"Unexpected image dimensions/mode: {image}")
                im.verify()
            samples[split].append(dict(image=str(image), action=action.tolist(),
                                       instruction=instruction, episode=ep["directory"], step=i))
        episode_counts[split] += 1
    if not samples["train"] or not samples["validation"]:
        raise ValueError("Need successful train AND validation episodes")
    # Fixed symmetric physical bounds keep signs meaningful for the zero-shot
    # comparison. No validation data is used to estimate normalization.
    stats = {KEY: {"action": {
        "q01": [-step_limit] * 3 + [-rotation_limit] * 3 + [0.0],
        "q99": [step_limit] * 3 + [rotation_limit] * 3 + [0.0],
        "mask": [True] * 7,
    }}}
    train_actions = np.array([s["action"] for s in samples["train"]])
    summary = dict(dataset=str(root), dataset_json_sha256=sha(root / "dataset.json"),
                   dataset_content_sha256=content_digest.hexdigest(),
                   collection_complete=bool(metadata.get("complete")),
                   excluded_episodes=len(metadata["episodes"]) - sum(episode_counts.values()),
                   episodes=episode_counts, samples={k: len(v) for k, v in samples.items()},
                   action_duration_s=duration, step_limit_m=step_limit,
                   orientation_mode=orientation_mode, rotation_limit_rad=rotation_limit,
                   train_action_mean=train_actions.mean(axis=0).tolist(),
                   train_action_min=train_actions.min(axis=0).tolist(),
                   train_action_max=train_actions.max(axis=0).tolist(),
                   normalization="fixed symmetric XYZ/RPY physical command bounds; zero-span dimensions fixed zero",
                   camera_mode=metadata["settings"].get("camera_mode", "fixed"))
    return metadata, samples, stats, summary


def normalize(action, stats):
    lo = np.asarray(stats[KEY]["action"]["q01"])
    hi = np.asarray(stats[KEY]["action"]["q99"])
    span = hi - lo
    value = np.zeros(7, dtype=float)
    np.divide(2 * (np.asarray(action) - lo), span, out=value, where=span > 0)
    value = np.where(span > 0, value - 1, 0.0)
    return np.clip(value, -1.0, 1.0)


def action_ids(action, stats, vocab_size):
    # OpenVLA uses np.digitize over 256 boundaries, mapped from vocabulary end.
    return (vocab_size - np.digitize(normalize(action, stats), np.linspace(-1, 1, 256))).tolist()


def decode_ids(ids, action_stats, vocab_size):
    centers = (np.linspace(-1, 1, 256)[:-1] + np.linspace(-1, 1, 256)[1:]) / 2
    discrete = vocab_size - np.asarray(ids)
    normalized = centers[np.clip(discrete - 1, 0, 254)]
    lo, hi = np.asarray(action_stats["q01"]), np.asarray(action_stats["q99"])
    return np.where(action_stats.get("mask", [True] * 7),
                    (normalized + 1) * 0.5 * (hi - lo) + lo, normalized)


def prompt_ids(tokenizer, instruction):
    prompt = f"In: What action should the robot take to {instruction.strip().lower()}?\nOut:"
    ids = list(tokenizer(prompt, add_special_tokens=True).input_ids)
    # Match OpenVLA.predict_action()'s exact prefix contract, including spacer.
    if ids[-1] == tokenizer.eos_token_id:
        raise ValueError("Tokenizer adds EOS to prompts; expected original OpenVLA tokenizer")
    if ids[-1] != 29871:
        ids.append(29871)
    return ids


def training_sequence(tokenizer, sample, stats):
    prefix = prompt_ids(tokenizer, sample["instruction"])
    targets = action_ids(sample["action"], stats, tokenizer.vocab_size) + [tokenizer.eos_token_id]
    return prefix + targets, [-100] * len(prefix) + targets


def versions():
    names = ["torch", "torchvision", "transformers", "tokenizers", "timm", "peft",
             "accelerate", "bitsandbytes", "numpy", "Pillow", "huggingface-hub"]
    result = {"python": sys.version}
    for name in names:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = "not installed"
    return result


def load_base(model_id, revision, precision):
    import torch
    from transformers import AutoModelForVision2Seq, AutoProcessor, BitsAndBytesConfig
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A CUDA GPU with BF16 support is required")
    processor = AutoProcessor.from_pretrained(model_id, revision=revision, trust_remote_code=True)
    kwargs = dict(revision=revision, trust_remote_code=True, torch_dtype=torch.bfloat16,
                  device_map={"": 0}, low_cpu_mem_usage=True, attn_implementation="sdpa")
    if precision == "4bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=["vision_backbone", "projector", "lm_head"])
    base = AutoModelForVision2Seq.from_pretrained(model_id, **kwargs)
    if base.config.n_action_bins != 256 or base.vocab_size != processor.tokenizer.vocab_size:
        raise ValueError("Unexpected OpenVLA action tokenizer configuration")
    if processor.tokenizer.eos_token_id is None:
        raise ValueError("Missing EOS token")
    return base, processor


def make_batch(torch, processor, sample, stats):
    ids, labels = training_sequence(processor.tokenizer, sample, stats)
    with Image.open(sample["image"]) as image:
        pixels = processor.image_processor.apply_transform(image.convert("RGB"))
    return dict(input_ids=torch.tensor([ids], dtype=torch.long, device="cuda"),
                attention_mask=torch.ones((1, len(ids)), dtype=torch.long, device="cuda"),
                labels=torch.tensor([labels], dtype=torch.long, device="cuda"),
                pixel_values=pixels.unsqueeze(0).to(device="cuda", dtype=torch.bfloat16))


def validate(torch, model, processor, samples, stats):
    model.eval()
    losses = []
    with torch.no_grad():
        for sample in samples:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(**make_batch(torch, processor, sample, stats), use_cache=False)
            value = float(out.loss)
            if not np.isfinite(value):
                raise RuntimeError("Nonfinite validation loss")
            losses.append(value)
            del out
    model.train()
    # Keep frozen visual modules in evaluation mode throughout training.
    model.get_base_model().vision_backbone.eval()
    return float(np.mean(losses))


def train(args, metadata, samples, stats, summary):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    output = args.output.resolve()
    if output.exists():
        raise ValueError("Output already exists. Choose a NEW folder; existing runs are never overwritten.")
    output.mkdir(parents=True)
    run = dict(base_model=args.base_model, requested_revision=args.revision,
               precision=args.precision, unnorm_key=KEY, seed=args.seed,
               epochs=args.epochs, rank=args.rank, learning_rate=args.lr,
               grad_accum=args.grad_accum, microbatch_size=1, summary=summary,
               dataset_contract=metadata, versions=versions(), status="loading",
               adaptation="LoRA on language-model q_proj and v_proj; vision/projector frozen",
               script_sha256=sha(__file__), steps=0)
    write_json(output / "run.json", run)
    write_json(output / "dataset_statistics.json", stats)
    base, processor = load_base(args.base_model, args.revision, args.precision)
    run["resolved_revision"] = getattr(base.config, "_commit_hash", None) or args.revision
    if args.precision == "4bit":
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
        # PEFT upcasts non-quantized weights. Restore frozen visual modules to BF16.
        # They are excluded from bitsandbytes replacement above.
        base.vision_backbone.to(dtype=torch.bfloat16)
        base.projector.to(dtype=torch.bfloat16)
    else:
        base.requires_grad_(False)
    base.language_model.config.use_cache = False
    base.language_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    targets = [name for name, _ in base.named_modules()
               if name.startswith("language_model.") and name.endswith((".q_proj", ".v_proj"))]
    if not targets:
        raise RuntimeError("No supported LoRA target modules found")
    model = get_peft_model(base, LoraConfig(r=args.rank, lora_alpha=2 * args.rank,
                                          lora_dropout=0.0, target_modules=targets, bias="none"))
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    if not params or any(p.requires_grad for p in base.vision_backbone.parameters()):
        raise RuntimeError("Unexpected trainable parameter selection")
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(samples["train"]) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    warmup = min(10, max(1, total_steps // 10))
    run.update(status="training", target_modules=targets, total_steps=total_steps)
    write_json(output / "run.json", run)
    write_json(output / "split_index.json", {
        k: [{"episode": s["episode"], "step": s["step"]} for s in rows]
        for k, rows in samples.items()})

    def save_adapter(name, step, val_loss):
        folder = output / name
        folder.mkdir(exist_ok=False)
        model.save_pretrained(folder, safe_serialization=True, save_embedding_layers=False)
        # Processor is reloaded from the exact same base revision at inference.
        write_json(folder / "dataset_statistics.json", stats)
        write_json(folder / "training_info.json", {
            **run, "steps": step, "validation_loss": val_loss,
            "base_model": args.base_model, "resolved_revision": run["resolved_revision"]})

    best_loss, step = float("inf"), 0
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    model.train()
    base.vision_backbone.eval()
    try:
        with (output / "metrics.jsonl").open("w", encoding="utf-8") as log:
            for epoch in range(args.epochs):
                order = np.random.default_rng(args.seed + epoch).permutation(len(samples["train"]))
                for start in range(0, len(order), args.grad_accum):
                    if step >= total_steps:
                        break
                    group = order[start:start + args.grad_accum]
                    optimizer.zero_grad(set_to_none=True)
                    losses = []
                    for index in group:
                        batch = make_batch(torch, processor, samples["train"][int(index)], stats)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            out = model(**batch, use_cache=False)
                            loss = out.loss
                        if not torch.isfinite(loss):
                            raise RuntimeError("Nonfinite training loss")
                        losses.append(float(loss.detach()))
                        (loss / len(group)).backward()
                        del batch, out, loss
                    grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
                    if not torch.isfinite(grad_norm):
                        raise RuntimeError("Nonfinite gradients")
                    if step == 0 and float(grad_norm) == 0:
                        raise RuntimeError("No gradient reached the adapters")
                    lr = args.lr * min(1.0, (step + 1) / warmup)
                    for group_config in optimizer.param_groups:
                        group_config["lr"] = lr
                    optimizer.step()
                    step += 1
                    metric = dict(step=step, epoch=epoch + 1, train_loss=float(np.mean(losses)),
                                  lr=lr, elapsed_s=time.monotonic() - started,
                                  peak_gpu_allocated_gb=torch.cuda.max_memory_allocated() / 1024**3)
                    if step % args.eval_every == 0 or step == total_steps:
                        metric["validation_loss"] = validate(torch, model, processor, samples["validation"], stats)
                        checkpoint = f"checkpoint-{step:06d}"
                        save_adapter(checkpoint, step, metric["validation_loss"])
                        if metric["validation_loss"] < best_loss:
                            best_loss = metric["validation_loss"]
                            write_json(output / "best.json", {"adapter": checkpoint, "step": step,
                                                               "validation_loss": best_loss})
                    log.write(json.dumps(metric, allow_nan=False) + "\n")
                    log.flush()
                    print(json.dumps(metric), flush=True)
                if step >= total_steps:
                    break
        run.update(status="complete", steps=step, best=read_json(output / "best.json"))
    except BaseException as exc:
        run.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                   steps=step, error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(output / "run.json", run)
    print("Saved adapters to", output)
    print("Base checkpoint was not overwritten. Best:", run["best"]["adapter"])


def generate_ids(torch, base, processor, sample):
    ids = prompt_ids(processor.tokenizer, sample["instruction"])
    with Image.open(sample["image"]) as image:
        pixels = processor.image_processor.apply_transform(image.convert("RGB"))
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        generated = base.generate(
            input_ids=torch.tensor([ids], device="cuda"),
            attention_mask=torch.ones((1, len(ids)), dtype=torch.long, device="cuda"),
            pixel_values=pixels.unsqueeze(0).to(device="cuda", dtype=torch.bfloat16),
            max_new_tokens=7, min_new_tokens=7, do_sample=False, use_cache=True)
    tokens = generated[0, len(ids):].cpu().numpy()
    if len(tokens) != 7:
        raise RuntimeError("Expected seven generated tokens")
    return tokens


def compare(args, samples, stats, summary):
    import torch
    from peft import PeftModel
    if args.report.exists():
        raise ValueError("Report exists; choose a new --report path")
    if not args.report.resolve().parent.is_dir():
        raise ValueError("The --report parent directory must already exist")
    run_dir = args.adapter.resolve()
    if (run_dir / "best.json").is_file():
        run_dir = child(run_dir, read_json(run_dir / "best.json")["adapter"])
    info = read_json(run_dir / "training_info.json")
    stats = read_json(run_dir / "dataset_statistics.json")
    if summary["dataset_content_sha256"] != info["summary"]["dataset_content_sha256"]:
        raise ValueError("Use the training dataset's validation split for this comparison")
    base, processor = load_base(info["base_model"], info["resolved_revision"], info["precision"])
    model = PeftModel.from_pretrained(base, run_dir, is_trainable=False)
    model.eval()
    base = model.get_base_model()
    selected = samples["validation"]
    if args.compare_limit and len(selected) > args.compare_limit:
        indices = np.linspace(0, len(selected) - 1, args.compare_limit, dtype=int)
        selected = [selected[i] for i in indices]
    predictions = []
    for i, sample in enumerate(selected):
        record = {"episode": sample["episode"], "step": sample["step"], "target": sample["action"]}
        for name, active in (("base", False), ("fine_tuned", True)):
            with nullcontext() if active else model.disable_adapter():
                tokens = generate_ids(torch, base, processor, sample)
            record[name] = decode_ids(tokens, stats[KEY]["action"], base.vocab_size).tolist()
            record[name + "_valid_tokens"] = int(np.sum((tokens >= base.vocab_size - 256)
                                                         & (tokens < base.vocab_size)))
            if name == "base" and "bridge_orig" in base.norm_stats:
                record["base_bridge_orig"] = decode_ids(
                    tokens, base.norm_stats["bridge_orig"]["action"], base.vocab_size).tolist()
        predictions.append(record)
        print(f"Compared {i + 1}/{len(selected)}", flush=True)
    target = np.array([r["target"][:3] for r in predictions])
    metrics = {}
    for name in ("base", "fine_tuned", "base_bridge_orig"):
        if name not in predictions[0]:
            continue
        pred = np.array([r[name][:3] for r in predictions])
        metrics[name] = dict(xyz_mean_absolute_error_mm=float(np.mean(np.abs(pred - target)) * 1000),
                             mean_vector_error_mm=float(np.linalg.norm(pred - target, axis=1).mean() * 1000))
        if name != "base_bridge_orig":
            metrics[name]["valid_action_token_fraction"] = sum(r[name + "_valid_tokens"] for r in predictions) / (7 * len(predictions))
        if summary.get("orientation_mode") == "point-at-ball":
            metrics[name].update(rotation_metrics(
                [r[name][3:6] for r in predictions], [r["target"][3:6] for r in predictions]))
    constant = np.asarray(info["summary"]["train_action_mean"][:3])
    metrics["constant_train_mean"] = dict(xyz_mean_absolute_error_mm=float(np.mean(np.abs(target - constant)) * 1000))
    if summary.get("orientation_mode") == "point-at-ball":
        metrics["constant_train_mean"].update(rotation_metrics(
            [info["summary"]["train_action_mean"][3:6]] * len(predictions),
            [r["target"][3:6] for r in predictions]))
    result = dict(adapter=str(run_dir), samples=len(selected), metrics=metrics,
                  interpretation="Offline action errors, NOT simulator task-success rates. Base/fine_tuned use identical task scaling and precision; base_bridge_orig uses original Bridge scaling.",
                  fixed_dimensions=("Gripper fixed zero; XYZ and RPY active" if summary.get("orientation_mode") == "point-at-ball"
                                    else "Rotation and gripper ignored/decoded to zero for the reaching task"),
                  generation="greedy, exactly seven tokens; invalid tokens counted, decoding clipped as in OpenVLA",
                  predictions=predictions)
    write_json(args.report, result)
    print(json.dumps(metrics, indent=2))
    print("Saved", args.report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True, help="Folder containing dataset.json and episode folders")
    p.add_argument("--allow-incomplete", action="store_true",
                   help="For a STOPPED collection: validate/use only successful episodes; never modify its completion flag")
    p.add_argument("--mode", choices=["check", "train", "compare"], default="train")
    p.add_argument("--output", type=Path, help="NEW folder for training run/adapters")
    p.add_argument("--base-model", default="openvla/openvla-7b", help="HF model ID or local base model directory")
    p.add_argument("--revision", default="main")
    p.add_argument("--precision", choices=["4bit", "bf16"], default="4bit")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--max-steps", type=int, default=0, help="0 = all epochs; use 2 for a GPU smoke test")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--adapter", type=Path, help="Run folder (best.json) or individual checkpoint, for compare")
    p.add_argument("--report", type=Path, default=Path("comparison.json"))
    p.add_argument("--compare-limit", type=int, default=0, help="0 = all validation samples")
    args = p.parse_args()
    if min(args.epochs, args.rank, args.grad_accum, args.eval_every) < 1 or min(args.max_steps, args.seed, args.compare_limit) < 0 or not np.isfinite(args.lr) or args.lr <= 0:
        p.error("Invalid training settings")
    if args.mode == "train" and args.output is None:
        p.error("Training requires --output with a NEW directory")
    if args.mode == "compare" and args.adapter is None:
        p.error("Comparison requires --adapter")
    metadata, samples, stats, summary = load_dataset(args.dataset, allow_incomplete=args.allow_incomplete)
    print(json.dumps(summary, indent=2), flush=True)
    if args.mode == "check":
        print("Data checks passed. No model loaded or trained. Visually review images separately.")
    elif args.mode == "train":
        train(args, metadata, samples, stats, summary)
    else:
        compare(args, samples, stats, summary)


if __name__ == "__main__":
    main()
