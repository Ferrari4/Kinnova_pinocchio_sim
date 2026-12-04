"""Serve base OpenVLA or a Kinova LoRA checkpoint on localhost."""

import argparse
import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import math
from pathlib import Path

from PIL import Image


def make_handler(predict, metadata):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, payload):
            body = json.dumps(payload, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path != "/health":
                return self.reply(404, {"error": "Unknown endpoint"})
            self.reply(200, {"ready": True, **metadata})

        def do_POST(self):
            if self.path != "/predict":
                return self.reply(404, {"error": "Unknown endpoint"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 8 * 1024 * 1024:
                    raise ValueError("Request must be between 1 byte and 8 MiB")
                payload = json.loads(self.rfile.read(length))
                instruction = payload["instruction"]
                if not isinstance(instruction, str) or not instruction.strip():
                    raise ValueError("A nonempty instruction is required")
                png = base64.b64decode(payload["image_png"], validate=True)
                with Image.open(io.BytesIO(png)) as source:
                    if source.width * source.height > 4_000_000:
                        raise ValueError("Image is too large")
                    image = source.convert("RGB")
            except Exception as exc:
                return self.reply(400, {"error": str(exc)})

            try:
                action = [float(x) for x in predict(image, instruction)]
                if len(action) != 7 or not all(math.isfinite(x) for x in action):
                    raise ValueError("Model must return seven finite action values")
                self.reply(200, {"action": action, "unnorm_key": metadata["unnorm_key"]})
            except Exception as exc:
                return self.reply(500, {"error": str(exc)})

    return Handler


def resolve_adapter(path):
    folder = path.resolve()
    best_file = folder / "best.json"
    if best_file.is_file():
        best = json.loads(best_file.read_text(encoding="utf-8"))
        checkpoint = (folder / best["adapter"]).resolve()
        if not checkpoint.is_relative_to(folder):
            raise ValueError(f"Checkpoint in {best_file} points outside the run folder")
        folder = checkpoint
    return folder


def load_predictor(args):
    import numpy as np
    import torch
    from transformers import AutoModelForVision2Seq, AutoProcessor, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this environment")

    model_id = args.model
    revision = {}
    load_kwargs = {"torch_dtype": torch.bfloat16, "device_map": "auto"}
    metadata = {"model": model_id, "unnorm_key": args.unnorm_key or "bridge_orig"}

    if args.adapter is not None:
        from peft import PeftModel

        checkpoint = resolve_adapter(args.adapter)
        info = json.loads((checkpoint / "training_info.json").read_text(encoding="utf-8"))
        stats = json.loads((checkpoint / "dataset_statistics.json").read_text(encoding="utf-8"))
        model_id = info["base_model"]
        revision = {"revision": info["resolved_revision"]}
        key = args.unnorm_key or info["unnorm_key"]
        if key not in stats:
            raise ValueError(f"Action scaling key {key!r} is missing from {checkpoint}")
        action_stats = stats[key]["action"]
        precision = info["precision"]
        if precision not in ("4bit", "bf16"):
            raise ValueError(f"Unsupported checkpoint precision: {precision}")
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("The Kinova checkpoint requires a CUDA GPU with BF16 support")
        load_kwargs.update(device_map={"": 0}, low_cpu_mem_usage=True, attn_implementation="sdpa")
        if precision == "4bit":
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                llm_int8_skip_modules=["vision_backbone", "projector", "lm_head"],
            )
        metadata.update(
            model=f"{model_id} + {checkpoint.parent.name}/{checkpoint.name}",
            base_model=model_id,
            adapter=str(checkpoint),
            unnorm_key=key,
            action_duration_s=info.get("summary", {}).get("action_duration_s"),
        )

    print(f"Loading {metadata['model']} on {torch.cuda.get_device_name(0)}...", flush=True)
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True, **revision)
    base = AutoModelForVision2Seq.from_pretrained(
        model_id, trust_remote_code=True, **revision, **load_kwargs,
    ).eval()
    device = torch.device("cuda:0")

    if args.adapter is None:
        def predict(image, instruction):
            prompt = f"In: What action should the robot take to {instruction}?\nOut:"
            inputs = processor(prompt, image).to(device, dtype=torch.bfloat16)
            with torch.inference_mode():
                return base.predict_action(
                    **inputs, unnorm_key=metadata["unnorm_key"], do_sample=False,
                )

        return predict, metadata

    adapter_model = PeftModel.from_pretrained(base, checkpoint, is_trainable=False).eval()
    tokenizer = processor.tokenizer
    if base.config.n_action_bins != 256 or base.vocab_size != tokenizer.vocab_size:
        raise ValueError("Unexpected OpenVLA action tokenizer configuration")
    boundaries = np.linspace(-1.0, 1.0, 256)
    centers = (boundaries[:-1] + boundaries[1:]) / 2
    lo = np.asarray(action_stats["q01"])
    hi = np.asarray(action_stats["q99"])
    mask = np.asarray(action_stats.get("mask", [True] * 7))

    def predict(image, instruction):
        # Match the trainer's compare mode for input preparation and decoding.
        prompt = f"In: What action should the robot take to {instruction.strip().lower()}?\nOut:"
        ids = list(tokenizer(prompt, add_special_tokens=True).input_ids)
        if ids[-1] == tokenizer.eos_token_id:
            raise ValueError("Tokenizer appended EOS to the prompt")
        if ids[-1] != 29871:
            ids.append(29871)
        input_ids = torch.tensor([ids], device=device)
        pixels = processor.image_processor.apply_transform(image)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            generated = adapter_model.get_base_model().generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                pixel_values=pixels.unsqueeze(0).to(device=device, dtype=torch.bfloat16),
                min_new_tokens=7,
                max_new_tokens=7,
                do_sample=False,
                use_cache=True,
            )
        tokens = generated[0, len(ids):].cpu().numpy()
        if len(tokens) != 7:
            raise ValueError("Expected seven generated action tokens")
        normalized = centers[np.clip(base.vocab_size - tokens - 1, 0, len(centers) - 1)]
        return np.where(mask, lo + (normalized + 1) * 0.5 * (hi - lo), normalized)

    return predict, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8008)
    parser.add_argument("--model", default="openvla/openvla-7b", help="Base model when no adapter is supplied")
    parser.add_argument("--unnorm-key", help="Override the action scaling key")
    parser.add_argument("--adapter", type=Path, help="LoRA checkpoint or training run folder containing best.json")
    args = parser.parse_args()

    predict, metadata = load_predictor(args)
    with HTTPServer(("127.0.0.1", args.port), make_handler(predict, metadata)) as server:
        print(f"Ready: http://127.0.0.1:{server.server_port} (Ctrl+C to stop)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
