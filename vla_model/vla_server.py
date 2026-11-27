"""Run in the openvla environment. Keeps one model loaded on localhost."""
import argparse
import base64
import io
import json
import math
from http.server import BaseHTTPRequestHandler, HTTPServer
import torch
from transformers import AutoModelForVision2Seq, AutoProcessor
from PIL import Image


def make_handler(predict, model_id, unnorm_key):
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
            self.reply(200, {"ready": True, "model": model_id,
                             "unnorm_key": unnorm_key})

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
                self.reply(200, {"action": action, "unnorm_key": unnorm_key})
            except Exception as exc:
                self.reply(500, {"error": str(exc)})
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8008)
    parser.add_argument("--model", default="openvla/openvla-7b")
    parser.add_argument("--unnorm-key", default="bridge_orig")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this environment")
    print(f"Loading {args.model} once on {torch.cuda.get_device_name(0)}...", flush=True)
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForVision2Seq.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="auto",
        trust_remote_code=True,
    ).eval()

    def predict(image, instruction):
        # # This is the reconstructed RGB image received from the simulator.
        # image.save("server_received.png")

        # # Open a preview on the first prediction only.
        # if not getattr(predict, "preview_shown", False):
        #     image.show()
        #     predict.preview_shown = True
        
        prompt = f"In: What action should the robot take to {instruction}?\nOut:"
        inputs = processor(prompt, image).to("cuda", dtype=torch.bfloat16)
        with torch.inference_mode():
            return model.predict_action(
                **inputs, unnorm_key=args.unnorm_key, do_sample=False,
            )

    server = HTTPServer(("127.0.0.1", args.port),
                        make_handler(predict, args.model, args.unnorm_key))
    print(f"Ready: http://127.0.0.1:{args.port} (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
