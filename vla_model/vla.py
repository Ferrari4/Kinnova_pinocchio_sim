import torch
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor

def run_openvla_inference():
    model_id = "openvla/openvla-7b"
    print(f"--- Loading {model_id} in native bfloat16 ---")

    # 1. Load processor and model
    print("Loading processor and model...")
    processor = AutoProcessor.from_pretrained(
        model_id,
        trust_remote_code=True,
    )

    model = AutoModelForVision2Seq.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    # 2. Load the input image
    image_path = "image2.jpg"
    image = Image.open(image_path).convert("RGB")
    print(f"Successfully loaded image: {image_path}")

    # 3. Define the text instruction
    instruction = "pick up the red block"
    prompt = (
        f"In: What action should the robot take to {instruction}?\nOut:"
    )

    print(f"Preprocessing inputs for task: '{instruction}'...")
    inputs = processor(prompt, image).to(
        "cuda",
        dtype=torch.bfloat16,
    )

    # 4. Run inference
    print("Running forward pass...")
    with torch.inference_mode():
        action = model.predict_action(
            **inputs,
            unnorm_key="bridge_orig",
            do_sample=False,
        )

    # 5. Output results
    print("\n" + "=" * 50)
    print("SUCCESS: Predicted Action Vector:")
    print(action)
    print("Format: [dx, dy, dz, droll, dpitch, dyaw, gripper]")
    print("=" * 50)


if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available. A GPU is required.")
    else:
        run_openvla_inference()