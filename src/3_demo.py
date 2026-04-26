"""
Phase 3 + 4: GradCAM Visualization & Demo Tool
===============================================
Two things in one script:

1. GRADCAM — Given a malware binary, shows a heatmap overlay of *which bytes*
   the model focused on to make its prediction. This is the most interesting
   result for a cybersecurity audience: does the model look at the file header?
   Import tables? Packed sections?

2. GRADIO DEMO — A drag-and-drop web app you can share. Upload a binary file,
   get back: the binary visualization, the predicted malware family, confidence
   scores, and the GradCAM heatmap.

HOW TO RUN:
  pip install torch torchvision grad-cam gradio Pillow numpy

  # Visualize GradCAM for all test images and save them:
  python 3_demo.py --mode gradcam

  # Launch the interactive web demo:
  python 3_demo.py --mode demo

  # Gradio will print a local URL (and optionally a public share link).
"""

import argparse
import io
import struct
from pathlib import Path

import numpy as np
import torch
import gradio as gr
from PIL import Image
from torchvision import datasets, models, transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

# ── Config ────────────────────────────────────────────────────────────────────

DATA_DIR   = Path("malimg")
CHECKPOINT = Path("best_model.pth")
IMG_SIZE   = (224, 224)
GRADCAM_OUT = Path("gradcam_outputs")

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

DEVICE = (
    "cuda" if torch.cuda.is_available() else
    "mps"  if torch.backends.mps.is_available() else
    "cpu"
)

# ── Load model & class names ──────────────────────────────────────────────────

def load_model_and_classes():
    """Rebuild the model architecture and load the saved weights."""
    # We need the class list from the training data to map index → family name
    train_dataset = datasets.ImageFolder(DATA_DIR / "train")
    classes = train_dataset.classes
    num_classes = len(classes)

    # Rebuild the same architecture used in training
    model = models.resnet50(weights=None)     # no pretrained weights this time
    in_features = model.fc.in_features
    model.fc = torch.nn.Sequential(
        torch.nn.Dropout(p=0.4),
        torch.nn.Linear(in_features, 512),
        torch.nn.ReLU(),
        torch.nn.Dropout(p=0.2),
        torch.nn.Linear(512, num_classes),
    )
    model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE))
    model.eval().to(DEVICE)
    return model, classes


# ── Binary → image conversion ─────────────────────────────────────────────────

def binary_to_image(binary_data: bytes, size: tuple = IMG_SIZE) -> Image.Image:
    """
    Convert raw binary bytes into a grayscale image.

    Each byte (0-255) becomes one pixel. We reshape the flat byte array
    into a 2D grid (roughly square) and then resize to the target size.
    This is the core technique from Nataraj et al. (2011).
    """
    arr = np.frombuffer(binary_data, dtype=np.uint8)
    # Make the image roughly square
    n = len(arr)
    width = int(np.ceil(np.sqrt(n)))
    # Pad to fill the square
    padded = np.pad(arr, (0, width * width - n), constant_values=0)
    img_arr = padded.reshape(width, width)
    img = Image.fromarray(img_arr, mode="L").convert("RGB")
    img = img.resize(size, Image.LANCZOS)
    return img


def preprocess_image(img: Image.Image) -> torch.Tensor:
    """Normalize a PIL image into a model-ready tensor."""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return transform(img).unsqueeze(0).to(DEVICE)   # add batch dim: (1, 3, H, W)


# ── GradCAM ───────────────────────────────────────────────────────────────────

def apply_gradcam(model, img_tensor: torch.Tensor, img_rgb: np.ndarray,
                  target_class: int) -> np.ndarray:
    """
    Apply GradCAM to produce a heatmap over the input image.

    GradCAM works by:
      1. Running a forward pass and recording activations at the target layer.
      2. Computing gradients of the target class score w.r.t. those activations.
      3. Weighting the activation maps by their gradients → coarse heatmap.
      4. Upsampling to input resolution and overlaying on the original image.

    We target layer4 (the last convolutional block of ResNet), which captures
    the highest-level spatial features.
    """
    target_layers = [model.layer4[-1]]   # last residual block
    targets = [ClassifierOutputTarget(target_class)]

    with GradCAM(model=model, target_layers=target_layers) as cam:
        grayscale_cam = cam(input_tensor=img_tensor, targets=targets)[0]

    # img_rgb must be float32 in [0, 1] for the overlay function
    img_float = img_rgb.astype(np.float32) / 255.0
    visualization = show_cam_on_image(img_float, grayscale_cam, use_rgb=True)
    return visualization


# ── Gradio demo ───────────────────────────────────────────────────────────────

def predict_file(file_obj):
    """
    Gradio callback: takes an uploaded file, returns predictions + visuals.
    This function is called every time a user uploads something in the web UI.
    """
    model, classes = load_model_and_classes()

    # Read the uploaded file as raw bytes
    if isinstance(file_obj, str):
        binary_data = Path(file_obj).read_bytes()
    else:
        binary_data = file_obj.read()

    # Convert binary → image
    img_pil  = binary_to_image(binary_data)
    img_rgb  = np.array(img_pil)
    img_tensor = preprocess_image(img_pil)

    # Forward pass
    with torch.no_grad():
        logits = model(img_tensor)[0]              # shape: (num_classes,)
        probs  = torch.softmax(logits, dim=0)      # convert to probabilities

    # Top-5 predictions
    top5_probs, top5_idx = probs.topk(5)
    top5 = {
        classes[i]: float(p)
        for i, p in zip(top5_idx.tolist(), top5_probs.tolist())
    }

    # GradCAM on top prediction
    pred_class = top5_idx[0].item()
    cam_img    = apply_gradcam(model, img_tensor, img_rgb, pred_class)

    pred_label = f"Predicted family: {classes[pred_class]}"
    return img_pil, Image.fromarray(cam_img), top5, pred_label


def launch_demo():
    """Build and launch the Gradio interface."""
    with gr.Blocks(title="Malware Family Classifier") as demo:
        gr.Markdown("## Malware Binary Visualizer & Classifier")
        gr.Markdown(
            "Upload a Windows executable (`.exe`, `.dll`) or any binary file. "
            "The model converts it to a grayscale image and classifies its malware family."
        )

        with gr.Row():
            file_input = gr.File(label="Upload binary file", file_types=["*"])

        with gr.Row():
            bin_image   = gr.Image(label="Binary visualization")
            cam_image   = gr.Image(label="GradCAM heatmap (what the model sees)")

        with gr.Row():
            label_out   = gr.Label(label="Top-5 predictions", num_top_classes=5)
            pred_text   = gr.Textbox(label="Top prediction")

        file_input.change(
            fn=predict_file,
            inputs=[file_input],
            outputs=[bin_image, cam_image, label_out, pred_text],
        )

    demo.launch(share=True)   # share=True generates a public URL for your demo


# ── Batch GradCAM ─────────────────────────────────────────────────────────────

def run_batch_gradcam():
    """
    Run GradCAM over all test images and save overlays to disk.
    Useful for your report — pick the most visually interesting examples.
    """
    model, classes = load_model_and_classes()
    test_dataset = datasets.ImageFolder(DATA_DIR / "test")
    GRADCAM_OUT.mkdir(exist_ok=True)

    print(f"Generating GradCAM for {len(test_dataset)} test images...")

    correct = 0
    for idx, (img_tensor_raw, label) in enumerate(test_dataset):
        img_path  = Path(test_dataset.samples[idx][0])
        img_pil   = Image.open(img_path).convert("RGB")
        img_rgb   = np.array(img_pil)

        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        img_tensor = transform(img_pil).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            logits = model(img_tensor)[0]
            pred   = logits.argmax().item()

        is_correct = (pred == label)
        correct += int(is_correct)

        # Save GradCAM image (organized by true family, named with prediction)
        out_dir = GRADCAM_OUT / classes[label]
        out_dir.mkdir(parents=True, exist_ok=True)
        cam_img = apply_gradcam(model, img_tensor, img_rgb, pred)
        status  = "correct" if is_correct else f"wrong_{classes[pred]}"
        out_path = out_dir / f"{img_path.stem}_{status}.png"
        Image.fromarray(cam_img).save(out_path)

    print(f"\nTest accuracy: {correct}/{len(test_dataset)} = {correct/len(test_dataset):.4f}")
    print(f"GradCAM images saved to: {GRADCAM_OUT.resolve()}")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["gradcam", "demo"],
        default="demo",
        help="'gradcam' saves heatmaps for all test images; 'demo' launches the web app",
    )
    args = parser.parse_args()

    if args.mode == "gradcam":
        run_batch_gradcam()
    else:
        launch_demo()