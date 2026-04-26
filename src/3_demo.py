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

# config
DATA_DIR = Path("malimg_dataset")
CHECKPOINT = Path("best_model.pth")
IMG_SIZE = (224, 224)
GRADCAM_OUT = Path("gradcam_outputs")

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

DEVICE = ("cuda" if torch.cuda.is_available() else "mps"  if torch.backends.mps.is_available() else "cpu")

# load model + classes
def load_model_and_classes():
    train_dataset = datasets.ImageFolder(DATA_DIR / "train")
    classes = train_dataset.classes
    num_classes = len(classes)

    model = models.resnet50(weights=None)
    in_features = model.fc.in_features
    model.fc = torch.nn.Sequential(torch.nn.Dropout(p=0.4), torch.nn.Linear(in_features, 512), torch.nn.ReLU(), torch.nn.Dropout(p=0.2), torch.nn.Linear(512, num_classes),)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE))
    model.eval().to(DEVICE)
    return model, classes


# binary to image conversion
def binary_to_image(binary_data: bytes, size: tuple = IMG_SIZE) -> Image.Image:
    arr = np.frombuffer(binary_data, dtype=np.uint8)
    n = len(arr)
    width = int(np.ceil(np.sqrt(n)))
    padded = np.pad(arr, (0, width * width - n), constant_values=0)
    img_arr = padded.reshape(width, width)
    img = Image.fromarray(img_arr, mode="L").convert("RGB")
    img = img.resize(size, Image.LANCZOS)
    return img


def preprocess_image(img: Image.Image) -> torch.Tensor:
    transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),])
    return transform(img).unsqueeze(0).to(DEVICE)   # add batch dim: (1, 3, H, W)

# GradCAM
def apply_gradcam(model, img_tensor: torch.Tensor, img_rgb: np.ndarray, target_class: int) -> np.ndarray:
    target_layers = [model.layer4[-1]]   # last residual block
    targets = [ClassifierOutputTarget(target_class)]

    with GradCAM(model=model, target_layers=target_layers) as cam:
        grayscale_cam = cam(input_tensor=img_tensor, targets=targets)[0]

    img_float = img_rgb.astype(np.float32) / 255.0
    visualization = show_cam_on_image(img_float, grayscale_cam, use_rgb=True)
    return visualization


# Gradio - web app

def predict_file(file_obj):
    model, classes = load_model_and_classes()

    if isinstance(file_obj, str):
        binary_data = Path(file_obj).read_bytes()
    else:
        binary_data = file_obj.read()

    img_pil  = binary_to_image(binary_data)
    img_rgb  = np.array(img_pil)
    img_tensor = preprocess_image(img_pil)

    with torch.no_grad():
        logits = model(img_tensor)[0]              
        probs  = torch.softmax(logits, dim=0)      

    top5_probs, top5_idx = probs.topk(5)
    top5 = {
        classes[i]: float(p)
        for i, p in zip(top5_idx.tolist(), top5_probs.tolist())
    }

    pred_class = top5_idx[0].item()
    cam_img    = apply_gradcam(model, img_tensor, img_rgb, pred_class)

    pred_label = f"Predicted family: {classes[pred_class]}"
    return img_pil, Image.fromarray(cam_img), top5, pred_label


def launch_demo():
    with gr.Blocks(title="Malware Family Classifier") as demo:
        gr.Markdown("## Malware Binary Visualizer & Classifier")
        gr.Markdown("Upload a Windows executable (`.exe`, `.dll`) or any binary file. " "The model converts it to a grayscale image and classifies its malware family.")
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


# batch GradCAM

def run_batch_gradcam():
    model, classes = load_model_and_classes()
    test_dataset = datasets.ImageFolder(DATA_DIR / "test")
    GRADCAM_OUT.mkdir(exist_ok=True)

    print(f"Generating GradCAM for {len(test_dataset)} test images...")

    correct = 0
    for idx, (img_tensor_raw, label) in enumerate(test_dataset):
        img_path = Path(test_dataset.samples[idx][0])
        img_pil = Image.open(img_path).convert("RGB")
        img_rgb = np.array(img_pil)

        transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),])
        img_tensor = transform(img_pil).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            logits = model(img_tensor)[0]
            pred = logits.argmax().item()

        is_correct = (pred == label)
        correct += int(is_correct)

        out_dir = GRADCAM_OUT / classes[label]
        out_dir.mkdir(parents=True, exist_ok=True)
        cam_img = apply_gradcam(model, img_tensor, img_rgb, pred)
        status  = "correct" if is_correct else f"wrong_{classes[pred]}"
        out_path = out_dir / f"{img_path.stem}_{status}.png"
        Image.fromarray(cam_img).save(out_path)

    print(f"\nTest accuracy: {correct}/{len(test_dataset)} = {correct/len(test_dataset):.4f}")
    print(f"GradCAM images saved to: {GRADCAM_OUT.resolve()}")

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