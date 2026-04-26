# Setup & Installation

## Repository Structure

```
malware-binary-visualization/
├── src/
│   ├── 2_train.py             # ResNet-50 fine-tuning
│   └── 3_demo.py              # GradCAM export + Gradio web demo
├── notebooks/
│   └── MalwareClassifier.ipynb  # end-to-end Colab notebook
├── malimg/                    # downloaded from Kaggle (not committed)
│   ├── train/
│   ├── val/
│   └── test/
├── models/                    # save best_model.pth here
├── videos/                    # demo and technical walkthrough videos
├── docs/                      # additional documentation
├── README.md
├── SETUP.md                   # this file
├── ATTRIBUTION.md
└── requirements.txt
```

---

## Option A — Google Colab (Recommended)

This is the easiest path and requires no local GPU.

**Step 1.** Open the notebook in Colab by clicking the badge in the README, or going to [colab.research.google.com](https://colab.research.google.com) → File → Open notebook → GitHub → paste this repo URL.

**Step 2.** Set the runtime to GPU: Runtime → Change runtime type → T4 GPU → Save.

**Step 3.** Run all cells top-to-bottom (Runtime → Run all, or Shift+Enter through each cell).

**Step 4.** When the Kaggle cell runs, you will be prompted to upload a `kaggle.json` API key file. To get one:
  1. Go to [kaggle.com](https://kaggle.com) → your profile picture → Settings
  2. Scroll to the API section → Create New Token
  3. A `kaggle.json` file will download — upload it when prompted

**Step 5.** When the Google Drive cell runs, authorize Drive access so your trained checkpoint persists between sessions.

The notebook will handle everything else: dataset download, training (~12 min on T4), GradCAM, evaluation, and launching the Gradio demo.

---

## Option B — Local Installation

**Requirements:** Python 3.10+, pip, and a CUDA-capable GPU (strongly recommended).

**Step 1.** Clone the repository.
```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
cd YOUR_REPO_NAME
```

**Step 2.** Install dependencies.
```bash
pip install -r requirements.txt
```

**Step 3.** Download the MALIMG dataset.

Option A — via Kaggle CLI (requires `kaggle.json` configured at `~/.kaggle/kaggle.json`):
```bash
pip install kaggle
kaggle datasets download -d manmandes/malimg --unzip
```

Option B — manually: download and unzip from [kaggle.com/datasets/manmandes/malimg](https://www.kaggle.com/datasets/manmandes/malimg) into the repo root. You should end up with a `malimg/` folder containing `train/`, `val/`, and `test/` subfolders, each with 25 family subfolders inside.

The dataset is already pre-split — no further preparation needed.

**Step 4.** Train the model. The best checkpoint is saved to `models/best_model.pth`.
```bash
python src/2_train.py
```
Expected training time: ~12 minutes on a T4 GPU, ~90 minutes on CPU.

**Step 5A.** Generate GradCAM heatmaps for all test images.
```bash
python src/3_demo.py --mode gradcam
```
Output goes to `gradcam_outputs/<family>/`.

**Step 5B.** Launch the interactive Gradio web demo.
```bash
python src/3_demo.py --mode demo
```
Open the printed local URL in your browser. Upload any `.exe` or `.dll` to classify it.

---

## Output Files

After running the full pipeline, you will have:

| File | Description |
|------|-------------|
| `malimg/` | Pre-split dataset (train/val/test, downloaded from Kaggle) |
| `models/best_model.pth` | Best checkpoint (saved during training) |
| `training_log.csv` | Loss and accuracy per epoch |
| `eval_summary.csv` | Final test metrics (accuracy, F1, precision, recall, throughput) |
| `gradcam_outputs/` | GradCAM heatmap images for every test sample |

---

## Troubleshooting

**`num_workers` error on Windows:** Set `NUM_WORKERS = 0` at the top of `src/2_train.py`.

**CUDA out of memory:** Reduce `BATCH_SIZE` from 32 to 16 in `src/2_train.py`.

**`ModuleNotFoundError: No module named google.colab`:** You are running the notebook locally. Comment out the `drive.mount(...)` cell and set `DRIVE_DIR` to a local path like `'models'`.

**Kaggle download fails:** Make sure `~/.kaggle/kaggle.json` has permissions `600` (`chmod 600 ~/.kaggle/kaggle.json`).