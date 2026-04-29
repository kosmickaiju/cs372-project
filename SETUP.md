# Setup

## Repository Structure
```
malware-binary-visualization/
├── src/
│   ├── 2_train.py             # creating baseline + fine-tuning ResNet
│   └── 3_demo.py              # GradCAM analysis + Gradio web demo
├── notebooks/
│   └── MalwareClassifier.ipynb  # end-to-end Colab notebook
├── malimg/                    # dataset pulled from Kaggle API, not directly in repo
│   ├── train/
│   ├── val/
│   └── test/
├── models/                    # best model saved here
├── videos/                    # demo and technical walkthrough videos
├── docs/                      # sample visualizations + CSV files
├── README.md
├── SETUP.md                   
├── ATTRIBUTION.md
└── requirements.txt
```

---

## How to Setup/Run
The simplest way to run this project is to upload the MalwareClassifier.ipynb Jupyter notebook to Google Colab (or an equivalent environment) and simply run the notebook cells from top to bottom. The notebook contains a cell that will pull the GitHub repository containing all of the necessary scripts for the project. After pulling the repo, you will be prompted to type in your Kaggle username and API token in order to set up the Kaggle API and download the MALIMG dataset. To do so, go to your Kaggle account (or make one if you do not already have one), click on your profile picture and go to Settings, scroll to the API section and click "Generate New Token", then return to the notebook and copy your username and token into the cell when prompted.

---

## Output Files
| File | Description |
|------|-------------|
| `models/best_model.pth` | Best checkpoint (saved during training) |
| `training_log.csv` | Loss and accuracy per epoch |
| `eval_summary.csv` | Final test metrics (accuracy, F1, precision, recall) |
| `gradcam_outputs/` | GradCAM heatmap images for every test sample |

---