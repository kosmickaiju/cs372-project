# Malware Family Classification w/ ResNet
## What It Does
The inspiration from this project comes from the work of Nataraj et al. 2011, in which machine learning image processing techniques were used to visualize and classify malware. The goal of this project is to classify malware families by converting binary executables into grayscale images (where each byte is a pixel), then fine-tuning a ResNet-50 CNN such that it is able to predict which malware family each sample most resembles. After training the model, GradCAM analysis is done on the model to determine which pixels the model weighted more heavily when making its prediction.
## Quick Start
The simplest way to run this project is to upload the MalwareClassifier.ipynb Jupyter notebook to Google Colab and simply run the notebook cells from top to bottom. The notebook contains a cell that will pull the GitHub repository containing all of the necessary scripts for the project. After pulling the repo, you will be prompted to type in your Kaggle username and API token in order to set up the Kaggle API and download the MALIMG dataset. To do so, go to your Kaggle account (or make one if you do not already have one), click on your profile picture and go to Settings, scroll to the API section and click "Generate New Token", then return to the notebook and copy your username and token into the cell when prompted.
## Video Links
Demo Video: https://youtu.be/gcHxRGhLb2M \
Technical Walkthrough: https://youtu.be/GHdVz_kEekE
## Evaluation (as of 4/26)
**Baseline Test Accuracy:** 0.3093 \
**Baseline Validation Accuracy:** 0.3185 \
**ResNet Accuracy:** 0.984 \
**(Macro) Precision:** 0.947 \
**(Macro) Recall:** 0.951 \
**(Macro) F1 Score:** 0.949
