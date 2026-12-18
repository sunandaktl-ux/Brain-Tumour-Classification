# Explainable AI for Brain Tumor Classification from MRI Scans

Code for the Master's thesis **"An Explainable Artificial Intelligence Approach for Automated Brain Tumor Classification Using MRI Scans"**.

## What this project does

The notebook classifies brain MRI scans into four classes (glioma, meningioma, pituitary tumour, no tumour) and checks how far the results and their explanations can be trusted:

1. **Duplicate audit:** every test image is compared with the training images using a 64-bit perceptual hash, and accuracy is reported on duplicate-free test subsets.
2. **Model comparison:** a baseline CNN trained from scratch, ResNet50 and EfficientNetB0 (both fine-tuned from ImageNet weights), with 95% bootstrap confidence intervals.
3. **Explanations:** Grad-CAM, Grad-CAM++, Score-CAM, occlusion sensitivity and LIME.
4. **Faithfulness test:** deletion and insertion curves against a random-heatmap control.

## Main results

| Test set | Baseline CNN | ResNet50 | EfficientNetB0 |
|---|---|---|---|
| Full test set (800 images) | 86.4% | 95.2% | 94.8% |
| No copies within hash distance 5 (434 images) | 76.7% | 91.9% | 90.8% |

All five explanation methods were more faithful than a random heatmap on 20 correctly classified test images. Full results are in the thesis.

## Repository contents

| File | Description |
|---|---|
| `brain_tumor_classification_thesis.ipynb` | Complete code with the outputs reported in the thesis |
| `README.md` | This file |

## Trained model files

The notebook saves three trained models. They are too large for GitHub (about 490 MB in total), so they are stored separately:

| File | Model | Size | Created in notebook |
|---|---|---|---|
| `Brain_Tumor_Model.h5` | Baseline CNN | ~154 MB | Section 3 |
| `resnet50.keras` | ResNet50 (fine-tuned) | ~284 MB | Section 5 |
| `efficientnetb0.keras` | EfficientNetB0 (fine-tuned) | ~49 MB | Section 5 |

Download: [add your Google Drive link here]

`Brain_Tumor_Model.h5` is loaded again in Section 4 (duplicate audit), so keep it in the same folder as the notebook if you skip the training step.

## Dataset

Brain Tumor MRI Dataset by Masoud Nickparvar on Kaggle (7,200 images, four classes):
https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset

The notebook downloads it automatically with `kagglehub`. The Training folder (5,600 images) is used for training, and the Testing folder (1,600 images) is split in half into validation and test sets with `random_state=42`.

## How to run

### Option 1: Google Colab (recommended)

The thesis results were produced in Google Colab with an NVIDIA T4 GPU.

1. Open [Google Colab](https://colab.research.google.com) and choose **File → Upload notebook**, then select `brain_tumor_classification_thesis.ipynb`.
2. Turn on the GPU: **Runtime → Change runtime type → T4 GPU → Save**.
3. Run the cells from top to bottom (**Runtime → Run all**). The first cell installs `kagglehub`, `lime` and `imagehash`.
4. If Kaggle asks you to sign in when the dataset downloads, log in with your Kaggle account or add your Kaggle API key in Colab.

Full training of the three models and the faithfulness test take roughly one to two hours on a T4 GPU.

### Option 2: Local machine

1. Install Python 3 and clone the repository:
   ```bash
   git clone https://github.com/<your-username>/<repo-name>.git
   cd <repo-name>
   ```
2. Create a virtual environment and install the libraries:
   ```bash
   python -m venv venv
   source venv/bin/activate        # Windows: venv\Scripts\activate
   pip install tensorflow numpy pandas scikit-learn matplotlib seaborn opencv-python pillow scikit-image kagglehub lime imagehash jupyter
   ```
3. Start Jupyter and open the notebook:
   ```bash
   jupyter notebook brain_tumor_classification_thesis.ipynb
   ```
The notebook saves and loads the model files in the folder you run it from, so no path needs changing.

A GPU is strongly recommended. Training on a CPU is very slow.

## Environment used for the thesis

| Item | Version |
|---|---|
| Platform | Google Colab, NVIDIA T4 GPU (15 GB) |
| Python | 3.13.16 |
| TensorFlow / Keras | 2.21.0 / 3.13.2 |
| NumPy / pandas / scikit-learn | 2.4.6 / 2.2.3 / 1.6.1 |
| matplotlib / OpenCV | 3.10.0 / 5.1.0.95 |
| kagglehub / lime | 1.0.3 / 0.2.0.1 |

Random seeds: data split 42; bootstrap of the accuracies 42; image selection and explanation statistics 0. Model training was not seeded, so re-running the training can give slightly different numbers.

## Notebook structure

1. Setup
2. Data
3. Baseline CNN
4. Duplicate audit of the test set
5. Pretrained networks: ResNet50 and EfficientNetB0
6. Accuracy on the full and duplicate-free test sets (RQ1)
7. Explanations (RQ4)
8. Faithfulness: deletion and insertion curves
9. Class-wise error analysis (RQ2)

## Limitations

- One training run per model.
- The hash audit cannot detect mirrored copies or different slices of the same patient, because the dataset has no patient IDs.
- The faithfulness test uses 20 images, all correctly classified.

## Licence and use

This code was written for academic research. It is not a medical device and must not be used for clinical diagnosis.
