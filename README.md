# BUSI-CAD
### Breast Ultrasound Image Segmentation and Classification with Deep Learning

BUSI-CAD is a collaborative deep learning project exploring two complementary computer vision tasks in breast ultrasound analysis: **lesion segmentation and three-class image classification**.

The project implements two deep learning workflows:

- **U-Net:** Pixel-level segmentation of breast lesions using ultrasound images and corresponding annotation masks.
- **ResNet-50:** Image-level classification into benign, malignant, and normal categories using transfer learning.

The project focuses on deep learning architecture development, image preprocessing, model optimization, class imbalance handling, performance evaluation, and model interpretability.

> This is an academic research project intended for educational and experimental purposes. It has not been clinically validated and is not intended for medical diagnosis.

## Key Features

- Custom U-Net architecture with encoder-decoder blocks and skip connections.
- Transfer learning and selective fine-tuning using ImageNet-pretrained ResNet-50.
- Ultrasound image enhancement using bilateral filtering, histogram equalization, and CLAHE.
- Training-set augmentation and class-weighted optimization.
- Combined Binary Cross-Entropy and Dice loss for segmentation.
- Classification evaluation using accuracy, macro precision, recall, and F1-score.
- Grad-CAM visualization for exploratory model interpretability.
- Repeated stochastic forward passes for exploratory segmentation prediction analysis.

## Collaborative Contributions

Our collaborative contributions included:

- **Deep Learning Architecture Development:** Designed and implemented complementary U-Net and ResNet-50 workflows for segmentation and classification.
- **Image Processing and Data Preparation:** Developed image preprocessing workflows involving bilateral filtering, histogram equalization, CLAHE, image resizing, normalization, and mask preparation.
- **Transfer Learning and Model Optimization:** Adapted an ImageNet-pretrained ResNet-50 model through selective fine-tuning and a task-specific classification head.
- **Training Strategy:** Implemented data augmentation, class-weighted optimization, and combined BCE–Dice loss for segmentation.
- **Performance Evaluation:** Designed experiments and evaluated model performance using classification metrics and segmentation overlap measurements.
- **Model Interpretability:** Implemented Grad-CAM visualizations and exploratory stochastic segmentation analysis to investigate model predictions.
- **Experimental Analysis:** Examined training behavior, validation performance, prediction errors, and methodological limitations to identify opportunities for improvement.

---

## Dataset

The project uses the [Breast Ultrasound Images (BUSI) Dataset](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset), containing 780 ultrasound images across three categories.

| Category | Images |
|---|---:|
| Benign | 437 |
| Malignant | 210 |
| Normal | 133 |
| **Total** | **780** |

![Dataset preview](assets/dataset_preview.png)

The dataset includes ultrasound images and corresponding lesion annotation masks.

Classification uses image-level labels, while segmentation uses image-mask pairs.

The dataset is not included in this repository and must be downloaded separately.

---

# 1. Lesion Segmentation Using U-Net

## Image Preprocessing

The segmentation workflow applies several image enhancement techniques to improve image contrast and preserve lesion boundaries:

1. Bilateral filtering for noise reduction while preserving edges.
2. Histogram equalization for global contrast enhancement.
3. Contrast Limited Adaptive Histogram Equalization (CLAHE) for local contrast enhancement.

Images are resized to 256 × 256 pixels, normalized, and represented using three replicated grayscale channels.

Segmentation masks are resized using nearest-neighbor interpolation and converted into binary masks.

![Image enhancement comparison](assets/enhancement_comparison.png)

## U-Net Architecture

A custom U-Net architecture was implemented using TensorFlow/Keras.

The architecture consists of:

- Four encoder stages for feature extraction and downsampling.
- Four decoder stages for spatial reconstruction.
- Skip connections to preserve spatial information.
- Convolutional layers with batch normalization and ReLU activation.
- Dropout regularization.
- A single-channel sigmoid output for pixel-level lesion prediction.

The initial convolutional filter count is 16, with a dropout rate of 0.07.

## Training Strategy

The segmentation model is trained using the Adam optimizer for 50 epochs.

The training objective combines Binary Cross-Entropy and Soft Dice Loss:

\[
L = 0.5L_{BCE}+0.5L_{Dice}
\]

The dataset is divided into 80% training and 20% validation data using a fixed random seed.

## Segmentation Results

The recorded final-epoch validation results are:

| Metric | Result |
|---|---:|
| Soft Dice (final epoch) | 0.6979 |
| Pixel accuracy (final epoch) | 95.46% |
| Combined validation loss (final epoch) | 0.2684 |

The highest validation Soft Dice observed during training was **0.7080 at epoch 38**.

Pixel accuracy is reported alongside Dice because background pixels can dominate segmentation images. Dice provides a more direct measure of overlap between predicted and annotated lesion regions.

![Segmentation example](assets/segmentation_example.png)

---

# 2. Breast Ultrasound Classification Using ResNet-50

## Classification Task

The classification workflow predicts one of three categories:

- Benign
- Malignant
- Normal

An ImageNet-pretrained ResNet-50 architecture is adapted to the ultrasound classification task using transfer learning.

## Data Preparation and Augmentation

Images are resized to 224 × 224 pixels.

The classification dataset is divided into:

- 585 training images.
- 195 validation images.

Horizontal and vertical flip augmentation is applied to the training subset, expanding the training data to 1,170 samples.

Augmentation is performed after the train-validation split.

## Model Architecture

The classification model includes:

- ImageNet-pretrained ResNet-50 backbone.
- Selective fine-tuning of the final 12 backbone layers.
- Global max pooling.
- Dropout regularization.
- A 512-unit dense layer with ReLU activation.
- Batch normalization.
- A three-class softmax output layer.

## Training and Optimization

| Parameter | Configuration |
|---|---|
| Input resolution | 224 × 224 |
| Optimizer | Adam |
| Learning rate | 0.0005 |
| Loss function | Categorical Cross-Entropy |
| Batch size | 32 |
| Training epochs | 50 |
| Checkpoint selection | Highest validation accuracy |

To address class imbalance, frequency-based class weights are calculated from the training labels, with additional experimental weighting factors applied to malignant and normal classes.

A custom callback tracks macro precision, recall, and F1-score during training.

## Classification Results

The best recorded validation accuracy was achieved at epoch 27.

| Metric | Result |
|---|---:|
| Validation accuracy | 83.08% |
| Macro precision | 0.8152 |
| Macro recall | 0.8503 |
| Macro F1-score | 0.8250 |
| Validation images | 195 |

Macro-averaged metrics provide a more balanced assessment across the three categories.

These results represent internal validation performance rather than independent test-set performance.

---

# 3. Model Interpretability and Prediction Analysis

## Grad-CAM Visualization

Gradient-weighted Class Activation Mapping (Grad-CAM) was implemented to investigate regions associated with classification predictions.

The implementation uses the final convolutional block of ResNet-50:

`conv5_block3_out`

The visualization includes:

- Original ultrasound image.
- Class-specific activation heatmap.
- Heatmap overlay on the original image.

This provides an exploratory approach to examining the spatial features associated with individual model predictions.

The current visualization pipeline uses preprocessing that differs from the classifier training pipeline, so its outputs require further validation before interpretation.

## Stochastic Segmentation Analysis

The project also explores segmentation prediction variability through repeated stochastic forward passes.

For each selected image, 20 forward passes are performed to calculate:

- Mean predicted probability maps.
- Pixel-wise prediction variance.

This experiment provides an initial investigation into model prediction variability.

The current implementation activates batch normalization and dropout during sampling. Therefore, the resulting variance is exploratory and should not be interpreted as a validated uncertainty estimate.

---

# 4. Technologies and Tools

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras |
| Computer Vision | OpenCV, Pillow |
| Neural Network Architectures | U-Net, ResNet-50 |
| Data Processing | NumPy |
| Machine Learning Evaluation | scikit-learn |
| Visualization | Matplotlib |
| Development Environment | Google Colab, Jupyter Notebook |
| Dataset Access | Kaggle API |

---

# 5. Repository Structure

```text
BUSI-CAD/
│
├── assets/
│   ├── dataset_preview.png
│   ├── enhancement_comparison.png
│   └── segmentation_example.png
│
├── notebooks/
│   └── BUSI_CAD.ipynb
│
├── reports/
│   └── BUSI-CAD-Project-Report.pdf
│
└── README.md
```

---

# 6. Installation and Execution

The original development workflow uses Google Colab.

### Clone the repository

```bash
git clone https://github.com/houtahan/BUSI-CAD-Data-Science-Final-Project-Spring-2025
cd BUSI-CAD-Data-Science-Final-Project-Spring-2025
```

### Install dependencies

```bash
pip install tensorflow opencv-python numpy scikit-learn matplotlib pillow kaggle
```

Use package versions compatible with your Python and TensorFlow environment.

### Obtain the dataset

Download the BUSI dataset from Kaggle:

[Breast Ultrasound Images Dataset](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset)

Alternatively, use the notebook's Kaggle download workflow with your own API credentials.

Never upload Kaggle API credentials or tokens to GitHub.

### Run the notebook

Open:

`notebooks/BUSI_CAD.ipynb`

Execute the notebook cells sequentially.

A GPU-enabled environment is recommended for model training.

The notebook includes saved execution outputs and visualizations, allowing readers to inspect the experiments without rerunning the complete training process.

---

# 7. Limitations and Future Improvements

Several improvements are important for more rigorous evaluation and reproducibility.

### Data and Evaluation
- Introduce stratified classification splits.
- Investigate patient-independent train-validation-test splitting where patient identifiers are available.
- Establish an independent held-out test set.
- Report per-class classification metrics and per-image segmentation metrics.

### Model Development
- Standardize image preprocessing between classification training and Grad-CAM.
- Investigate alternative architectures and hyperparameters.
- Improve segmentation mask handling, including multiple annotations.
- Introduce validation-based checkpoint selection for segmentation.

### Model Analysis
- Separate dropout sampling from batch-normalization updates.
- Visualize prediction variance directly.
- Validate Grad-CAM using consistent input preprocessing.
- Investigate more reliable interpretability and uncertainty-analysis methods.

### Reproducibility
- Record dependency versions and random seeds.
- Preserve dataset split assignments.
- Save model checkpoints and experiment configurations.

The current experiments use random image-level validation splits without patient grouping. Consequently, they do not establish patient-independent or clinical performance.

---

# 8. Academic Background

**Project:** BUSI-CAD — Breast Ultrasound Image Segmentation and Classification with Deep Learning

**Course:** Data Science

**Institution:** Shahid Beheshti University

**Year:** 2025

**Collaborators:** Houtan Tahanha and Diana Naseh

---

*BUSI-CAD is an academic collaboration demonstrating practical experience in deep learning, computer vision, image processing, transfer learning, and experimental model evaluation.*
