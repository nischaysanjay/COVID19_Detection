## COVID19_Detection

This repository contains code and resources for COVID-19 detection using deep learning models. The project implements CNN and ResNet-50 architectures for detecting COVID-19 from chest X-ray images.

# Contents

1. **app.py**: Main Streamlit web application for COVID-19 detection. Provides a user-friendly interface for:
   - Single image prediction using CNN or ResNet-50 models
   - Batch prediction for multiple images
   - Real-time results with confidence scores

2. **detect_covid19_cnn.py**: Training script for the Convolutional Neural Network (CNN) model. Trains a custom CNN architecture on chest X-ray images.

3. **detect_covid19_resnet50.py**: Training script for the ResNet-50 model. Uses transfer learning with a pretrained ResNet-50 architecture.

# Model Files

- `best_cnn_model.pth`: Trained CNN model weights
- `best_resnet50_model.pth`: Trained ResNet-50 model weights
- `cnn_label_encoder.joblib`: Label encoder for CNN model
- `resnet50_label_encoder.joblib`: Label encoder for ResNet-50 model

# Installation

## Step 1: Install PyTorch with CUDA

First, install PyTorch with CUDA support. Choose the command based on your CUDA version:

**For CUDA 11.8:**
```bash
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
```

**For CUDA 12.1:**
```bash
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
```

Or visit [PyTorch's official website](https://pytorch.org/get-started/locally/) for the latest installation command matching your system.

## Step 2: Install Other Dependencies

Install the remaining dependencies:

```bash
pip install -r requirements.txt
```

**Note:** If you already have PyTorch with CUDA installed, you can skip Step 1 and proceed directly to Step 2.

# Usage

## Running the Web Application

```bash
streamlit run app.py
```

The application will open in your browser, allowing you to upload chest X-ray images and get predictions using either the CNN or ResNet-50 model.

## Training Models

To train the CNN model:
```bash
python detect_covid19_cnn.py
```

To train the ResNet-50 model:
```bash
python detect_covid19_resnet50.py
```

**Note**: Make sure to update the dataset paths in the training scripts before running them.

# Project Overview

COVID-19 has had a global impact, and rapid, accurate detection is crucial for containing its spread. This project leverages deep learning for effective COVID-19 detection from chest X-ray images. By implementing CNN and ResNet-50 architectures, it compares the effectiveness of different models in identifying COVID-19 infections.
