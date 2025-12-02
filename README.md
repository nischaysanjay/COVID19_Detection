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
