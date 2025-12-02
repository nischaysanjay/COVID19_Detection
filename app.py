import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.models import resnet50
from PIL import Image
import joblib
import os
from io import BytesIO
import pandas as pd

# --- CNN Model Definition ---
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3)
        self.dropout = nn.Dropout(0.5)
        self.fc1 = nn.Linear(32 * 14 * 14, 128)
        self.fc2 = nn.Linear(128, 2)
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 32 * 14 * 14)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)

# --- Error Handling & Device Setup ---
def get_device():
    """Get available device with error handling"""
    if torch.cuda.is_available():
        return "cuda"
    else:
        return "cpu"

def check_file_exists(filepath, file_type="Model"):
    """Check if file exists, raise error if not"""
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"{file_type} file not found at '{filepath}'. "
            f"Please ensure the file exists. You may need to run the training scripts first."
        )

def validate_image_file(file):
    """Validate uploaded image file"""
    if file is None:
        return False, "No file uploaded"
    
    # Check file extension
    valid_extensions = ['.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG']
    file_extension = os.path.splitext(file.name)[1] if hasattr(file, 'name') else None
    
    if file_extension and file_extension not in valid_extensions:
        return False, f"Unsupported file type: {file_extension}. Please upload PNG, JPG, or JPEG images."
    
    # Try to open and verify image
    try:
        if isinstance(file, BytesIO):
            file.seek(0)  # Reset file pointer
        img = Image.open(file)
        img.verify()  # Verify it's a valid image
        return True, "Valid image"
    except Exception as e:
        return False, f"Invalid image file: {str(e)}. Please upload a valid image file."

# --- Cached Model Loading Functions ---
@st.cache_resource
def load_cnn_model(model_path="best_cnn_model.pth", le_path="cnn_label_encoder.joblib"):
    """Load CNN model and label encoder with caching"""
    try:
        check_file_exists(model_path, "CNN Model")
        check_file_exists(le_path, "CNN Label Encoder")
        
        device = get_device()
        le = joblib.load(le_path)
        model = SimpleCNN().to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        return model, le, device
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()
    except Exception as e:
        st.error(f"Error loading CNN model: {str(e)}")
        st.stop()

@st.cache_resource
def load_resnet50_model(model_path="best_resnet50_model.pth", le_path="resnet50_label_encoder.joblib"):
    """Load ResNet-50 model and label encoder with caching"""
    try:
        check_file_exists(model_path, "ResNet-50 Model")
        check_file_exists(le_path, "ResNet-50 Label Encoder")
        
        device = get_device()
        le = joblib.load(le_path)
        model = resnet50()
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, len(le.classes_))
        model = model.to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        return model, le, device
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()
    except Exception as e:
        st.error(f"Error loading ResNet-50 model: {str(e)}")
        st.stop()

# --- Prediction Functions ---
def predict_cnn_single(image, model, le, device, transform):
    """Predict single image with CNN"""
    try:
        if isinstance(image, str):
            img = Image.open(image).convert("RGB")
        else:
            image.seek(0)  # Reset file pointer
            img = Image.open(BytesIO(image.read())).convert("RGB")
        
        image_tensor = transform(img).unsqueeze(0).to(device)
        
        with torch.no_grad():
            output = model(image_tensor)
            probabilities = F.softmax(output, dim=1)
            predicted_idx = output.argmax(1).item()
            confidence = probabilities[0][predicted_idx].item()
        
        predicted_label = le.inverse_transform([predicted_idx])[0]
        return predicted_label.capitalize(), confidence
    except Exception as e:
        raise Exception(f"Error during prediction: {str(e)}")

def predict_resnet50_single(image, model, le, device, transform):
    """Predict single image with ResNet-50"""
    try:
        if isinstance(image, str):
            img = Image.open(image).convert("RGB")
        else:
            image.seek(0)  # Reset file pointer
            img = Image.open(BytesIO(image.read())).convert("RGB")
        
        image_tensor = transform(img).unsqueeze(0).to(device)
        
        with torch.no_grad():
            output = model(image_tensor)
            probabilities = F.softmax(output, dim=1)
            predicted_idx = output.argmax(1).item()
            confidence = probabilities[0][predicted_idx].item()
        
        predicted_label = le.inverse_transform([predicted_idx])[0]
        return predicted_label.capitalize(), confidence
    except Exception as e:
        raise Exception(f"Error during prediction: {str(e)}")

def predict_cnn_batch(images, model, le, device):
    """Predict batch of images with CNN"""
    IMG_SIZE = 64
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    results = []
    for idx, image in enumerate(images):
        try:
            is_valid, message = validate_image_file(image)
            if not is_valid:
                results.append({
                    "Image": image.name if hasattr(image, 'name') else f"Image {idx+1}",
                    "Prediction": "Error",
                    "Confidence": 0.0,
                    "Status": message
                })
                continue
            
            predicted_label, confidence = predict_cnn_single(image, model, le, device, transform)
            results.append({
                "Image": image.name if hasattr(image, 'name') else f"Image {idx+1}",
                "Prediction": predicted_label,
                "Confidence": f"{confidence*100:.2f}%",
                "Status": "Success"
            })
        except Exception as e:
            results.append({
                "Image": image.name if hasattr(image, 'name') else f"Image {idx+1}",
                "Prediction": "Error",
                "Confidence": 0.0,
                "Status": str(e)
            })
    
    return results

def predict_resnet50_batch(images, model, le, device):
    """Predict batch of images with ResNet-50"""
    IMG_SIZE = 224
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    results = []
    for idx, image in enumerate(images):
        try:
            is_valid, message = validate_image_file(image)
            if not is_valid:
                results.append({
                    "Image": image.name if hasattr(image, 'name') else f"Image {idx+1}",
                    "Prediction": "Error",
                    "Confidence": 0.0,
                    "Status": message
                })
                continue
            
            predicted_label, confidence = predict_resnet50_single(image, model, le, device, transform)
            results.append({
                "Image": image.name if hasattr(image, 'name') else f"Image {idx+1}",
                "Prediction": predicted_label,
                "Confidence": f"{confidence*100:.2f}%",
                "Status": "Success"
            })
        except Exception as e:
            results.append({
                "Image": image.name if hasattr(image, 'name') else f"Image {idx+1}",
                "Prediction": "Error",
                "Confidence": 0.0,
                "Status": str(e)
            })
    
    return results

# =====================
# Streamlit UI
# =====================
st.title("COVID-19 Detection: Prediction System")

# Display device information
device = get_device()
if device == "cuda":
    st.sidebar.success(f"✅ Using GPU: {torch.cuda.get_device_name(0)}")
else:
    st.sidebar.warning("⚠️ Using CPU (GPU not available). Predictions may be slower.")

# Prediction mode selection
prediction_mode = st.sidebar.radio(
    "Prediction Mode",
    ["Single Image", "Batch Prediction"]
)

menu = st.sidebar.selectbox(
    "Choose Prediction Model",
    [
        "CNN Prediction",
        "ResNet50 Prediction"
    ]
)

# Single Image Prediction
if prediction_mode == "Single Image":
    if menu == "CNN Prediction":
        st.header("Predict with CNN Model")
        
        # Load model (cached)
        try:
            model, le, device = load_cnn_model()
        except:
            st.stop()
        
        uploaded_file = st.file_uploader(
            "Upload Chest X-ray Image", 
            type=["png", "jpg", "jpeg"],
            help="Upload a single chest X-ray image (PNG, JPG, or JPEG format)"
        )
        
        if uploaded_file is not None:
            # Validate image
            is_valid, message = validate_image_file(uploaded_file)
            if not is_valid:
                st.error(f"❌ {message}")
            else:
                # Display image
                uploaded_file.seek(0)
                st.image(uploaded_file, caption="Uploaded Image", use_column_width=True)
                
                if st.button("Predict with CNN"):
                    try:
                        IMG_SIZE = 64
                        transform = transforms.Compose([
                            transforms.Resize((IMG_SIZE, IMG_SIZE)),
                            transforms.ToTensor(),
                            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                        ])
                        
                        predicted_label, confidence = predict_cnn_single(uploaded_file, model, le, device, transform)
                        st.success(f"✅ Prediction: **{predicted_label}**")
                        st.info(f"Confidence: **{confidence*100:.2f}%**")
                    except Exception as e:
                        st.error(f"❌ Prediction error: {str(e)}")

    elif menu == "ResNet50 Prediction":
        st.header("Predict with ResNet50 Model")
        
        # Load model (cached)
        try:
            model, le, device = load_resnet50_model()
        except:
            st.stop()
        
        uploaded_file = st.file_uploader(
            "Upload Chest X-ray Image", 
            type=["png", "jpg", "jpeg"],
            help="Upload a single chest X-ray image (PNG, JPG, or JPEG format)"
        )
        
        if uploaded_file is not None:
            # Validate image
            is_valid, message = validate_image_file(uploaded_file)
            if not is_valid:
                st.error(f"❌ {message}")
            else:
                # Display image
                uploaded_file.seek(0)
                st.image(uploaded_file, caption="Uploaded Image", use_column_width=True)
                
                if st.button("Predict with ResNet50"):
                    try:
                        IMG_SIZE = 224
                        transform = transforms.Compose([
                            transforms.Resize((IMG_SIZE, IMG_SIZE)),
                            transforms.ToTensor(),
                            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                        ])
                        
                        predicted_label, confidence = predict_resnet50_single(uploaded_file, model, le, device, transform)
                        st.success(f"✅ Prediction: **{predicted_label}**")
                        st.info(f"Confidence: **{confidence*100:.2f}%**")
                    except Exception as e:
                        st.error(f"❌ Prediction error: {str(e)}")

# Batch Prediction
else:
    if menu == "CNN Prediction":
        st.header("Batch Prediction with CNN Model")
        
        # Load model (cached)
        try:
            model, le, device = load_cnn_model()
        except:
            st.stop()
        
        uploaded_files = st.file_uploader(
            "Upload Multiple Chest X-ray Images",
            type=["png", "jpg", "jpeg"],
            accept_multiple_files=True,
            help="Upload multiple chest X-ray images at once (PNG, JPG, or JPEG format)"
        )
        
        if uploaded_files:
            st.info(f"📁 {len(uploaded_files)} image(s) uploaded")
            
            if st.button("Predict All Images"):
                with st.spinner("Processing images..."):
                    results = predict_cnn_batch(uploaded_files, model, le, device)
                    
                    # Create DataFrame
                    df = pd.DataFrame(results)
                    
                    # Display results table
                    st.subheader("Prediction Results")
                    st.dataframe(df, use_container_width=True)
                    
                    # Summary statistics
                    successful = sum(1 for r in results if r["Status"] == "Success")
                    st.success(f"✅ Successfully processed: {successful}/{len(results)} images")
                    
                    if successful < len(results):
                        st.warning(f"⚠️ {len(results) - successful} image(s) had errors")

    elif menu == "ResNet50 Prediction":
        st.header("Batch Prediction with ResNet50 Model")
        
        # Load model (cached)
        try:
            model, le, device = load_resnet50_model()
        except:
            st.stop()
        
        uploaded_files = st.file_uploader(
            "Upload Multiple Chest X-ray Images",
            type=["png", "jpg", "jpeg"],
            accept_multiple_files=True,
            help="Upload multiple chest X-ray images at once (PNG, JPG, or JPEG format)"
        )
        
        if uploaded_files:
            st.info(f"📁 {len(uploaded_files)} image(s) uploaded")
            
            if st.button("Predict All Images"):
                with st.spinner("Processing images..."):
                    results = predict_resnet50_batch(uploaded_files, model, le, device)
                    
                    # Create DataFrame
                    df = pd.DataFrame(results)
                    
                    # Display results table
                    st.subheader("Prediction Results")
                    st.dataframe(df, use_container_width=True)
                    
                    # Summary statistics
                    successful = sum(1 for r in results if r["Status"] == "Success")
                    st.success(f"✅ Successfully processed: {successful}/{len(results)} images")
                    
                    if successful < len(results):
                        st.warning(f"⚠️ {len(results) - successful} image(s) had errors")
