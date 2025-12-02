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
from typing import Tuple, List, Dict, Union

# =====================
# Configuration Constants
# =====================
CNN_IMG_SIZE = 64
RESNET50_IMG_SIZE = 224
NORMALIZE_MEAN = [0.485, 0.456, 0.406]
NORMALIZE_STD = [0.229, 0.224, 0.225]
VALID_IMAGE_EXTENSIONS = ['.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG']
BATCH_SIZE = 32  # Process images in batches for better GPU utilization

# =====================
# Cached Transform Definitions
# =====================
@st.cache_data
def get_cnn_transform() -> transforms.Compose:
    """Get CNN image transformation pipeline (cached)"""
    return transforms.Compose([
        transforms.Resize((CNN_IMG_SIZE, CNN_IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD)
    ])

@st.cache_data
def get_resnet50_transform() -> transforms.Compose:
    """Get ResNet-50 image transformation pipeline (cached)"""
    return transforms.Compose([
        transforms.Resize((RESNET50_IMG_SIZE, RESNET50_IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD)
    ])

# =====================
# Model Definition
# =====================
class SimpleCNN(nn.Module):
    """Simple CNN architecture for COVID-19 detection"""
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

# =====================
# Utility Functions
# =====================
def get_device() -> str:
    """Get available device (CUDA or CPU)"""
    return "cuda" if torch.cuda.is_available() else "cpu"

def check_file_exists(filepath: str, file_type: str = "Model") -> None:
    """Check if file exists, raise error if not"""
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"{file_type} file not found at '{filepath}'. "
            f"Please ensure the file exists. You may need to run the training scripts first."
        )

def validate_image_file(file) -> Tuple[bool, str]:
    """
    Validate uploaded image file without corrupting it.
    Also caches the file content for later use.
    
    Args:
        file: File-like object or file path
        
    Returns:
        Tuple of (is_valid, message)
    """
    if file is None:
        return False, "No file uploaded"
    
    # Check file extension
    file_extension = os.path.splitext(file.name)[1] if hasattr(file, 'name') else None
    
    if file_extension and file_extension not in VALID_IMAGE_EXTENSIONS:
        return False, f"Unsupported file type: {file_extension}. Please upload PNG, JPG, or JPEG images."
    
    # Try to open and verify image without corrupting it
    try:
        if isinstance(file, str):
            # For file paths, just verify it can be opened
            img = Image.open(file)
            img.load()
            img.close()
            return True, "Valid image"
        elif hasattr(file, 'read'):
            # For file-like objects, read and cache the content
            cache_key = '_cached_image_bytes'
            
            # Read file content if not already cached
            if not hasattr(file, cache_key):
                try:
                    if hasattr(file, 'seek'):
                        file.seek(0)
                    content = file.read()
                    setattr(file, cache_key, content)
                except (ValueError, OSError) as e:
                    return False, f"Cannot read file: {str(e)}"
            
            # Get cached content and verify it's a valid image
            content = getattr(file, cache_key)
            img = Image.open(BytesIO(content))
            img.load()
            img.close()
            return True, "Valid image"
        else:
            img = Image.open(file)
            img.load()
            img.close()
            return True, "Valid image"
    except Exception as e:
        return False, f"Invalid image file: {str(e)}. Please upload a valid image file."

def load_image_optimized(image: Union[str, BytesIO]) -> Image.Image:
    """
    Load image from file path or file-like object (optimized - reads once).
    
    Args:
        image: File path string or file-like object
        
    Returns:
        PIL Image object
    """
    if isinstance(image, str):
        return Image.open(image).convert("RGB")
    else:
        # For file-like objects, read content once and cache it
        # Use a unique cache key to avoid conflicts between different file objects
        cache_key = '_cached_image_bytes'
        
        # Check if we've already cached this file's content
        if not hasattr(image, cache_key):
            try:
                # Reset file pointer to beginning
                if hasattr(image, 'seek'):
                    image.seek(0)
                # Read all content into memory
                content = image.read()
                # Cache the bytes
                setattr(image, cache_key, content)
            except (ValueError, OSError, AttributeError) as e:
                # If reading fails (file closed, etc.), raise a clear error
                raise Exception(f"Cannot read image file: {str(e)}")
        
        # Get cached content
        content = getattr(image, cache_key)
        
        # Create a new BytesIO object from cached bytes
        # This ensures we can open the image even if original file is closed
        return Image.open(BytesIO(content)).convert("RGB")

# =====================
# Model Loading Functions (On-demand loading)
# =====================
@st.cache_resource
def load_cnn_model(model_path: str = "best_cnn_model.pth", le_path: str = "cnn_label_encoder.joblib") -> Tuple[nn.Module, object, str]:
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
def load_resnet50_model(model_path: str = "best_resnet50_model.pth", le_path: str = "resnet50_label_encoder.joblib") -> Tuple[nn.Module, object, str]:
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

# =====================
# Prediction Functions
# =====================
def predict_single(image: Union[str, BytesIO], model: nn.Module, le: object, device: str, transform: transforms.Compose) -> Tuple[str, float]:
    """
    Predict single image with any model.
    
    Args:
        image: Image file path or file-like object
        model: Trained PyTorch model
        le: Label encoder
        device: Device to run inference on
        transform: Image transformation pipeline
        
    Returns:
        Tuple of (predicted_label, confidence)
    """
    try:
        img = load_image_optimized(image)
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

def predict_batch(images: List, model: nn.Module, le: object, device: str, transform: transforms.Compose) -> List[Dict]:
    """
    Predict batch of images with any model using true batch processing.
    Processes multiple images together for better GPU utilization.
    
    Args:
        images: List of image file objects
        model: Trained PyTorch model
        le: Label encoder
        device: Device to run inference on
        transform: Image transformation pipeline
        
    Returns:
        List of result dictionaries
    """
    results = []
    
    # Separate valid and invalid images
    valid_images = []
    invalid_results = []
    
    for idx, image in enumerate(images):
        is_valid, message = validate_image_file(image)
        if not is_valid:
            invalid_results.append({
                "Image": image.name if hasattr(image, 'name') else f"Image {idx+1}",
                "Prediction": "Error",
                "Confidence": "0.00%",
                "Status": message,
                "index": idx
            })
        else:
            valid_images.append((idx, image))
    
    # Process valid images in batches
    if valid_images:
        model.eval()
        with torch.no_grad():
            # Process in batches for better GPU utilization
            for batch_start in range(0, len(valid_images), BATCH_SIZE):
                batch_end = min(batch_start + BATCH_SIZE, len(valid_images))
                batch_images = valid_images[batch_start:batch_end]
                
                # Load and transform all images in the batch
                batch_data = []  # List of (tensor, idx, name) tuples
                
                for idx, image in batch_images:
                    try:
                        img = load_image_optimized(image)
                        tensor = transform(img)
                        batch_data.append((tensor, idx, image.name if hasattr(image, 'name') else f"Image {idx+1}"))
                    except Exception as e:
                        # If image loading fails, add to invalid results
                        invalid_results.append({
                            "Image": image.name if hasattr(image, 'name') else f"Image {idx+1}",
                            "Prediction": "Error",
                            "Confidence": "0.00%",
                            "Status": f"Image processing error: {str(e)}",
                            "index": idx
                        })
                        continue
                
                if batch_data:
                    # Extract tensors, indices, and names
                    batch_tensors = [data[0] for data in batch_data]
                    batch_indices = [data[1] for data in batch_data]
                    batch_names = [data[2] for data in batch_data]
                    
                    # Stack tensors into a batch
                    batch_tensor = torch.stack(batch_tensors).to(device)
                    
                    # Run inference on the entire batch at once
                    output = model(batch_tensor)
                    probabilities = F.softmax(output, dim=1)
                    predicted_indices = output.argmax(1).cpu().numpy()
                    confidences = probabilities.max(1)[0].cpu().numpy()
                    
                    # Process batch results
                    for i, (predicted_idx, confidence) in enumerate(zip(predicted_indices, confidences)):
                        predicted_label = le.inverse_transform([predicted_idx])[0]
                        results.append({
                            "Image": batch_names[i],
                            "Prediction": predicted_label.capitalize(),
                            "Confidence": f"{confidence*100:.2f}%",
                            "Status": "Success",
                            "index": batch_indices[i]
                        })
    
    # Combine results maintaining original order
    all_results = results + invalid_results
    all_results.sort(key=lambda x: x.get("index", 0))
    
    # Remove index from final results
    for result in all_results:
        result.pop("index", None)
    
    return all_results

# =====================
# UI Helper Functions
# =====================
def render_single_prediction_ui(model_type: str, load_model_func, get_transform_func):
    """
    Render single image prediction UI for any model type.
    Models are loaded on-demand only when this function is called.
    
    Args:
        model_type: Type of model ("CNN" or "ResNet50")
        load_model_func: Function to load the model
        get_transform_func: Function to get the transform pipeline
    """
    st.header(f"Predict with {model_type} Model")
    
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
            # Display image (read once, cache for later use)
            uploaded_file.seek(0)
            st.image(uploaded_file, caption="Uploaded Image", use_column_width=True)
            
            if st.button(f"Predict with {model_type}"):
                # Load model only when prediction button is clicked
                try:
                    model, le, device = load_model_func()
                except (FileNotFoundError, Exception) as e:
                    st.error(f"Failed to load {model_type} model: {str(e)}")
                    return
                
                try:
                    transform = get_transform_func()  # Uses cached transform
                    predicted_label, confidence = predict_single(uploaded_file, model, le, device, transform)
                    st.success(f"✅ Prediction: **{predicted_label}**")
                    st.info(f"Confidence: **{confidence*100:.2f}%**")
                except Exception as e:
                    st.error(f"❌ Prediction error: {str(e)}")

def render_batch_prediction_ui(model_type: str, load_model_func, get_transform_func):
    """
    Render batch prediction UI for any model type.
    Models are loaded on-demand only when prediction button is clicked.
    
    Args:
        model_type: Type of model ("CNN" or "ResNet50")
        load_model_func: Function to load the model
        get_transform_func: Function to get the transform pipeline
    """
    st.header(f"Batch Prediction with {model_type} Model")
    
    uploaded_files = st.file_uploader(
        "Upload Multiple Chest X-ray Images",
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=True,
        help="Upload multiple chest X-ray images at once (PNG, JPG, or JPEG format)"
    )
    
    if uploaded_files:
        st.info(f"📁 {len(uploaded_files)} image(s) uploaded")
        
        if st.button("Predict All Images"):
            # Load model only when prediction button is clicked
            try:
                model, le, device = load_model_func()
            except (FileNotFoundError, Exception) as e:
                st.error(f"Failed to load {model_type} model: {str(e)}")
                return
            
            with st.spinner("Processing images..."):
                transform = get_transform_func()  # Uses cached transform
                results = predict_batch(uploaded_files, model, le, device, transform)
                
                # Create DataFrame with explicit column types to avoid Arrow serialization issues
                df = pd.DataFrame(results)
                # Ensure Confidence column is treated as string
                df['Confidence'] = df['Confidence'].astype(str)
                
                # Display results table
                st.subheader("Prediction Results")
                st.dataframe(df, width='stretch')
                
                # Summary statistics
                successful = sum(1 for r in results if r["Status"] == "Success")
                st.success(f"✅ Successfully processed: {successful}/{len(results)} images")
                
                if successful < len(results):
                    st.warning(f"⚠️ {len(results) - successful} image(s) had errors")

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

# Render UI based on mode and model selection
if prediction_mode == "Single Image":
    if menu == "CNN Prediction":
        render_single_prediction_ui("CNN", load_cnn_model, get_cnn_transform)
    elif menu == "ResNet50 Prediction":
        render_single_prediction_ui("ResNet50", load_resnet50_model, get_resnet50_transform)
else:  # Batch Prediction
    if menu == "CNN Prediction":
        render_batch_prediction_ui("CNN", load_cnn_model, get_cnn_transform)
    elif menu == "ResNet50 Prediction":
        render_batch_prediction_ui("ResNet50", load_resnet50_model, get_resnet50_transform)
