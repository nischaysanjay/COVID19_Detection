import pandas as pd
import os
import warnings
import joblib
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns

# --- 1. SETUP PATHS ---
train_base_path = r'C:\Users\nisch\Downloads\Covid19-dataset\train'
path_covid_train = os.path.join(train_base_path, 'Covid')
path_normal_train = os.path.join(train_base_path, 'Normal')

def create_df(covid_path, normal_path):
    dd = {"images": [], "labels": []}
    for img in os.listdir(covid_path):
        dd["images"].append(os.path.join(covid_path, img))
        dd["labels"].append("Covid")
    for img in os.listdir(normal_path):
        dd["images"].append(os.path.join(normal_path, img))
        dd["labels"].append("Normal")
    return pd.DataFrame(dd)

# --- Create Full Training DataFrame ---
df_train = create_df(path_covid_train, path_normal_train)
le = LabelEncoder()
df_train["labels"] = le.fit_transform(df_train["labels"].values)

# --- 2. DATA TRANSFORMS ---
IMG_SIZE = 224
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# --- Dataset and Dataloader for Training ---
class Pipeline(Dataset):
    def __init__(self, data, transform=None):
        self.data = data
        self.transform = transform
    def __len__(self):
        return len(self.data)
    def __getitem__(self, x):
        img_path, label = self.data[x, 0], self.data[x, 1]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label

BATCH = 32
train_ds = Pipeline(df_train.values, transform=train_transform)
train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True)

# --- 3. MODEL DEFINITION ---
device = "cuda" if torch.cuda.is_available() else "cpu"
model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)

for param in model.parameters():
    param.requires_grad = False
    
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 2)
model = model.to(device)

# --- Training Setup and Loop ---
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.fc.parameters(), lr=0.001)
EPOCHS = 10
train_loss, train_acc = [], []

print("--- Starting Training on Full Dataset ---")
for i in range(1, EPOCHS+1):
    model.train()
    t_diff, t_acc, t_total = 0, 0, 0
    for data, target in train_dl:
        optimizer.zero_grad()
        data, target = data.to(device), target.to(device, dtype=torch.long)
        out = model(data)
        loss = criterion(out, target)
        t_diff += loss.item() * data.size(0)
        t_acc += (out.argmax(1) == target).sum().item()
        t_total += data.size(0)
        loss.backward()
        optimizer.step()
    train_loss.append(t_diff/t_total)
    train_acc.append(t_acc/t_total)
    
    print(f"Epoch {i} train loss {train_loss[-1]:.4f} acc {train_acc[-1]:.4f}")

print("\n--- Training Complete ---")

# --- 4. FINAL EVALUATION ON TRUE TEST SET ---
print("\n--- Evaluating model on the separate Test Set ---")
test_base_path = r'C:\Users\nisch\Downloads\Covid19-dataset\test'
df_test = create_df(os.path.join(test_base_path, 'Covid'), os.path.join(test_base_path, 'Normal'))
df_test["labels"] = le.transform(df_test["labels"].values)

test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
test_ds = Pipeline(df_test.values, transform=test_transform)
test_dl = DataLoader(test_ds, batch_size=BATCH, shuffle=False)

model.eval()
test_preds, test_truth = [], []
with torch.no_grad():
    for data, target in test_dl:
        data = data.to(device)
        out = model(data)
        test_preds.extend(out.argmax(1).cpu().numpy())
        test_truth.extend(target.cpu().numpy())

print("\n--- Test Set Classification Report ---")
print(classification_report(test_truth, test_preds, target_names=le.classes_))
sns.heatmap(confusion_matrix(test_truth, test_preds), annot=True, fmt='d', xticklabels=le.classes_, yticklabels=le.classes_)
plt.title(f"Test Set Score: {accuracy_score(test_truth, test_preds)*100:.2f}%")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# --- 5. SAVE THE FINAL MODEL AND LABEL ENCODER ---
print("\n--- Saving the best model and label encoder ---")
torch.save(model.state_dict(), "best_resnet50_model.pth")
print("Best model saved to best_resnet50_model.pth")
joblib.dump(le, 'resnet50_label_encoder.joblib')
print("Label encoder saved to resnet50_label_encoder.joblib")