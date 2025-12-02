import pandas as pd
import os
import warnings
import joblib
warnings.filterwarnings("ignore")
import torch.nn.functional as F

import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.preprocessing import LabelEncoder
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns

# --- 1. PATHS ---
train_base_path = r'C:\Users\nisch\Downloads\Covid19-dataset\train'
path_covid_train = os.path.join(train_base_path, 'Covid')
path_normal_train = os.path.join(train_base_path, 'Normal')

# --- Function to create dataframe ---
def create_df(covid_path, normal_path):
    dd = {"images": [], "labels": []}
    for img in os.listdir(covid_path):
        dd["images"].append(os.path.join(covid_path, img))
        dd["labels"].append("covid")
    for img in os.listdir(normal_path):
        dd["images"].append(os.path.join(normal_path, img))
        dd["labels"].append("normal")
    return pd.DataFrame(dd)

# --- Create Full Training DataFrame ---
df_train = create_df(path_covid_train, path_normal_train)
le = LabelEncoder()
df_train["labels"] = le.fit_transform(df_train["labels"].values)

# --- 2. DATA TRANSFORMS ---
IMG_SIZE = 64
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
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
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1, self.pool, self.conv2 = nn.Conv2d(3, 32, 3), nn.MaxPool2d(2, 2), nn.Conv2d(32, 32, 3)
        self.dropout, self.fc1, self.fc2 = nn.Dropout(0.5), nn.Linear(32*14*14, 128), nn.Linear(128, 2)
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 32 * 14 * 14)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)

# --- Training Setup and Loop ---
device = "cuda" if torch.cuda.is_available() else "cpu"
model = SimpleCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

EPOCHS = 20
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

# Plotting the training logs
plt.figure(figsize=(8, 5))
plt.plot(train_loss, label="Training Loss")
plt.plot(train_acc, label="Training Accuracy")
plt.title("Training Log")
plt.xlabel("Epochs")
plt.legend()
plt.show()

# ==================================================================
# === FINAL EVALUATION ON TRUE TEST SET ===
# ==================================================================
print("\n--- Evaluating model on the separate Test Set ---")

test_base_path = r'C:\Users\nisch\Downloads\Covid19-dataset\test'
path_covid_test = os.path.join(test_base_path, 'Covid')
path_normal_test = os.path.join(test_base_path, 'Normal')

df_test = create_df(path_covid_test, path_normal_test)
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

# --- SAVE THE FINAL MODEL AND LABEL ENCODER ---
print("\n--- Saving the final model and label encoder ---")

# Save the state dictionary of the final model
torch.save(model.state_dict(), "best_cnn_model.pth")
print("Best model saved to best_cnn_model.pth")

# Save the label encoder
joblib.dump(le, 'cnn_label_encoder.joblib')
print("Label encoder saved to cnn_label_encoder.joblib")