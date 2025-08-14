# ===============================
# 🧪 test.py - Test Drug Effectiveness Prediction Model (Fixed Version)
# ===============================

import torch
import torch.nn as nn
import numpy as np
import joblib
import warnings

warnings.filterwarnings("ignore")  # Suppress sklearn warnings for clean output

# ===============================
# 🧠 Step 1: Define the Model Architecture (Same as training)
# ===============================
class FeedforwardNN(nn.Module):
    def __init__(self, input_dim):
        super(FeedforwardNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)

# ===============================
# 📦 Step 2: Load the Scaler and Model
# ===============================
scaler = joblib.load('Model/scaler.pkl')
input_dim = scaler.mean_.shape[0]
model = FeedforwardNN(input_dim)
model.load_state_dict(torch.load('Model/best_model.pth'))
model.eval()

# ===============================
# 🧾 Step 3: Define Correct Test Inputs (8 features only)
# Replace these with actual column values used in training
# ===============================
test_samples = [
    [450.3, 3.2, 0.85, 1.0, 0.0, 0.0, 1.0, 0.91],
    
    [210.1, -0.5, 0.12, 0.0, 1.0, 0.0, 0.0, 0.10],
    
    [300.0, 1.8, 0.49, 0.0, 1.0, 1.0, 0.0, 0.42],  

    [370.2, 0.8, 0.91, 1.0, 0.0, 1.0, 0.0, 0.78],  

    # Very weak features
    [198.6, -1.2, 0.07, 0.0, 0.0, 0.0, 0.0, 0.03]   
]

# ===============================
# 🔍 Step 4: Preprocess and Make Predictions
# ===============================
X_test = scaler.transform(test_samples)
X_tensor = torch.tensor(X_test, dtype=torch.float32)

with torch.no_grad():
    predictions = model(X_tensor).squeeze()
    binary_preds = (predictions >= 0.5).int().numpy()

# ===============================
# 📊 Step 5: Show the Results
# ===============================
print("\n🔬 Drug Effectiveness Predictions:\n")
for i, pred in enumerate(binary_preds, 1):
    result = "✅ Effective" if pred == 1 else "❌ Not Effective"
    print(f"Sample {i}: {result} (Prediction: {pred})")
