
# Drug Effectiveness Prediction using Neural Networks

This project predicts whether a drug is effective or not based on its chemical, biological, and clinical properties. It utilizes a feedforward neural network implemented in PyTorch.

## 📁 Project Structure

```
├── Dataset/
│   └── encoded_dataset.csv
├── Encoding/
│   └── encoded_dataset.csv
├── Models/
│   ├── best_model.pth
│   └── scaler.pkl
├── train.py
├── test.py
├── requirements.txt
└── README.md
```

## 🚀 Features

- Data Cleaning and Imputation
- Exploratory Data Analysis with Visualizations
- Label Encoding of Categorical Columns
- Feedforward Neural Network Model (PyTorch)
- Model Checkpointing & Early Stopping
- Final Evaluation and Sample Predictions

## 📊 Inputs Used for Prediction

The model uses the following features:

- molecular_weight  
- logp  
- association_score  
- Encoded values of drugbank_id, name, protein_id, gene_symbol, disease_name

## 🧠 Model Architecture

A feedforward neural network with:
- Input layer matching feature count  
- Two hidden layers with ReLU and Dropout  
- Sigmoid output for binary classification  

## 🏁 How to Run

### 1. Install Requirements

```bash
pip install -r requirements.txt
```

### 2. Train the Model

```bash
python train.py
```

### 3. Test the Model

```bash
python test.py
```

## 🧪 Output

- `1` → Drug is Effective  
- `0` → Drug is Not Effective  

## 📎 Requirements

See `requirements.txt` for dependencies.

## 👨‍🔬 Author

Moosa Ali

---

**Disclaimer**: This is a research/demo project for drug repurposing. Predictions should not be used for medical decision-making.
