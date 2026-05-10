# Housing Price Prediction — Deep Learning Project

A deep learning project that predicts house prices using two distinct datasets in the same domain (Housing / Real Estate). Built with PyTorch, the project covers full data preprocessing, model training, evaluation, and efficiency analysis.

---

## Project Structure

```
DL_Project/
├── California_Housing/
│   └── California_Housing.ipynb     ← Full notebook (EDA + Model + Evaluation)
├── Ames_Housing/
│   └── Ames_Housing.ipynb           ← Full notebook (EDA + Model + Evaluation)
└── README.md
```

---

##  Datasets

### Dataset 1 — California Housing
- **Source**: Built into `scikit-learn` (`fetch_california_housing`)
- **Size**: 20,640 rows × 8 features (after cleaning: 16,522 rows × 10 features)
- **Target**: Median house value (x $100k)
- **Features**: MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude
- **No download needed** — loaded directly from sklearn

### Dataset 2 — Ames Housing
- **Source**: Kaggle — [marcopale/housing](https://www.kaggle.com/datasets/marcopale/housing)
- **Size**: 2,930 rows × 80 features (after cleaning: 1,402 rows × 79 features)
- **Target**: Sale price in USD
- **Features**: 79 features including quality ratings, area measurements, neighborhood info

---

##  How to Run

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/DL_Project.git
```

### 2. Open in Google Colab
- Go to [colab.research.google.com](https://colab.research.google.com)
- File → Upload notebook → select the `.ipynb` file

### 3. Install dependencies
```python
!pip install torch torchvision scikit-learn matplotlib seaborn pandas numpy thop kagglehub
```

### 4. For Ames Housing — set up Kaggle API
```python
# Upload your kaggle.json file first, then:
!mkdir -p ~/.kaggle && mv kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json

import kagglehub
path = kagglehub.dataset_download("marcopale/housing")
```

### 5. Run all cells top to bottom

---

## 🧠 Models

Both notebooks train and compare **2 models**:

### Simple MLP
```
Input → Linear(N → 64) → ReLU → Linear(64 → 32) → ReLU → Linear(32 → 1)
```

### Deep MLP
```
Input → Linear(N → 128) → ReLU → BatchNorm → Dropout(0.3)
      → Linear(128 → 64) → ReLU → BatchNorm → Dropout(0.2)
      → Linear(64 → 32) → ReLU → Linear(32 → 1)
```

**Training details:**
- Optimizer: Adam (lr=0.001)
- Loss: MSELoss
- Early Stopping: patience=10
- Batch size: 32

---

##  Results

### California Housing

| Metric | Simple MLP | Deep MLP |
|--------|-----------|----------|
| MAE | 0.3071 | 0.3188 |
| RMSE | 0.4477 | 0.4590 |
| R² | 0.7948 | 0.7843 |
| MAPE | 17.05% | 17.90% |
| FLOPS | 2.720K | 12.320K |
| Energy | 0.00000014 kWh | 0.00000016 kWh |
| Carbon | 0.00000003 kg CO₂ | 0.00000004 kg CO₂ |

🏆 **Winner: Simple MLP** — simpler model wins on small feature set (8 features)

---

### Ames Housing

| Metric | Simple MLP | Deep MLP |
|--------|-----------|----------|
| MAE | $11,873 | $11,556 |
| RMSE | $16,133 | $15,486 |
| R² | 0.8983 | 0.9063 |
| MAPE | 7.14% | 7.26% |
| FLOPS | 7.136K | 21.152K |
| Energy | 0.00000015 kWh | 0.00000016 kWh |
| Carbon | 0.00000003 kg CO₂ | 0.00000004 kg CO₂ |

 **Winner: Deep MLP** — more complex model wins on large feature set (79 features)

---

##  Key Findings

- **Simple models work better for simple data** (California Housing — 8 features)
- **Deep models work better for complex data** (Ames Housing — 79 features)
- **Early stopping** prevented overfitting and saved training time
- **Feature engineering** improved correlations (e.g. IncomePerRoom: 0.65 → 0.67)
- Both models are highly **energy efficient** with negligible carbon footprint

---

## 📦 Requirements

```
torch>=2.0.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
seaborn>=0.12.0
pandas>=2.0.0
numpy>=1.24.0
thop>=0.1.1
kagglehub>=0.2.0
```

---

## 👤 Author

- **Name**: Amr El Amawy, mahmoud Galal, abdelshafy ayman
- **Course**: Deep Learning / Reinforcement Learning
- **Institution**: Egyptian chinese University
