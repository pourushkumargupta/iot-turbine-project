# 🌬️ Wind Turbine Predictive Maintenance - MLOps Project

A simple, production-ready MLOps pipeline for wind turbine failure prediction using Amazon SageMaker.

---

## 📁 Project Structure

```
windturbine-mlops/
│
├── README.md                    # Project documentation (this file)
├── requirements.txt             # Python dependencies
├── .gitignore                   # Git ignore file
│
├── config/
│   └── config.yaml              # Configuration settings (AWS, paths, etc.)
│
├── notebooks/                   # Jupyter notebooks for interactive development
│   ├── 01_data_extraction.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_feature_store.ipynb
│   └── 04_model_building.ipynb
│
├── src/                         # Source code modules
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── extract.py           # Data extraction from Redshift
│   ├── features/
│   │   ├── __init__.py
│   │   └── engineering.py       # Feature engineering functions
│   ├── feature_store/
│   │   ├── __init__.py
│   │   └── store.py             # SageMaker Feature Store operations
│   └── models/
│       ├── __init__.py
│       └── train.py             # Model training functions
│
├── scripts/
│   └── run_pipeline.py          # Run complete pipeline
│
├── data/
│   ├── raw/                     # Raw data from Redshift
│   └── processed/               # Processed/transformed data
│
└── outputs/
    └── models/                  # Saved models and results
```

---

## 🔄 Pipeline Workflow

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│  1. DATA        │     │  2. FEATURE     │     │  3. FEATURE     │     │  4. MODEL       │
│  EXTRACTION     │────▶│  ENGINEERING    │────▶│  STORE          │────▶│  BUILDING       │
│                 │     │                 │     │                 │     │                 │
│  - Redshift     │     │  - Normalization│     │  - SageMaker    │     │  - XGBoost      │
│  - Sensor Data  │     │  - Time Features│     │  - Online Store │     │  - Random Forest│
│  - Maintenance  │     │  - Derived Cols │     │  - Offline Store│     │  - Deployment   │
└─────────────────┘     └─────────────────┘     └─────────────────┘     └─────────────────┘
```

---

## 🚀 Quick Start (SageMaker JupyterLab)

### Step 1: Clone Repository

Open a terminal in SageMaker JupyterLab and run:

```bash
cd ~/
git clone https://github.com/YOUR_USERNAME/windturbine-mlops.git
cd windturbine-mlops
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Update Configuration

Edit `config/config.yaml` with your AWS settings:

```yaml
aws:
  region: "us-east-1"
  workgroup: "default-workgroup"
  database: "dev"
```

### Step 4: Run the Pipeline

**Option A: Run Notebooks Sequentially**

Open and run each notebook in order:
1. `notebooks/01_data_extraction.ipynb`
2. `notebooks/02_feature_engineering.ipynb`
3. `notebooks/03_feature_store.ipynb`
4. `notebooks/04_model_building.ipynb`

**Option B: Run Complete Pipeline via Script**

```bash
python scripts/run_pipeline.py
```

---

## 📓 Notebooks Description

| Notebook | Description | Output |
|----------|-------------|--------|
| `01_data_extraction.ipynb` | Extract sensor & maintenance data from Amazon Redshift | `data/raw/*.csv` |
| `02_feature_engineering.ipynb` | Transform data, create features, normalize | `data/processed/windturbine_features.csv` |
| `03_feature_store.ipynb` | Create Feature Group, ingest data into SageMaker Feature Store | Feature Group in AWS |
| `04_model_building.ipynb` | Train models, compare performance, deploy best model | Model artifacts, endpoint |

---

## 📊 Features Created

### Original Features (from Redshift)
| Feature | Description |
|---------|-------------|
| `turbine_id` | Unique turbine identifier |
| `timestamp` | Reading timestamp |
| `power` | Power output (watts) |
| `wind_speed` | Wind speed measurement |
| `geartemp` | Gearbox temperature |
| `generatortemp` | Generator temperature |
| `downtime_minutes` | Downtime duration |
| `failure_status` | Target: Failure/No Failure |

### Engineered Features
| Feature | Description |
|---------|-------------|
| `hour`, `day`, `month`, `day_of_week` | Time components |
| `is_weekend` | Weekend indicator (0/1) |
| `temp_difference` | geartemp - generatortemp |
| `power_efficiency` | power / wind_speed |
| `avg_temp` | Average of temperatures |
| `hub_speed_1` to `hub_speed_5` | One-hot encoded hub speed |

---

## 🤖 Models Trained

| Model | Description |
|-------|-------------|
| **XGBoost** | Gradient boosting (Best for imbalanced data) |
| **Random Forest** | Ensemble of decision trees |
| **Logistic Regression** | Linear baseline model |
| **Gradient Boosting** | Sequential boosting |
| **SVM** | Support Vector Machine |

---

## ⚙️ Configuration

All settings are in `config/config.yaml`:

```yaml
# AWS Configuration
aws:
  region: "us-east-1"
  workgroup: "default-workgroup"
  database: "dev"

# Data Tables
tables:
  sensor: "public.windturbine_sensor_data"
  maintenance: "public.windturbine_maintenance"

# Feature Store
feature_store:
  prefix: "windturbine-predictive-maintenance"

# Model Settings
model:
  target_column: "failure_status"
  test_size: 0.2
  random_state: 42
```

---

## 🔗 GitHub Integration

### Initial Setup (One Time)

1. **Create GitHub Repository**
   - Go to https://github.com/new
   - Name: `windturbine-mlops`
   - Keep it private or public as needed

2. **Connect from SageMaker JupyterLab**

```bash
# Configure Git
git config --global user.name "Your Name"
git config --global user.email "your.email@example.com"

# Initialize and push
cd ~/windturbine-mlops
git init
git add .
git commit -m "Initial commit: Wind Turbine MLOps Pipeline"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/windturbine-mlops.git
git push -u origin main
```

### Daily Workflow

```bash
# Pull latest changes
git pull origin main

# After making changes
git add .
git commit -m "Your commit message"
git push origin main
```

---

## 📋 Prerequisites

- **AWS Account** with SageMaker access
- **Amazon Redshift Serverless** with wind turbine data
- **SageMaker JupyterLab** (ml.t3.medium or higher)
- **IAM Role** with permissions for:
  - Redshift Data API
  - SageMaker Feature Store
  - S3 access

---

## 🔧 Troubleshooting

### Common Issues

**1. Redshift Connection Error**
```
Solution: Verify workgroup name and IAM role permissions
```

**2. Feature Store Creation Failed**
```
Solution: Check IAM role has FeatureStore permissions
```

**3. Module Import Error**
```bash
# Add src to Python path
import sys
sys.path.append('/home/sagemaker-user/windturbine-mlops')
```

---

## 📈 Model Performance Metrics

After training, models are compared using:
- **Accuracy**
- **Precision**
- **Recall**
- **F1 Score**
- **ROC AUC**

Results are saved to `outputs/models/model_comparison_results.csv`

---

## 👩‍💻 Author

**360DigiTMG & AiSPRY**

---

## 📄 License

This project is for educational and training purposes.

---

## 🔜 Future Enhancements

- [ ] Add automated model retraining
- [ ] Implement model monitoring
- [ ] Add data drift detection
- [ ] Create Streamlit dashboard
