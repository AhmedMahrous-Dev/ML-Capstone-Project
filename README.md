<div align="center">

# 🏭 FactoryGuard AI

### Intelligent Predictive Maintenance with Machine Learning

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.2.3-150458?logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)

[![Open In Colab](https://img.shields.io/badge/Open%20in-Colab-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/drive/1wNnHVAwGeUU82kQzFeq228kqkN4zZXkc?usp=sharing)

[📄 Full Report](project_report.pdf) · [📓 Notebook](notebooks/FactoryGuard_AI.ipynb) · [📊 Results](results/)

</div>

---

## 📌 Overview
Unexpected machine failures interrupt production and raise maintenance costs. FactoryGuard AI uses operating measurements from 10,000 machine records to:

- **Estimate torque** (regression)
- **Detect machine failures** (classification)
- **Discover operating patterns** (clustering)

```mermaid
flowchart LR
    A[Raw Data] --> B[Cleaning and Encoding] --> C[EDA] --> D[Split and Scaling]
    D --> E[Regression]
    D --> F[Classification]
    D --> G[Clustering]
    E --> H[Evaluation and Saved Models]
    F --> H
    G --> H
```

## 🏆 Key Results
| Task | Model | Result |
|---|---|---|
| Regression | Linear Regression (baseline) | R² 0.7566 · RMSE 4.90 Nm |
| Regression | **Polynomial, degree 3** | **R² 0.8375 · RMSE 4.00 Nm** |
| Classification | Logistic Regression | Recall 82.35% · F1 24.24% |
| Classification | **Decision Tree** | **Accuracy 98.30% · F1 73.85%** |
| Clustering | K-Means (K = 3) | Silhouette 0.2622 |

![Models overview](results/combined_models.png)

## 🔍 Exploratory Data Analysis
Only **3.39%** of records are failures, so accuracy alone is misleading. Torque and rotational speed are strongly inversely correlated (r = -0.88).

![Class distribution](results/class_distribution.png)

<p align="center"><img src="results/correlation_matrix.png" width="70%" alt="Correlation matrix"></p>

![Failure types](results/failure_types.png)

## 📈 Regression
The linear baseline struggles with the non-linear speed-torque relationship. Polynomial features improve the fit and remove negative torque predictions.

![Linear regression](results/regression_plot.png)

## 🚨 Failure Classification
The Decision Tree cuts false alarms from **338 to 14**, while Logistic Regression misses fewer failures (**12 vs 20**). The right choice depends on the cost of each error.

![Confusion matrices](results/confusion_matrices.png)

## 🧩 Operating Patterns
| Elbow method | Failure rate by cluster |
|---|---|
| ![Elbow method](results/elbow_method.png) | ![Cluster risk](results/cluster_risk.png) |

![Cluster scatter](results/cluster_scatter.png)

## 🗂️ Project Structure
```
ML-Capstone-Project/
├── data/               raw and cleaned datasets
├── notebooks/          end-to-end analysis
├── results/            figures and metric tables
├── models/             trained models and scalers
├── src/                report generator and prediction script
├── requirements.txt
└── project_report.pdf
```

## ⚙️ Getting Started
```bash
git clone https://github.com/AhmedMahrous-Dev/ML-Capstone-Project.git
cd ML-Capstone-Project
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/FactoryGuard_AI.ipynb
```

Analyse a single machine reading:
```bash
python src/predict.py --type L --air 301.5 --process 310.5 --rpm 1450 --torque 45 --wear 120
```

## ⚠️ Limitations and Future Work
The data is synthetic and imbalanced, the clusters overlap, and the models do not predict *when* a failure will happen. Next steps: Random Forest and XGBoost, threshold tuning, and a monitoring dashboard.

## 📚 Dataset
[AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset), UCI Machine Learning Repository, DOI 10.24432/C5HS5C, licensed CC BY 4.0.

## 👥 Team
- **Eng: Ahmed Mahrous Ragab**
- Eng: Ahmed Alwaer Ali
- Eng: Abanoub Nady Shenouda

**Teaching Assistant:** Eng: Nosaiba  
Faculty of Artificial Intelligence and Data Management, Badr University in Assiut · Fall 2026-2027
