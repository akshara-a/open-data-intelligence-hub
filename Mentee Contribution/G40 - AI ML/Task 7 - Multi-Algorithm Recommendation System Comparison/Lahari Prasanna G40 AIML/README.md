# 🤖 Multi-Algorithm Recommendation System Comparison

## 📌 Project Overview
This project applies regression, classification, and clustering to an e-commerce dataset (25,000 sessions, 8,442 customers) and compares their performance for building a recommendation system.

---

## 🎯 Objectives
- Predict the rating a customer may give
- Predict whether a session ends in a purchase
- Segment customers by behaviour
- Tune models and compare them using suitable metrics

---

## 🧠 Algorithms Used

### 🔹 Regression
- Linear Regression
- Ridge Regression (main model)

### 🔹 Classification
- Logistic Regression

### 🔹 Clustering
- K-Means

---

## 📊 Evaluation Metrics

| Task | Metrics |
|------|--------|
| Regression | MAE, RMSE, R² |
| Classification | Accuracy, Precision, Recall, F1, ROC-AUC |
| Clustering | Silhouette Score, Inertia |

---

## ⚙️ Hyperparameter Tuning
- Ridge: `alpha` (GridSearchCV)
- Logistic Regression: `C`, `solver`, `max_iter` (GridSearchCV) + decision threshold
- K-Means: number of clusters and initialisation (Elbow method, Silhouette score)

---

## 🏆 Key Findings
- Ridge reduced the overfitting of Linear Regression, but rating prediction stayed weak (R² ≈ 0)
- Logistic Regression identified 92% of purchasing sessions after threshold tuning (ROC-AUC 0.76)
- K-Means grouped customers into **3 meaningful segments** (Silhouette 0.47)
- Purchase prediction and segmentation together are the most useful for business decisions

---



## 🛠️ Tech Stack
- Python
- Scikit-learn
- Pandas, NumPy
- Matplotlib, Seaborn
- Google Colab




