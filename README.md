# ⚽ FIFA 20 Player Analysis & Skill-Based Clustering (PRCP-1004)

End-to-end data science project on the **FIFA 20 Career Mode dataset** (18,483 players × 106 attributes):
a full exploratory data analysis, **unsupervised clustering of players by their skills**, answers to three
football business questions, a comparison of 6 clustering algorithms + 5 classifiers, and a saved
production-ready model.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange) ![Jupyter](https://img.shields.io/badge/Notebook-Jupyter-F37626) ![Status](https://img.shields.io/badge/status-complete-success)

---

## 🔑 Key Results

| Question | Answer |
|---|---|
| **Top producer of players** | **England** (1,670), then Germany, Spain, France, Argentina, Brazil, Italy, Colombia, Japan, Netherlands |
| **When do players stop improving?** | At **≈ 27–28 years** — potential equals overall from age 31 |
| **Best-paid offensive role** | **Wingers** — right-winger highest average wage (€15.8k/week), left-winger €14.3k, striker €10.4k |
| **Player clusters** | **5 playing styles**: Defensive Stoppers, Full-backs & Wing-backs, Midfield Engines, Creative Wide Attackers, Goal Scorers |
| **Production model** | **K-Means (k = 5)** on relative skill profiles + **Logistic Regression** for assigning new players (F1 = 0.99) |

<p align="center"><img src="figures/18_final_clusters.png" width="95%"></p>

## 💡 What makes this project different

Clustering raw FIFA ratings mostly groups players by **how good** they are, because good players are good
at everything. This project converts each player's ratings into a **relative skill profile**
(rating − the player's own average). That keeps the *shape* of the skill set and removes the quality level:

| Approach | Cluster avg-overall range | Agreement with real positions (ARI) |
|---|---|---|
| Raw scaled ratings | 58.1 – 74.2 (quality tiers) | 0.164 |
| **Relative skill profile (used)** | **64.0 – 67.9** (playing styles) | **0.334** |

The clusters were found **without using overall rating or positions**, and still match real positions.

## 📊 Selected Visuals

| Overall vs Age | Offensive wages |
|---|---|
| ![age](figures/24_overall_vs_age.png) | ![wages](figures/25_offensive_wages.png) |

| Top 10 countries | Model comparison |
|---|---|
| ![countries](figures/23_top10_countries.png) | ![models](figures/16_model_comparison.png) |

## 🧪 Model Comparison (6 000-player common sample, k = 5)

| Model | Silhouette ↑ | Davies-Bouldin ↓ | Stability ↑ | Position ARI ↑ | Predicts new players |
|---|---|---|---|---|---|
| **K-Means** ✅ | **0.136** | **2.042** | **0.974** | 0.330 | Yes |
| Mini-Batch K-Means | 0.127 | 2.050 | 0.555 | 0.313 | Yes |
| Gaussian Mixture | 0.102 | 2.356 | 0.889 | 0.352 | Yes |
| Agglomerative (Ward) | 0.097 | 2.074 | 0.446 | 0.259 | No |
| BIRCH | 0.102 | 2.088 | 0.414 | 0.278 | Yes |
| DBSCAN | — (1 cluster + noise) | — | — | — | No |

Cluster-assignment classifiers (test F1-macro): Logistic Regression **0.991**, Hist Gradient Boosting 0.960,
KNN 0.946, Random Forest 0.939, Decision Tree 0.881.

## 📁 Repository Structure

```
PRCP-1004-Fifa20/
├── PRCP-1004-Fifa20.ipynb          # ⭐ main notebook (all tasks, executed with outputs)
├── data/players_20.csv             # dataset
├── figures/                        # 27 charts exported by the notebook
├── models/
│   ├── fifa20_cluster_model.joblib # scalers + K-Means + Logistic Regression
│   └── model_metadata.json         # features, cluster names, chosen models
├── outputs/
│   ├── player_clusters.csv         # every outfield player with his cluster
│   └── summary.json                # all key numbers
├── reports/
│   ├── PRCP-1004_Fifa20_Project_Report.docx
│   ├── PRCP-1004_Fifa20_Presentation.pptx
│   └── PRCP-1004-Fifa20.html       # notebook as a web page
├── predict.py                      # assign clusters to new players
├── requirements.txt
└── README.md
```

## 📒 Notebook Contents

1. Setup & data loading (works with any copy of `players_20.csv`)
2. **Task 1 — Data Analysis Report:** data quality, cleaning & feature engineering, univariate / bivariate / multivariate analysis, outliers, key insights
3. **Task 2 — Skill exploration & clustering:** feature selection, relative skill profiles, PCA, choosing k, 6 algorithms, cluster profiling & validation, production classifier
4. **Task 3 — Business questions:** top 10 countries, overall vs age, striker vs winger wages
5. **Model Comparison Report** with the production recommendation
6. **Report on Challenges Faced** (16 challenges, technique, reason)
7. Extra: Messi vs Ronaldo radar, what makes the top 5 % different
8. Conclusion & future scope

## 🚀 How to Run

```bash
git clone https://github.com/Keshav0911/FIFA-20-DATA-ANALYSIS-AND-PREDICTION.git
cd FIFA-20-DATA-ANALYSIS-AND-PREDICTION
pip install -r requirements.txt
jupyter notebook PRCP-1004-Fifa20.ipynb      # Kernel → Restart & Run All (~1–2 min)
```

Assign clusters to players with the saved model:

```bash
python predict.py data/players_20.csv --out outputs/predicted_clusters.csv
```

## 🛠️ Tech Stack

Python · pandas · NumPy · Matplotlib · Seaborn · SciPy · scikit-learn · joblib · Jupyter

## 🔭 Future Scope

- Combine FIFA 15–21 files to track player development over versions (e.g. Messi vs Ronaldo)
- Budget-constrained best-XI optimiser (linear programming on value vs overall/potential)
- Wage / market-value regression explained with SHAP
- Streamlit / FastAPI scouting app on the saved model

## 👤 Author

**Keshav Waghmode** — Computer Science Engineering, Arvind Gavali College of Engineering, Satara

Dataset: FIFA 20 Complete Player Dataset (EA Sports Career Mode data, originally published on Kaggle by Stefano Leone).
