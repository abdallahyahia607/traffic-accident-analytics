# Assessing Traffic Accident Analytics for Road Safety Improvement Among Road Users and City Authorities

**🔗 Live dashboard:** https://traffic-accident-analytics.streamlit.app/
No installation needed.

An end-to-end analytics project on 12 years of French road accident data (2005-2016): temporal forecasting, spatial analysis, accident severity classification, and an interactive Streamlit dashboard that turns the findings into actionable insights for city authorities and commuters.

*Final Year Project, BSc (Hons) Computer Science (Data Analytics), Asia Pacific University (APU), 2026.*

**Tools:** Python 3.12 · pandas · scikit-learn · XGBoost · TensorFlow/Keras · SHAP · Streamlit · Jupyter

---

## Problem

- Few studies analyse **when and where** traffic accidents occur together.
- Limited analysis of how **multiple crash factors jointly influence** accident outcomes.
- Few studies translate findings into **actionable insights** for authorities and commuters.

## Aim and objectives

**Aim:** assess accident data and provide actionable, interpretable insights on crash risk factors, supporting decision-making by authorities and raising commuter awareness.

1. **Temporal and spatial analysis** of accident data to find patterns across time and geographic locations.
2. **Combined factor analysis** of how multiple crash risk factors influence accident severity.
3. **Actionable insights** interpreted for both authorities and commuters.
4. **Interactive dashboard** to present the findings clearly.

## Data

**Source:** [Accidents in France from 2005 to 2016 (Kaggle)](https://www.kaggle.com/datasets/ahmedlahlou/accidents-in-france-from-2005-to-2016)

| File | Columns | Rows |
|---|---|---|
| `characteristics.csv` | 16 | 839,986 |
| `places.csv` | 18 | 839,986 |
| `users.csv` | 12 | 1,048,576 |

master.csv, master_cleaned.csv and master_transformed.csv are not included because of GitHub's size limit. The notebooks generate them. A compressed version, master_transformed.parquet, is included in the Data folder.

**Preprocessing**
- No duplicate records found.
- Missing values filled with `Missing` and noisy values with `Unknown / Not Recorded`, to avoid misrepresenting actual accident conditions.
- 11 outliers dropped.
- Users table aggregated per accident (derived `has_pedestrian` and `max_grav`), then merged with Characteristics and Places on `Num_Acc`.

## Approach

The work followed this order (each step is a numbered notebook in `Notebooks/`):

1. Dataset selection
2. Cleaning of `catu` and `grav` in the users table
3. Aggregated users table with derived variables `has_pedestrian` and `max_grav`
4. Merging Characteristics, Places and aggregated Users via `Num_Acc`
5. Data cleaning (duplicates, missing values, noisy data)
6. Data transformation and reduction
7. **Temporal and spatial analysis**
8. **Individual factor influence analysis**
9. **Combined factor influence analysis** (severity classification)
10. Dashboard design planning (layout, panels, target audience split)
11. **Dashboard development** (Streamlit)
12. Evaluation and interpretation (actionable insights for both audiences)

### Temporal analysis

Accident records were aggregated into **4,383 daily counts**, trained on 2005-2014 and tested on 2015-2016. All three models forecast with a 21-day window (walk-forward forecasting).

| Rank | Model | RMSE | MAE | MAPE (%) |
|---|---|---|---|---|
| 1 | **STL + GRU** | 16.27 | 10.33 | 6.89 |
| 2 | SARIMA + LSTM | 22.34 | 17.50 | 11.24 |
| 3 | CNN-BiLSTM | 24.64 | 19.68 | 12.76 |

STL + GRU combines forecasted STL trend and seasonal components with GRU-predicted residuals. SARIMA + LSTM corrects a SARIMA forecast with LSTM-predicted residuals. CNN-BiLSTM predicts counts directly from the past 21 days.

### Spatial analysis

Accidents were aggregated into **department-year counts (96 departments x 12 years)**. A neighbour map was built and **Moran's I = 0.36**, confirming significant spatial clustering. Standard RF acts as a non-spatial control.

| Rank | Model | RMSE | MAE | MAPE (%) |
|---|---|---|---|---|
| 1 | **GW-RF** (global + local Random Forests) | 111.35 | 55.39 | 11.71 |
| 2 | Standard RF (control) | 109.44 | 55.10 | 12.07 |
| 3 | Moran's I-informed XGBoost (spatial lag feature) | 105.83 | 57.04 | 12.24 |

*Models ranked by MAPE.*

### Combined factor analysis (severity classification)

An **XGBoost multi-class classifier** predicts accident severity (fatal, serious, minor). Balanced sample weighting gives the rare fatal class a higher weight. Predictions are explained with **SHAP** feature importance and SHAP interaction analysis.

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Fatal | 0.169 | 0.671 | 0.270 |
| Minor | 0.725 | 0.757 | 0.741 |
| Serious | 0.512 | 0.258 | 0.343 |

**Macro F1: 0.4521.** The strongest feature interaction was **urban x communal way** (0.0291).

## Key results

- **Temporal:** STL + GRU forecast daily accident counts best (MAPE 6.89%).
- **Spatial:** GW-RF performed best by MAPE (11.71%), and Moran's I = 0.36 confirmed significant clustering across departments.
- **Severity:** the XGBoost classifier reached a 0.4521 macro F1. The class weighting favours catching fatal accidents (recall 0.671) at the cost of precision (0.169).
- **Actionable insights:** findings from all three tracks are converted into a risk factor inventory, an authority action plan, and a commuter awareness guide in the dashboard.

## Visuals

### Insights
![Insights 1](Images/I1.png)
![Insights 2](Images/I2.png)
![Insights 3](Images/I3.png)

### Temporal analysis
![Temporal 1](Images/T1.png)
![Temporal 2](Images/T2.png)
![Temporal 3](Images/T3.png)

### Spatial analysis
![Spatial 1](Images/S1.png)
![Spatial 2](Images/S2.png)

### Severity classification
![Severity 1](Images/SC1.png)
![Severity 2](Images/SC2.png)

## Interactive dashboard

Built with **Streamlit**, the dashboard covers all three analysis tracks:

- Model comparison graphs
- Time-period and departmental characterisation panels
- Live temporal accident count forecasting
- Live severity prediction
- An insights page with cross-track synthesis, a risk factor inventory, an authority action plan, and a commuter awareness guide

## Repository structure

```
.
├── Dashboard/                     # Streamlit app
│   ├── app.py
│   ├── pages/                     # Temporal, Spatial, Combined Factors, Insights
│   ├── assets/
│   └── utils/
├── Data/                          # Raw, cleaned, merged and transformed datasets
├── Images/                        # Charts used in this README
├── Notebooks/                     # Numbered analysis pipeline (1 to 8)
│   ├── 1.CleaningUsers.ipynb
│   ├── 2.DeriveUsers.ipynb
│   ├── 3.MergeTables.ipynb
│   ├── 4.CleaningMaster.ipynb
│   ├── 5.Transformation.ipynb
│   ├── 6.TemporalAnalysis.ipynb
│   ├── 7.SpatialAnalysis.ipynb
│   └── 8.SeverityClassification.ipynb
│   └── 9.ExportParquet.ipynb
├── TemporalOutputs/
├── SpatialOutputs/
├── SeverityClassificationOutputs/
└── requirements.txt
```

## How to run

**Requirements:** Python 3.12. Some large data files are not included (see the Data section).

```bash
git clone https://github.com/abdallahyahia607/traffic-accident-analytics.git
cd traffic-accident-analytics

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

**Reproduce the analysis:** run the notebooks in `Notebooks/` in numerical order (1 to 9). This is not needed to view the live dashboard.

**Launch the dashboard locally:**

```bash
cd Dashboard
streamlit run app.py
```
```

## Author

**Abdallah Amin Yahia**
[LinkedIn](https://www.linkedin.com/in/abdallahyahia/) | abdallahyahia521@gmail.com
