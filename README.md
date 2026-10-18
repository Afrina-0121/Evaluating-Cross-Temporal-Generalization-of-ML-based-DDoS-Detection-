# Cross-Temporal Generalization of Machine Learning Models for DDoS Attack Detection

## About
This project evaluates how well machine learning models detect Distributed Denial-of-Service (DDoS) attacks when network traffic comes from different datasets and environments.

## Datasets
- CIC-DDoS2019
- CSE-CIC-IDS2018
- CICIDS2017

## Models
- Random Forest
- XGBoost
- LightGBM
- Hybrid Random Forest–XGBoost Ensemble

## Technologies
Python, Pandas, NumPy, Scikit-learn, XGBoost, LightGBM, Matplotlib, Seaborn, and Joblib.

## Key Finding
The models achieved approximately 99.39% accuracy on the internal CIC-DDoS2019 test set, but performance decreased on the external datasets. This highlights the challenge of generalizing DDoS detection models across different network environments.

## Run
Install the required libraries:

```bash
pip install pandas numpy scikit-learn xgboost lightgbm matplotlib seaborn joblib
```

Configure the dataset paths in `ddos_cross_temporal_validation.py`, then run:

```bash
python ddos_cross_temporal_validation.py
```

## Authors
- Afrina M
- Mamtha K
- Rishi Kesav A