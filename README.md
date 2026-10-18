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

## 📊 Results

### Model Accuracy Comparison

| Model             | CIC-DDoS2019 | CSE-CIC-IDS2018 | CICIDS2017 |
| ----------------- | -----------: | --------------: | ---------: |
| Random Forest     |       99.39% |          35.34% |     63.42% |
| XGBoost           |       99.39% |          45.02% |     62.34% |
| LightGBM          |       99.38% |          48.02% |     61.20% |
| Hybrid RF–XGBoost |       99.39% |          44.21% |     60.96% |

### Key Findings

* All models achieved approximately **99.39% accuracy** on the internal CIC-DDoS2019 test dataset.
* LightGBM achieved the highest accuracy on CSE-CIC-IDS2018 (**48.02%**).
* Random Forest achieved the highest accuracy on CICIDS2017 (**63.42%**).
* Performance decreased significantly on external datasets, demonstrating the challenges of cross-dataset generalization.
* The hybrid ensemble did not consistently outperform the individual models.

**Conclusion:** High accuracy on a single dataset does not guarantee reliable DDoS detection across different network environments. Cross-dataset evaluation is essential for assessing model generalization.

## Authors
- Afrina M
- Mamtha K
- Rishi Kesav A