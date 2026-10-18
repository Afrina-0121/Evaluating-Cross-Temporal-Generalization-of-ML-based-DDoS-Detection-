# Cross-Temporal Generalization of Machine Learning Models for DDoS Attack Detection

An empirical machine learning framework for investigating the cross-temporal and cross-domain generalization of tree-based classifiers and a hybrid soft-voting ensemble for binary Distributed Denial-of-Service (DDoS) attack detection.

## 📌 Project Overview

Machine learning-based Intrusion Detection Systems (IDS) often achieve more than 99% accuracy when evaluated using randomized train-test splits from a single dataset. However, this performance may not generalize to network traffic collected at different times or from different network environments.

This project investigates the reliability of machine learning models under **temporal distribution shift and cross-domain network changes**. Four classifiers are trained exclusively on CIC-DDoS2019 and evaluated on two external datasets: CSE-CIC-IDS2018 and CICIDS2017.

The study evaluates whether high internal accuracy translates into reliable real-world DDoS detection.

## 🎯 Objectives

* Compare Random Forest, XGBoost, LightGBM, and a Hybrid RF–XGBoost ensemble.
* Evaluate model generalization across datasets collected in different years and network environments.
* Investigate the effects of distribution shift on Precision-Recall AUC (PR-AUC) and Matthews Correlation Coefficient (MCC).
* Assess whether the hybrid ensemble significantly outperforms individual classifiers.
* Compare training time, inference latency, and serialized model size.

## 🔬 Research Questions

1. How do the four classifiers perform on the internal CIC-DDoS2019 test set?
2. How does performance change when the same trained models are evaluated on CSE-CIC-IDS2018 and CICIDS2017?
3. How does cross-temporal distribution shift affect PR-AUC and MCC?
4. Does the hybrid RF–XGBoost ensemble provide statistically significant improvements over individual classifiers?

## 📂 Datasets

The study uses three publicly available network traffic datasets from the Canadian Institute for Cybersecurity.

| Dataset         | Purpose                       | Description                                                    |
| --------------- | ----------------------------- | -------------------------------------------------------------- |
| CIC-DDoS2019    | Training and internal testing | DDoS traffic covering multiple attack categories               |
| CSE-CIC-IDS2018 | External validation           | Network traffic generated in an AWS cloud environment          |
| CICIDS2017      | External validation           | Network traffic representing legacy on-premises infrastructure |

### DDoS Attack Categories

The CIC-DDoS2019 data used in this study covers seven major attack categories:

* DNS
* LDAP
* MSSQL
* NetBIOS
* NTP
* SYN
* UDP

### Sampling Strategy

To manage computational requirements, the pipeline ingests up to 20,000 rows per file using a fixed random seed of `42`.

The internal CIC-DDoS2019 data is divided using an 80:20 stratified train-test split.

## ⚙️ Methodology

### 1. Data Cleaning and Preprocessing

* Remove non-generalizable metadata and network identifiers, including Flow ID, source IP, destination IP, timestamp, and other specified identifier columns.
* Convert labels into a binary classification format:

  * `0` — Benign traffic
  * `1` — Malicious traffic
* Convert features to numeric types.
* Replace infinite values with missing values.
* Impute missing values with zero.
* Remove duplicate columns.

### 2. Cross-Dataset Feature Alignment

* Identify the common statistical flow features available across all three datasets.
* Use the intersection of common columns to establish a shared feature space.
* Perform an 80:20 stratified train-test split on CIC-DDoS2019.
* Fit a Random Forest feature selector only on the 2019 training data.
* Select the top 20 features based on Gini impurity reduction.
* Fit the StandardScaler only on the 2019 training data and apply the same transformation to internal and external test sets.

These steps are designed to prevent information leakage from the external validation datasets into model training.

### 3. Machine Learning Models

| Model             | Configuration                                      |
| ----------------- | -------------------------------------------------- |
| Random Forest     | 200 estimators, random state 42                    |
| XGBoost           | 200 estimators, learning rate 0.1, maximum depth 6 |
| LightGBM          | 200 estimators, learning rate 0.1                  |
| Hybrid RF–XGBoost | Unweighted soft-voting ensemble                    |

The hybrid ensemble averages the predicted class probabilities of Random Forest and XGBoost and applies a threshold of `0.5` for binary classification.

### 4. Evaluation Metrics

The models are evaluated using:

* **Accuracy:** Overall proportion of correctly classified samples.
* **ROC-AUC:** Ability to distinguish between benign and malicious traffic across classification thresholds.
* **PR-AUC:** Precision-recall performance, particularly useful when class distributions are imbalanced.
* **MCC:** A balanced measure of binary classification quality.
* **Cohen's Kappa:** Agreement between predicted and actual labels beyond chance.
* **McNemar's Test:** Statistical comparison of paired classifier predictions.
* **Computational profiling:** Training time, inference latency, and serialized model size.

## 📊 Experimental Results

### 1. Cross-Dataset Accuracy Comparison

| Model             | CIC-DDoS2019 Internal | CSE-CIC-IDS2018 External | CICIDS2017 External |
| ----------------- | --------------------: | -----------------------: | ------------------: |
| Hybrid RF–XGBoost |                99.39% |                   44.21% |              60.96% |
| Random Forest     |                99.39% |                   35.34% |              63.42% |
| XGBoost           |                99.39% |                   45.02% |              62.34% |
| LightGBM          |                99.38% |                   48.02% |              61.20% |

**Key observation:** All four models achieve approximately 99.39% internal accuracy, but their performance drops substantially on external datasets. LightGBM achieves the highest external accuracy on CSE-CIC-IDS2018, while Random Forest achieves the highest on CICIDS2017.

### 2. Hybrid Model Evaluation

| Dataset                  | Accuracy | ROC-AUC | PR-AUC |     MCC | Cohen's Kappa |
| ------------------------ | -------: | ------: | -----: | ------: | ------------: |
| CIC-DDoS2019 Internal    |   0.9939 |  0.9985 | 0.9997 |  0.9664 |        0.9664 |
| CSE-CIC-IDS2018 External |   0.4421 |  0.4723 | 0.6771 | -0.1200 |       -0.1138 |
| CICIDS2017 External      |   0.6096 |  0.5671 | 0.0188 |  0.0089 |        0.0089 |

The external results demonstrate that accuracy alone is insufficient to assess the reliability of a DDoS detection model under distribution shift. The hybrid model exhibits weak discrimination and very low MCC on external datasets.

### 3. Statistical Significance Testing

Pairwise McNemar's tests on the internal CIC-DDoS2019 test set produced the following results:

| Comparison               | p-value | Interpretation                |
| ------------------------ | ------: | ----------------------------- |
| Hybrid vs. XGBoost       |  1.0000 | Not statistically significant |
| Hybrid vs. LightGBM      |  0.8899 | Not statistically significant |
| Hybrid vs. Random Forest |  1.0000 | Not statistically significant |

At the 0.05 significance level, none of these comparisons provides evidence of a statistically significant improvement by the hybrid ensemble on the internal test set.

### 4. Computational Performance

| Model             | Training Time (s) | Inference Time (ms/1,000 flows) | Model Size (MB) |
| ----------------- | ----------------: | ------------------------------: | --------------: |
| Hybrid RF–XGBoost |             25.48 |                           12.77 |           18.11 |
| Random Forest     |             28.48 |                           14.20 |           17.63 |
| XGBoost           |              4.46 |                            4.62 |            0.48 |
| LightGBM          |              3.18 |                            7.28 |            0.62 |

Experiments were conducted in a CPU-only Google Colab environment using an Intel Xeon CPU and 16 GB RAM.

XGBoost and LightGBM have lower reported training times and serialized model sizes than the hybrid ensemble.

## 🧰 Technologies Used

* Python 3.12
* Pandas
* NumPy
* Scikit-learn
* XGBoost
* LightGBM
* Matplotlib
* Seaborn
* Joblib
* Google Colab

## 💻 Installation and Usage

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd <YOUR_REPOSITORY_NAME>
```

Replace the placeholders with your actual GitHub repository URL and directory name.

### 2. Install Dependencies

```bash
pip install pandas numpy scikit-learn xgboost lightgbm matplotlib seaborn joblib
```

### 3. Download the Datasets

Obtain the CIC-DDoS2019, CSE-CIC-IDS2018, and CICIDS2017 CSV files from the Canadian Institute for Cybersecurity's public dataset repository.

Organize the files into separate directories:

```text
project/
├── datasets/
│   ├── Dataset_2019/
│   ├── Dataset_2018/
│   └── Dataset_2017/
├── ddos_cross_temporal_validation.py
├── README.md
└── requirements.txt
```

Update the directory paths in the Python script to match your local environment.

Example:

```python
folders = {
    "2019": "datasets/Dataset_2019/",
    "2018": "datasets/Dataset_2018/",
    "2017": "datasets/Dataset_2017/"
}
```

Adjust the directory structure to match the actual organization of your files.

### 4. Run the Experiment

```bash
python ddos_cross_temporal_validation.py
```

The pipeline performs data ingestion, preprocessing, feature alignment, feature selection, model training, cross-dataset evaluation, and plot generation.

### 5. Generated Artifacts

The pipeline is documented as exporting the following files using Joblib:

```text
Hybrid_RF_XGBoost_CIC_DDoS2019.pkl
Scaler_CIC_DDoS2019.pkl
Selected_Features_CIC_DDoS2019.pkl
```

These files represent the trained hybrid model, fitted scaler, and selected feature names, respectively. They are generated when the corresponding export steps are implemented and executed successfully.

## 📈 Expected Outputs

The experiment generates evaluation results and visualizations, including:

* Confusion matrices
* ROC curves
* Precision-recall curves
* Cross-dataset performance comparisons
* Model training and inference benchmarks

Actual results depend on the dataset files, preprocessing configuration, software environment, and implementation.

## 🔐 Research Significance

This project highlights an important challenge in machine learning-based network security: strong performance on a single benchmark does not guarantee reliable detection on unseen network environments.

The findings motivate further investigation into:

* Cross-dataset validation before deployment
* Concept drift detection and monitoring
* Domain adaptation and model recalibration
* Robust evaluation using class-sensitive metrics
* Computationally efficient intrusion detection for centralized SDN controllers

The results should be interpreted as evidence from the specified datasets and experimental configuration, rather than a guarantee of performance on all operational networks.

## 👥 Authors

**Afrina M**
B.Tech Information Technology — Second Year
Perunthalaivar Kamarajar Institute of Engineering and Technology (PKIET)
Karaikal, Puducherry, India
Email: [afrinamujib2006@gmail.com](mailto:afrinamujib2006@gmail.com)

**Mamtha K**
B.Tech Information Technology — Second Year
Perunthalaivar Kamarajar Institute of Engineering and Technology (PKIET)
Karaikal, Puducherry, India
Email: [mamthaakilesh2007@gmail.com](mailto:mamthaakilesh2007@gmail.com)

**Rishi Kesav A**
B.Tech Information Technology — Second Year
Perunthalaivar Kamarajar Institute of Engineering and Technology (PKIET)
Karaikal, Puducherry, India
Email: [rishiarun2007@gmail.com](mailto:rishiarun2007@gmail.com)

## 📄 Declarations

* **Funding:** This research received no external or corporate funding.
* **Competing Interests:** No potential competing financial or personal interests were reported by the authors.
* **Data Availability:** The network traffic datasets are publicly available through the Canadian Institute for Cybersecurity repositories. Processed subset matrices and pipeline code are available upon reasonable academic request.

## 📚 Data Sources

* Canadian Institute for Cybersecurity — CIC-DDoS2019
* Canadian Institute for Cybersecurity — CSE-CIC-IDS2018
* Canadian Institute for Cybersecurity — CICIDS2017

Use the official Canadian Institute for Cybersecurity website to locate the corresponding dataset pages.

---

*This repository supports academic research into the generalization, reliability, and computational performance of machine learning-based DDoS detection systems.*
