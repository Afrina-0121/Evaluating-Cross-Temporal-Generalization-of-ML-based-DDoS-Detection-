# ============================================================
# BINARY CROSS-DATASET VALIDATION
# TRAINING: CIC-DDoS2019
# EXTERNAL VALIDATION: CICIDS2018 and CICIDS2017
# MODEL: HYBRID RANDOM FOREST + XGBOOST
# ============================================================


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import pandas as pd
import numpy as np
import os
import glob
import gc
import time

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    matthews_corrcoef,
    cohen_kappa_score,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score
)

import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# 2. CONFIGURATION
# ============================================================

folders = {
    '2019': '/content/drive/MyDrive/Dataset_2019/',
    '2018': '/content/drive/MyDrive/Dataset_2018/',
    '2017': '/content/drive/MyDrive/Dataset_2017/'
}

NROWS_PER_FILE = 20000
RANDOM_STATE = 42
TEST_SIZE = 0.20
TOP_K_FEATURES = 20


# ============================================================
# 3. LOAD AND CLEAN DATA
# ============================================================

def load_and_clean(folder, nrows=NROWS_PER_FILE):

    print(f"\nLoading dataset from:")
    print(folder)

    files = glob.glob(
        os.path.join(folder, "*.csv")
    )

    if len(files) == 0:
        raise FileNotFoundError(
            f"No CSV files found in {folder}"
        )

    df_list = []

    for file in files:

        print(
            f"Reading: {os.path.basename(file)}"
        )

        temp_df = pd.read_csv(
            file,
            low_memory=False,
            nrows=nrows
        )

        df_list.append(temp_df)

    df = pd.concat(
        df_list,
        ignore_index=True
    )

    # Clean column names
    df.columns = (
        df.columns
        .astype(str)
        .str.strip()
    )

    # Remove irrelevant columns
    columns_to_drop = [
        'Flow ID',
        'Source IP',
        'Destination IP',
        'Timestamp',
        'SimillarHTTP',
        'Unnamed: 0'
    ]

    df.drop(
        columns=columns_to_drop,
        inplace=True,
        errors='ignore'
    )

    # Clean labels
    df['Label'] = (
        df['Label']
        .astype(str)
        .str.strip()
        .str.upper()
    )

    # Binary classification
    # BENIGN = 0
    # ALL OTHER TRAFFIC = 1
    df['Label'] = df['Label'].apply(
        lambda x: 0
        if 'BENIGN' in x
        else 1
    )

    # Separate labels
    y = df['Label'].copy()

    X = df.drop(
        columns=['Label']
    )

    # Convert all features to numeric
    X = X.apply(
        pd.to_numeric,
        errors='coerce'
    )

    # Replace infinite values
    X.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    # Fill missing values
    X.fillna(
        0,
        inplace=True
    )

    # Remove duplicate columns
    X = X.loc[
        :,
        ~X.columns.duplicated()
    ]

    return X, y


# ============================================================
# 4. LOAD ALL DATASETS
# ============================================================

print("\n==============================================")
print("LOADING CIC-DDoS2019")
print("==============================================")

X_2019, y_2019 = load_and_clean(
    folders['2019']
)


print("\n==============================================")
print("LOADING CICIDS2018")
print("==============================================")

X_2018, y_2018 = load_and_clean(
    folders['2018']
)


print("\n==============================================")
print("LOADING CICIDS2017")
print("==============================================")

X_2017, y_2017 = load_and_clean(
    folders['2017']
)


# ============================================================
# 5. CHECK DATASET LABEL DISTRIBUTION
# ============================================================

print("\n==============================================")
print("LABEL DISTRIBUTION")
print("==============================================")

print("\nCIC-DDoS2019:")
print(y_2019.value_counts())

print("\nCICIDS2018:")
print(y_2018.value_counts())

print("\nCICIDS2017:")
print(y_2017.value_counts())


# ============================================================
# 6. FIND COMMON FEATURES
# ============================================================

common_features = list(
    set(X_2019.columns)
    &
    set(X_2018.columns)
    &
    set(X_2017.columns)
)

common_features = sorted(
    common_features
)

print("\n==============================================")
print("COMMON FEATURES")
print("==============================================")

print(
    f"Number of common features: "
    f"{len(common_features)}"
)

print(common_features)


if len(common_features) < TOP_K_FEATURES:

    print(
        "\nWARNING:"
    )

    print(
        "Number of common features is less "
        "than TOP_K_FEATURES."
    )

    TOP_K_FEATURES = len(
        common_features
    )


# Keep only common features
X_2019 = X_2019[
    common_features
]

X_2018 = X_2018[
    common_features
]

X_2017 = X_2017[
    common_features
]


# ============================================================
# 7. TRAIN-TEST SPLIT ON CIC-DDoS2019
# ============================================================

print("\n==============================================")
print("SPLITTING CIC-DDoS2019")
print("==============================================")

X_train, X_test, y_train, y_test = train_test_split(

    X_2019,

    y_2019,

    test_size=TEST_SIZE,

    random_state=RANDOM_STATE,

    stratify=y_2019
)


print(
    "Training samples:",
    X_train.shape
)

print(
    "Testing samples:",
    X_test.shape
)


# ============================================================
# 8. FEATURE SELECTION
#    ONLY TRAINING DATA IS USED
# ============================================================

print("\n==============================================")
print("FEATURE SELECTION")
print("==============================================")


rf_selector = RandomForestClassifier(

    n_estimators=100,

    random_state=RANDOM_STATE,

    n_jobs=-1

)


print(
    "Training feature selector..."
)


rf_selector.fit(

    X_train,

    y_train

)


feature_importance = pd.DataFrame({

    'Feature': X_train.columns,

    'Importance':
    rf_selector.feature_importances_

})


top_features = (

    feature_importance

    .sort_values(

        by='Importance',

        ascending=False

    )

    .head(TOP_K_FEATURES)

    ['Feature']

    .tolist()

)


print(
    f"\nSelected top "
    f"{len(top_features)} features:"
)


for i, feature in enumerate(

    top_features,

    1

):

    print(
        f"{i}. {feature}"
    )


# Select features
X_train = X_train[
    top_features
]

X_test = X_test[
    top_features
]

X_2018 = X_2018[
    top_features
]

X_2017 = X_2017[
    top_features
]


# ============================================================
# 9. SCALE DATA
#    SCALER FIT ONLY ON TRAINING DATA
# ============================================================

print("\n==============================================")
print("SCALING FEATURES")
print("==============================================")


scaler = StandardScaler()


X_train_scaled = scaler.fit_transform(

    X_train

)


X_test_scaled = scaler.transform(

    X_test

)


X_2018_scaled = scaler.transform(

    X_2018

)


X_2017_scaled = scaler.transform(

    X_2017

)


# ============================================================
# 10. TRAIN HYBRID MODEL
# ============================================================

print("\n==============================================")
print("TRAINING HYBRID RF + XGBOOST MODEL")
print("==============================================")


rf_model = RandomForestClassifier(

    n_estimators=200,

    random_state=RANDOM_STATE,

    n_jobs=-1

)


xgb_model = XGBClassifier(

    n_estimators=200,

    learning_rate=0.1,

    max_depth=6,

    random_state=RANDOM_STATE,

    eval_metric='logloss',

    n_jobs=-1

)


hybrid_model = VotingClassifier(

    estimators=[

        ('rf', rf_model),

        ('xgb', xgb_model)

    ],

    voting='soft'

)


print(
    "Training model..."
)

start_time = time.time() # Start timer

hybrid_model.fit(

    X_train_scaled,

    y_train

)

training_time = time.time() - start_time # End timer
print(f"Training completed in {training_time:.4f} seconds.")


# ============================================================
# ============================================================
# 11. EVALUATION FUNCTION (UPDATED WITH HARDWARE METRICS)
# ============================================================
import joblib

def evaluate_model(
    model,
    X_data,
    y_true,
    dataset_name
):

    print(f"\n==============================================")
    print(f"{dataset_name}")
    print(f"==============================================")

    # --- MEASURE INFERENCE TIME ---
    inf_start = time.time()
    y_pred = model.predict(X_data)
    inf_end = time.time()

    total_time_ms = (inf_end - inf_start) * 1000
    time_per_1k_flows = (total_time_ms / len(X_data)) * 1000

    y_prob = model.predict_proba(X_data)[:, 1]

    # --- MEASURE MEMORY USAGE ---
    joblib.dump(model, 'temp_model.pkl')
    memory_mb = os.path.getsize('temp_model.pkl') / (1024 * 1024)

    # Metrics
    accuracy = accuracy_score(y_true, y_pred)
    mcc = matthews_corrcoef(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)

    # Print results (Now including Hardware Metrics)
    print(f"Inference Time (1k flows) : {time_per_1k_flows:.2f} ms")
    print(f"Model Memory Usage        : {memory_mb:.2f} MB")
    print(f"----------------------------------------------")
    print(f"Accuracy       : {accuracy:.4f}")
    print(f"MCC            : {mcc:.4f}")
    print(f"Cohen's Kappa  : {kappa:.4f}")
    print(f"ROC-AUC        : {roc_auc:.4f}")
    print(f"PR-AUC         : {pr_auc:.4f}")

    print("\nPrediction distribution:")
    print(pd.Series(y_pred).value_counts())

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)

    # Create plots
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle(dataset_name, fontsize=16)

    # -------------------------------
    # Confusion Matrix
    # -------------------------------
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0])
    axes[0].set_title('Confusion Matrix')
    axes[0].set_xlabel('Predicted Label')
    axes[0].set_ylabel('Actual Label')

    # -------------------------------
    # ROC Curve
    # -------------------------------
    axes[1].plot(fpr, tpr, label=f'AUC = {roc_auc:.4f}')
    axes[1].plot([0, 1], [0, 1], 'k--')
    axes[1].set_title('ROC Curve')
    axes[1].set_xlabel('False Positive Rate')
    axes[1].set_ylabel('True Positive Rate')
    axes[1].legend()

    # -------------------------------
    # Precision-Recall Curve
    # -------------------------------
    axes[2].plot(recall, precision)
    axes[2].set_title('Precision-Recall Curve')

    plt.show() # Added plt.show() to ensure graphs render properly
# ============================================================
# 12. INTERNAL TESTING
# ============================================================

results = []


result_2019 = evaluate_model(

    hybrid_model,

    X_test_scaled,

    y_test,

    "CIC-DDoS2019 Internal Test"

)


results.append(

    result_2019

)


# ============================================================
# 13. EXTERNAL VALIDATION: CICIDS2018
# ============================================================

result_2018 = evaluate_model(

    hybrid_model,

    X_2018_scaled,

    y_2018,

    "CICIDS2018 External Validation"

)


results.append(

    result_2018

)


# ============================================================
# 14. EXTERNAL VALIDATION: CICIDS2017
# ============================================================

result_2017 = evaluate_model(

    hybrid_model,

    X_2017_scaled,

    y_2017,

    "CICIDS2017 External Validation"

)


results.append(

    result_2017

)


# ============================================================
# 15. FINAL RESULTS TABLE
# ============================================================

results_df = pd.DataFrame(

    results

)


print("\n==============================================")
print("FINAL RESULTS")
print("==============================================")


print(

    results_df.to_string(

        index=False

    )

)


# ============================================================
# 16. SAVE MODEL COMPONENTS
# ============================================================

import joblib


joblib.dump(

    hybrid_model,

    'Hybrid_RF_XGBoost_CIC_DDoS2019.pkl'

)


joblib.dump(

    scaler,

    'Scaler_CIC_DDoS2019.pkl'

)


joblib.dump(

    top_features,

    'Selected_Features_CIC_DDoS2019.pkl'

)


print(

    "\nModel, scaler, and selected features saved."

)


# ============================================================
# 17. CLEANUP
# ============================================================

del X_2019
del X_2018
del X_2017
del X_train
del X_test
del X_train_scaled
del X_test_scaled
del X_2018_scaled
del X_2017_scaled
del y_2019
del y_2018
del y_2017
del y_train
del y_test

gc.collect()


print(
    "\n=============================================="
)

print(
    "EXPERIMENT COMPLETED SUCCESSFULLY"
)

print(
    "=============================================="
)
