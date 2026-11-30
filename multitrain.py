import os
import warnings
import joblib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
    learning_curve
)

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    roc_curve,
    roc_auc_score
)

from xgboost import XGBClassifier


warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_PATH = "fatigue_dataset.csv"

RESULT_FOLDER = "paper_results"

BEST_MODEL_PATH = "best_fatigue_model.pkl"

FEATURE_FILE_PATH = "fatigue_features.pkl"


os.makedirs(
    RESULT_FOLDER,
    exist_ok=True
)


# ============================================================
# LOAD DATASET
# ============================================================

print("\n==================================================")
print("MULTI-MODEL DRIVER FATIGUE CLASSIFICATION")
print("==================================================")


df = pd.read_csv(
    DATASET_PATH
)


print("\nDataset Shape:")

print(
    df.shape
)


print("\nDataset Columns:")

print(
    df.columns.tolist()
)


print("\nFirst Five Rows:")

print(
    df.head()
)


print("\nMissing Values:")

print(
    df.isnull().sum()
)


print("\nLabel Distribution:")

print(
    df["Label"].value_counts()
)


# ============================================================
# DATA CLEANING
# ============================================================

df = df.dropna()


print("\nDataset Shape After Cleaning:")

print(
    df.shape
)


# ============================================================
# FEATURE SELECTION
# ============================================================

FEATURES = [
    "EAR",
    "MAR",
    "Blink_Count",
    "Eye_Closed_Duration",
    "Yawn_Count"
]


X = df[
    FEATURES
]


y = df[
    "Label"
]


print("\nSelected Fatigue Features:")

for feature in FEATURES:

    print(
        "-",
        feature
    )


print(
    "\nInput Shape:",
    X.shape
)


print(
    "Target Shape:",
    y.shape
)


# ============================================================
# TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


print("\n==================================================")
print("TRAIN TEST SPLIT")
print("==================================================")


print(
    "Training Samples:",
    len(X_train)
)


print(
    "Testing Samples:",
    len(X_test)
)


print("\nTraining Label Distribution:")

print(
    y_train.value_counts()
)


print("\nTesting Label Distribution:")

print(
    y_test.value_counts()
)


# ============================================================
# CROSS VALIDATION CONFIGURATION
# ============================================================

cv_strategy = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# ============================================================
# RANDOM FOREST MODEL
# ============================================================

print("\n==================================================")
print("RANDOM FOREST MODEL")
print("==================================================")


rf_model = RandomForestClassifier(
    n_estimators=150,
    max_depth=8,
    min_samples_split=8,
    min_samples_leaf=4,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)


# ============================================================
# RANDOM FOREST CROSS VALIDATION
# ============================================================

print(
    "\nRunning Random Forest 5-Fold Cross Validation..."
)


rf_cv_scores = cross_val_score(
    rf_model,
    X,
    y,
    cv=cv_strategy,
    scoring="accuracy",
    n_jobs=-1
)


rf_cv_mean = np.mean(
    rf_cv_scores
)


rf_cv_std = np.std(
    rf_cv_scores
)


print(
    "\nRandom Forest Fold Accuracies:"
)


for index, score in enumerate(
    rf_cv_scores,
    start=1
):

    print(
        f"Fold {index}: {score * 100:.2f}%"
    )


print(
    f"\nRF Mean CV Accuracy: {rf_cv_mean * 100:.2f}%"
)


print(
    f"RF CV Standard Deviation: {rf_cv_std * 100:.4f}%"
)


# ============================================================
# TRAIN RANDOM FOREST
# ============================================================

print(
    "\nTraining Random Forest..."
)


rf_model.fit(
    X_train,
    y_train
)


# ============================================================
# RANDOM FOREST PREDICTION
# ============================================================

rf_prediction = rf_model.predict(
    X_test
)


rf_probability = rf_model.predict_proba(
    X_test
)[:, 1]


# ============================================================
# RANDOM FOREST METRICS
# ============================================================

rf_accuracy = accuracy_score(
    y_test,
    rf_prediction
)


rf_precision = precision_score(
    y_test,
    rf_prediction,
    zero_division=0
)


rf_recall = recall_score(
    y_test,
    rf_prediction,
    zero_division=0
)


rf_f1 = f1_score(
    y_test,
    rf_prediction,
    zero_division=0
)


rf_auc = roc_auc_score(
    y_test,
    rf_probability
)


print("\nRANDOM FOREST TEST RESULTS")

print(
    "--------------------------------------------------"
)


print(
    f"Accuracy       : {rf_accuracy * 100:.2f}%"
)


print(
    f"Precision      : {rf_precision * 100:.2f}%"
)


print(
    f"Recall         : {rf_recall * 100:.2f}%"
)


print(
    f"F1 Score       : {rf_f1 * 100:.2f}%"
)


print(
    f"AUC Score      : {rf_auc:.6f}"
)


print(
    f"Mean CV Acc.   : {rf_cv_mean * 100:.2f}%"
)


print(
    f"CV Std. Dev.   : {rf_cv_std * 100:.4f}%"
)


print("\nRandom Forest Classification Report:\n")


print(
    classification_report(
        y_test,
        rf_prediction,
        target_names=[
            "Alert",
            "Fatigued"
        ],
        zero_division=0
    )
)


# ============================================================
# XGBOOST MODEL
# ============================================================

print("\n==================================================")
print("XGBOOST MODEL")
print("==================================================")


xgb_model = XGBClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.80,
    colsample_bytree=0.80,
    objective="binary:logistic",
    eval_metric=[
        "logloss",
        "error"
    ],
    random_state=42,
    n_jobs=-1
)


# ============================================================
# XGBOOST CROSS VALIDATION
# ============================================================

print(
    "\nRunning XGBoost 5-Fold Cross Validation..."
)


xgb_cv_scores = cross_val_score(
    xgb_model,
    X,
    y,
    cv=cv_strategy,
    scoring="accuracy",
    n_jobs=-1
)


xgb_cv_mean = np.mean(
    xgb_cv_scores
)


xgb_cv_std = np.std(
    xgb_cv_scores
)


print(
    "\nXGBoost Fold Accuracies:"
)


for index, score in enumerate(
    xgb_cv_scores,
    start=1
):

    print(
        f"Fold {index}: {score * 100:.2f}%"
    )


print(
    f"\nXGB Mean CV Accuracy: {xgb_cv_mean * 100:.2f}%"
)


print(
    f"XGB CV Standard Deviation: {xgb_cv_std * 100:.4f}%"
)


# ============================================================
# TRAIN XGBOOST
# ============================================================

print(
    "\nTraining XGBoost..."
)


xgb_model.fit(
    X_train,
    y_train,
    eval_set=[
        (
            X_train,
            y_train
        ),
        (
            X_test,
            y_test
        )
    ],
    verbose=False
)


# ============================================================
# XGBOOST PREDICTION
# ============================================================

xgb_prediction = xgb_model.predict(
    X_test
)


xgb_probability = xgb_model.predict_proba(
    X_test
)[:, 1]


# ============================================================
# XGBOOST METRICS
# ============================================================

xgb_accuracy = accuracy_score(
    y_test,
    xgb_prediction
)


xgb_precision = precision_score(
    y_test,
    xgb_prediction,
    zero_division=0
)


xgb_recall = recall_score(
    y_test,
    xgb_prediction,
    zero_division=0
)


xgb_f1 = f1_score(
    y_test,
    xgb_prediction,
    zero_division=0
)


xgb_auc = roc_auc_score(
    y_test,
    xgb_probability
)


print("\nXGBOOST TEST RESULTS")


print(
    "--------------------------------------------------"
)


print(
    f"Accuracy       : {xgb_accuracy * 100:.2f}%"
)


print(
    f"Precision      : {xgb_precision * 100:.2f}%"
)


print(
    f"Recall         : {xgb_recall * 100:.2f}%"
)


print(
    f"F1 Score       : {xgb_f1 * 100:.2f}%"
)


print(
    f"AUC Score      : {xgb_auc:.6f}"
)


print(
    f"Mean CV Acc.   : {xgb_cv_mean * 100:.2f}%"
)


print(
    f"CV Std. Dev.   : {xgb_cv_std * 100:.4f}%"
)


print("\nXGBoost Classification Report:\n")


print(
    classification_report(
        y_test,
        xgb_prediction,
        target_names=[
            "Alert",
            "Fatigued"
        ],
        zero_division=0
    )
)
# ============================================================
# COMBINED PAPER GRAPHS
# RANDOM FOREST VS XGBOOST
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import learning_curve
from sklearn.metrics import roc_curve


COMBINED_RESULT_FOLDER = "combined_paper_results"

os.makedirs(
    COMBINED_RESULT_FOLDER,
    exist_ok=True
)


# ============================================================
# FIGURE 1
# COMBINED MODEL PERFORMANCE COMPARISON
# ============================================================

metric_names = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "AUC",
    "CV Accuracy"
]


rf_scores = np.array([
    rf_accuracy,
    rf_precision,
    rf_recall,
    rf_f1,
    rf_auc,
    rf_cv_mean
]) * 100


xgb_scores = np.array([
    xgb_accuracy,
    xgb_precision,
    xgb_recall,
    xgb_f1,
    xgb_auc,
    xgb_cv_mean
]) * 100


x = np.arange(
    len(metric_names)
)


width = 0.35


plt.figure(
    figsize=(12, 7)
)


rf_bars = plt.bar(
    x - width / 2,
    rf_scores,
    width,
    label="Random Forest"
)


xgb_bars = plt.bar(
    x + width / 2,
    xgb_scores,
    width,
    label="XGBoost"
)


plt.xlabel(
    "Evaluation Metrics",
    fontsize=12
)


plt.ylabel(
    "Performance (%)",
    fontsize=12
)


plt.title(
    "Performance Comparison of Random Forest and XGBoost",
    fontsize=14
)


plt.xticks(
    x,
    metric_names
)


plt.ylim(
    95,
    100.5
)


plt.legend()


plt.grid(
    axis="y",
    alpha=0.3
)


for bars in [
    rf_bars,
    xgb_bars
]:

    for bar in bars:

        value = bar.get_height()

        plt.text(
            bar.get_x()
            + bar.get_width() / 2,
            value + 0.05,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
            rotation=90
        )


plt.tight_layout()


plt.savefig(
    os.path.join(
        COMBINED_RESULT_FOLDER,
        "01_combined_model_performance.png"
    ),
    dpi=300,
    bbox_inches="tight"
)


plt.show()


# ============================================================
# FIGURE 2
# COMBINED LEARNING CURVE
# ============================================================

print(
    "\nGenerating Combined Learning Curve..."
)


rf_train_sizes, rf_train_scores, rf_val_scores = learning_curve(
    rf_model,
    X,
    y,
    cv=cv_strategy,
    scoring="accuracy",
    train_sizes=np.linspace(
        0.1,
        1.0,
        10
    ),
    n_jobs=-1
)


xgb_train_sizes, xgb_train_scores, xgb_val_scores = learning_curve(
    xgb_model,
    X,
    y,
    cv=cv_strategy,
    scoring="accuracy",
    train_sizes=np.linspace(
        0.1,
        1.0,
        10
    ),
    n_jobs=-1
)


rf_train_mean = np.mean(
    rf_train_scores,
    axis=1
)


rf_val_mean = np.mean(
    rf_val_scores,
    axis=1
)


xgb_train_mean = np.mean(
    xgb_train_scores,
    axis=1
)


xgb_val_mean = np.mean(
    xgb_val_scores,
    axis=1
)


plt.figure(
    figsize=(11, 7)
)


plt.plot(
    rf_train_sizes,
    rf_train_mean,
    marker="o",
    linewidth=2,
    label="RF Training Accuracy"
)


plt.plot(
    rf_train_sizes,
    rf_val_mean,
    marker="o",
    linewidth=2,
    linestyle="--",
    label="RF Validation Accuracy"
)


plt.plot(
    xgb_train_sizes,
    xgb_train_mean,
    marker="s",
    linewidth=2,
    label="XGBoost Training Accuracy"
)


plt.plot(
    xgb_train_sizes,
    xgb_val_mean,
    marker="s",
    linewidth=2,
    linestyle="--",
    label="XGBoost Validation Accuracy"
)


plt.xlabel(
    "Number of Training Samples",
    fontsize=12
)


plt.ylabel(
    "Accuracy",
    fontsize=12
)


plt.title(
    "Combined Learning Curve of Random Forest and XGBoost",
    fontsize=14
)


plt.legend()


plt.grid(
    alpha=0.3
)


plt.tight_layout()


plt.savefig(
    os.path.join(
        COMBINED_RESULT_FOLDER,
        "02_combined_learning_curve.png"
    ),
    dpi=300,
    bbox_inches="tight"
)


plt.show()


# ============================================================
# FIGURE 3
# XGBOOST COMBINED ACCURACY AND LOSS
# ============================================================

evaluation_results = xgb_model.evals_result()


train_loss = np.array(
    evaluation_results[
        "validation_0"
    ][
        "logloss"
    ]
)


validation_loss = np.array(
    evaluation_results[
        "validation_1"
    ][
        "logloss"
    ]
)


train_error = np.array(
    evaluation_results[
        "validation_0"
    ][
        "error"
    ]
)


validation_error = np.array(
    evaluation_results[
        "validation_1"
    ][
        "error"
    ]
)


train_accuracy = (
    1 - train_error
)


validation_accuracy = (
    1 - validation_error
)


iterations = np.arange(
    1,
    len(train_loss) + 1
)


fig, axis1 = plt.subplots(
    figsize=(11, 7)
)


axis1.plot(
    iterations,
    train_accuracy,
    linewidth=2,
    label="Training Accuracy"
)


axis1.plot(
    iterations,
    validation_accuracy,
    linewidth=2,
    linestyle="--",
    label="Validation Accuracy"
)


axis1.set_xlabel(
    "Boosting Iterations",
    fontsize=12
)


axis1.set_ylabel(
    "Accuracy",
    fontsize=12
)


axis2 = axis1.twinx()


axis2.plot(
    iterations,
    train_loss,
    linewidth=2,
    label="Training Loss"
)


axis2.plot(
    iterations,
    validation_loss,
    linewidth=2,
    linestyle="--",
    label="Validation Loss"
)


axis2.set_ylabel(
    "Log Loss",
    fontsize=12
)


lines1, labels1 = (
    axis1.get_legend_handles_labels()
)


lines2, labels2 = (
    axis2.get_legend_handles_labels()
)


axis1.legend(
    lines1 + lines2,
    labels1 + labels2,
    loc="center right"
)


plt.title(
    "XGBoost Training Accuracy and Loss Analysis",
    fontsize=14
)


axis1.grid(
    alpha=0.3
)


plt.tight_layout()


plt.savefig(
    os.path.join(
        COMBINED_RESULT_FOLDER,
        "03_xgboost_accuracy_loss.png"
    ),
    dpi=300,
    bbox_inches="tight"
)


plt.show()


# ============================================================
# FIGURE 4
# COMBINED ROC CURVE
# ============================================================

rf_fpr, rf_tpr, _ = roc_curve(
    y_test,
    rf_probability
)


xgb_fpr, xgb_tpr, _ = roc_curve(
    y_test,
    xgb_probability
)


plt.figure(
    figsize=(9, 7)
)


plt.plot(
    rf_fpr,
    rf_tpr,
    linewidth=2,
    label=(
        f"Random Forest "
        f"(AUC = {rf_auc:.6f})"
    )
)


plt.plot(
    xgb_fpr,
    xgb_tpr,
    linewidth=2,
    label=(
        f"XGBoost "
        f"(AUC = {xgb_auc:.6f})"
    )
)


plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)


plt.xlabel(
    "False Positive Rate",
    fontsize=12
)


plt.ylabel(
    "True Positive Rate",
    fontsize=12
)


plt.title(
    "ROC Curve Comparison of Random Forest and XGBoost",
    fontsize=14
)


plt.legend(
    loc="lower right"
)


plt.grid(
    alpha=0.3
)


plt.tight_layout()


plt.savefig(
    os.path.join(
        COMBINED_RESULT_FOLDER,
        "04_combined_roc_curve.png"
    ),
    dpi=300,
    bbox_inches="tight"
)


plt.show()


# ============================================================
# FIGURE 5
# COMBINED FEATURE IMPORTANCE
# ============================================================

rf_importance = (
    rf_model.feature_importances_
)


xgb_importance = (
    xgb_model.feature_importances_
)


feature_positions = np.arange(
    len(FEATURES)
)


width = 0.35


plt.figure(
    figsize=(11, 7)
)


plt.barh(
    feature_positions - width / 2,
    rf_importance,
    width,
    label="Random Forest"
)


plt.barh(
    feature_positions + width / 2,
    xgb_importance,
    width,
    label="XGBoost"
)


plt.yticks(
    feature_positions,
    FEATURES
)


plt.xlabel(
    "Feature Importance Score",
    fontsize=12
)


plt.ylabel(
    "Fatigue Features",
    fontsize=12
)


plt.title(
    "Feature Importance Comparison of Random Forest and XGBoost",
    fontsize=14
)


plt.legend()


plt.grid(
    axis="x",
    alpha=0.3
)


plt.tight_layout()


plt.savefig(
    os.path.join(
        COMBINED_RESULT_FOLDER,
        "05_combined_feature_importance.png"
    ),
    dpi=300,
    bbox_inches="tight"
)


plt.show()


# ============================================================
# SAVE COMBINED MODEL RESULT TABLE
# ============================================================

combined_results = pd.DataFrame({

    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "AUC",
        "CV Accuracy"
    ],

    "Random Forest": [
        rf_accuracy,
        rf_precision,
        rf_recall,
        rf_f1,
        rf_auc,
        rf_cv_mean
    ],

    "XGBoost": [
        xgb_accuracy,
        xgb_precision,
        xgb_recall,
        xgb_f1,
        xgb_auc,
        xgb_cv_mean
    ]

})


combined_results.to_csv(
    os.path.join(
        COMBINED_RESULT_FOLDER,
        "combined_model_results.csv"
    ),
    index=False
)


print(
    "\n=================================================="
)


print(
    "COMBINED PAPER GRAPHS GENERATED"
)


print(
    "=================================================="
)


print(
    """
1. Combined Model Performance Comparison
2. Combined Learning Curve
3. XGBoost Accuracy and Loss Analysis
4. Combined ROC Curve
5. Combined Feature Importance
"""
)


print(
    "Saved Folder:",
    COMBINED_RESULT_FOLDER
)


print(
    "=================================================="
)

