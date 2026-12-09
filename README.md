# ECG Heartbeat Classification (1D CNN)

A machine learning project that classifies ECG heartbeats from the **MIT-BIH Arrhythmia Database** as **Normal** or **Adverse** (any arrhythmia). It compares a **1D Convolutional Neural Network** with Logistic Regression, Random Forest and XGBoost, and uses **SMOTE** to handle class imbalance.

## Dataset

- **Source:** [Heartbeat dataset (Kaggle, MIT-BIH Arrhythmia Database)](https://www.kaggle.com/datasets/shayanfazeli/heartbeat)
- **Files used:** `mitbih_train.csv` (87,554 heartbeats) and `mitbih_test.csv` (21,892 heartbeats)
- **Format:** each row is one heartbeat with 187 ECG amplitude values plus a class label
- **Original classes:** Normal (N), Supraventricular (S), Ventricular (V), Fusion (F), Unclassifiable (Q)
- **This project:** binary classification, with class 0 = Normal and classes 1-4 = Adverse
- **Imbalance:** about 82.8% Normal and 17.2% Adverse

> **Download the dataset and place `mitbih_train.csv` and `mitbih_test.csv` in the same folder as the notebook.**
> The files are large, so they are not included in this repository.

## Approach

1. Loaded and explored the data, then plotted sample ECG waveforms for each class
2. Converted the 5 classes into Normal vs Adverse
3. Standardized the signals (scaler fitted on training data only)
4. Applied **SMOTE** to the training set only (72,471 Normal and 15,083 Adverse became 72,471 each)
5. Engineered **12 statistical features** per beat (mean, std, min, max, range, skewness, kurtosis, R-peak amplitude and position, mean absolute deviation, energy, zero-crossing rate), giving 199 features for the classical models
6. Trained 4 models: Logistic Regression, Random Forest, XGBoost and a 1D CNN
7. Tuned the XGBoost decision threshold to maximize F1
8. Evaluated with accuracy, precision, recall, F1, ROC-AUC, confusion matrices and ROC curves

### 1D CNN architecture

Three Conv1D blocks (32, 64 and 128 filters) with BatchNormalization, MaxPooling and Dropout, followed by Dense layers (128 and 64) and a sigmoid output. The CNN uses the raw 187-point signal and was trained for 5 epochs with the Adam optimizer, early stopping and learning-rate reduction.

## Results

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 86.31% | 57.27% | 81.08% | 67.13% | 0.9133 |
| Random Forest | **98.25%** | **97.37%** | 92.34% | **94.79%** | 0.9952 |
| XGBoost | 97.63% | 93.67% | 92.50% | 93.08% | 0.9904 |
| XGBoost (tuned threshold) | 97.83% | 96.12% | 91.12% | 93.55% | 0.9904 |
| 1D CNN | 98.09% | 92.37% | **96.93%** | 94.60% | **0.9955** |

- **Best F1-score:** Random Forest (94.79%), closely followed by the 1D CNN (94.60%).
- **Highest recall and ROC-AUC:** the 1D CNN (96.93% and 0.9955). It misses the fewest Adverse beats, which matters most in a medical setting.
- **Random Forest confusion matrix:** 18,024 true negatives, 94 false positives, 289 false negatives, 3,485 true positives.
- **Logistic Regression** is the weakest, which shows that a linear boundary is not enough for ECG signals.

Neural network results can vary slightly between runs.

## Limitations

- The test set was also used as validation data for the CNN's early stopping, for the XGBoost evaluation set and for threshold tuning, so the scores may be slightly optimistic. A separate validation split would be better.
- The CNN was trained for only 5 epochs.
- It is a binary task (Normal vs Adverse). It does not predict the exact arrhythmia type.

## How to Run

1. Clone this repository.
2. Download the dataset from the Kaggle link above and place `mitbih_train.csv` and `mitbih_test.csv` in the same folder as the notebook.
3. Install the requirements:
   ```
   pip install -r requirements.txt
   ```
4. Open `ECG_Classification.ipynb` and run **Kernel > Restart & Run All**. CNN training takes about 4 minutes.

## Tech Stack

Python, TensorFlow/Keras, Scikit-learn, XGBoost, imbalanced-learn (SMOTE), Pandas, NumPy, SciPy, Matplotlib, Seaborn, Jupyter Notebook

## Author

**Pothamsetty Suresh Babu**
Email: pothamsuresh02@gmail.com
