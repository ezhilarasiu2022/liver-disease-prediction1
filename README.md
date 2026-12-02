# LiverCare

Streamlit application for liver-disease screening research using clinical laboratory measurements.

## Dataset

The application downloads the full Kaggle Liver Patient Dataset (LPD) training CSV through KaggleHub on first launch, checks candidate CSV files for at least 30,000 rows, and falls back to a public mirror if KaggleHub does not expose the correct training CSV. The expected file contains 30,691 patient records, 10 clinical predictors and the `Result` target.

Dataset page: https://www.kaggle.com/datasets/abhi8923shriv/liver-disease-patient-dataset

An internet connection is required for the first download. The dataset loader correctly unpacks the four values returned by the data-preparation function before checking the number of patient rows. The dataset is downloaded at runtime; it is not embedded in this ZIP. You can also download the complete `Liver Patient Dataset (LPD)_train.csv` file from Kaggle and upload it in the sidebar. Files with fewer than 30,000 rows are rejected so a small demonstration sample cannot be mistaken for the full research dataset.

The original target convention is `1 = liver disease` and `2 = no liver disease`. The application maps these to `1` and `0` respectively.

## Three models only

1. **Gradient Boosting** — classical benchmark.
2. **Quantum Kernel SVM (QSVM)** — quantum-kernel classifier using a four-qubit state-vector feature map.
3. **Quantum-Classical Hybrid Ensemble** — combines Logistic Regression and Random Forest trained on the full training partition with a QSVM component trained on a stratified subset.

No other classifiers are trained or shown in the application.

## Evaluation

- Stratified 80:20 train-test split.
- Gradient Boosting and the hybrid model's classical components train on the complete training partition.
- QSVM uses a stratified subset of up to 800 training records because quantum-kernel simulation scales quadratically.
- All three models are evaluated on every record in the held-out test partition.
- Metrics: accuracy, precision, recall, F1-score, ROC-AUC, confusion matrix and classification report.

The app displays the training and evaluation sample sizes. Quantum models run on a local state-vector simulator; this is not execution on physical quantum hardware. Report the different training sizes clearly in research documentation. A high accuracy is not guaranteed.

## Run on Windows

```powershell
python -m venv .venv
.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Application features

- Full-dataset download or full CSV upload
- Clinical parameter screening form
- Three-model comparison
- Quantum-classical ensemble prediction
- Confusion matrices and classification reports
- Downloadable evaluation metrics
- Liver-health guidance
- Symptom follow-up log and CSV export

## Medical use

For research and educational screening support only. This application does not confirm a diagnosis, determine disease stage, or prescribe treatment. A qualified healthcare professional must interpret clinical results.
