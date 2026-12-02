import re
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.base import clone

RANDOM_STATE = 42
TARGET_CANDIDATES = ["Result", "Dataset", "Selector", "target", "Target", "class", "Class"]
EXPECTED_FEATURES = [
    "Age_of_the_patient", "Gender_of_the_patient", "Total_Bilirubin", "Direct_Bilirubin",
    "Alkphos_Alkaline_Phosphotase", "Sgpt_Alamine_Aminotransferase",
    "Sgot_Aspartate_Aminotransferase", "Total_Protiens", "ALB_Albumin", "A_G_Ratio"
]
NUMERIC_FEATURES = [c for c in EXPECTED_FEATURES if c != "Gender_of_the_patient"]

ALIASES = {
    "age_of_the_patient": "Age_of_the_patient", "age": "Age_of_the_patient",
    "gender_of_the_patient": "Gender_of_the_patient", "gender": "Gender_of_the_patient",
    "total_bilirubin": "Total_Bilirubin", "direct_bilirubin": "Direct_Bilirubin",
     "alkphos_alkaline_phosphotase": "Alkphos_Alkaline_Phosphotase",
    "alkaline_phosphotase": "Alkphos_Alkaline_Phosphotase",
    "alamine_aminotransferase": "Sgpt_Alamine_Aminotransferase",
    "aspartate_aminotransferase": "Sgot_Aspartate_Aminotransferase",
    "albumin_and_globulin_ratio": "A_G_Ratio",
     "alkphos_alkaline_phosphotase": "Alkphos_Alkaline_Phosphotase",
    "alkaline_phosphotase": "Alkphos_Alkaline_Phosphotase",
    "alamine_aminotransferase": "Sgpt_Alamine_Aminotransferase",
    "aspartate_aminotransferase": "Sgot_Aspartate_Aminotransferase",
    "albumin_and_globulin_ratio": "A_G_Ratio",
     "alkphos_alkaline_phosphotase": "Alkphos_Alkaline_Phosphotase",
    "alkaline_phosphotase": "Alkphos_Alkaline_Phosphotase",
    "alamine_aminotransferase": "Sgpt_Alamine_Aminotransferase",
    "aspartate_aminotransferase": "Sgot_Aspartate_Aminotransferase",
    "albumin_and_globulin_ratio": "A_G_Ratio",
     "alkphos_alkaline_phosphotase": "Alkphos_Alkaline_Phosphotase",
    "alkaline_phosphotase": "Alkphos_Alkaline_Phosphotase",
    "alamine_aminotransferase": "Sgpt_Alamine_Aminotransferase",
    "aspartate_aminotransferase": "Sgot_Aspartate_Aminotransferase",
    "albumin_and_globulin_ratio": "A_G_Ratio",
     "alkphos_alkaline_phosphotase": "Alkphos_Alkaline_Phosphotase",
    "alkaline_phosphotase": "Alkphos_Alkaline_Phosphotase",
    "alamine_aminotransferase": "Sgpt_Alamine_Aminotransferase",
    "aspartate_aminotransferase": "Sgot_Aspartate_Aminotransferase",
    "albumin_and_globulin_ratio": "A_G_Ratio",
     "alkphos_alkaline_phosphotase": "Alkphos_Alkaline_Phosphotase",
    "alkaline_phosphotase": "Alkphos_Alkaline_Phosphotase",
    "alamine_aminotransferase": "Sgpt_Alamine_Aminotransferase",
    "aspartate_aminotransferase": "Sgot_Aspartate_Aminotransferase",
    "albumin_and_globulin_ratio": "A_G_Ratio",
     "alkphos_alkaline_phosphotase": "Alkphos_Alkaline_Phosphotase",
    "alkaline_phosphotase": "Alkphos_Alkaline_Phosphotase",
    "alamine_aminotransferase": "Sgpt_Alamine_Aminotransferase",
    "aspartate_aminotransferase": "Sgot_Aspartate_Aminotransferase",
    "albumin_and_globulin_ratio": "A_G_Ratio",
     "alkphos_alkaline_phosphotase": "Alkphos_Alkaline_Phosphotase",
    "alkaline_phosphotase": "Alkphos_Alkaline_Phosphotase",
    "alamine_aminotransferase": "Sgpt_Alamine_Aminotransferase",
    "aspartate_aminotransferase": "Sgot_Aspartate_Aminotransferase",
    "albumin_and_globulin_ratio": "A_G_Ratio",
     "alkphos_alkaline_phosphotase": "Alkphos_Alkaline_Phosphotase",
    "alkaline_phosphotase": "Alkphos_Alkaline_Phosphotase",
    "alamine_aminotransferase": "Sgpt_Alamine_Aminotransferase",
    "aspartate_aminotransferase": "Sgot_Aspartate_Aminotransferase",
    "albumin_and_globulin_ratio": "A_G_Ratio",
     "alkphos_alkaline_phosphotase": "Alkphos_Alkaline_Phosphotase",
    "alkaline_phosphotase": "Alkphos_Alkaline_Phosphotase",
    "alamine_aminotransferase": "Sgpt_Alamine_Aminotransferase",
    "aspartate_aminotransferase": "Sgot_Aspartate_Aminotransferase",
    "albumin_and_globulin_ratio": "A_G_Ratio",
     "alkphos_alkaline_phosphotase": "Alkphos_Alkaline_Phosphotase",
    "alkaline_phosphotase": "Alkphos_Alkaline_Phosphotase",
    "alamine_aminotransferase": "Sgpt_Alamine_Aminotransferase",
    "aspartate_aminotransferase": "Sgot_Aspartate_Aminotransferase",
    "albumin_and_globulin_ratio": "A_G_Ratio",
    "sgpt_alamine_aminotransferase": "Sgpt_Alamine_Aminotransferase",
    "sgot_aspartate_aminotransferase": "Sgot_Aspartate_Aminotransferase",
    "total_protiens": "Total_Protiens", "total_proteins": "Total_Protiens",
    "alb_albumin": "ALB_Albumin", "albumin": "ALB_Albumin",
    "a_g_ratio": "A_G_Ratio", "a_g_ratio_albumin_and_globulin_ratio": "A_G_Ratio"
}

def _norm(s):
    s = str(s).strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s

def normalize_input_columns(df):
    out = df.copy()
    rename = {}
    for c in out.columns:
        key = _norm(c)
        if key in ALIASES:
            rename[c] = ALIASES[key]
        elif key in ("result","dataset","selector","target","class"):
            rename[c] = "Result"
    return out.rename(columns=rename)

def _download_kaggle():
    """
    Retrieve the 30,691-row LPD training CSV.
    Do not trust the first CSV returned by KaggleHub: the Kaggle dataset also
    contains a separate test spreadsheet and mirrors may expose small metadata
    CSVs. Every candidate is checked by its parsed row count.
    """
    import glob
    import os
    import zipfile
    from io import BytesIO
    from pathlib import Path
    from urllib.request import urlopen

    expected_rows = 30000
    encoding_options = ("ISO-8859-1", "cp1252", "utf-8-sig", "utf-8")
    expected_name = "liver patient dataset (lpd)_train.csv"

    def parse_candidate(source, label):
        last_error = None
        for encoding in encoding_options:
            try:
                frame = pd.read_csv(source, encoding=encoding)
                if len(frame) >= expected_rows:
                    return frame
                return None
            except UnicodeDecodeError as exc:
                last_error = exc
            except Exception as exc:
                last_error = exc
                break
        return None

    candidates = []
    kaggle_error = None

    # KaggleHub path: inspect all CSVs and CSVs stored inside ZIP archives.
    try:
        import kagglehub
        folder = kagglehub.dataset_download(
            "abhi8923shriv/liver-disease-patient-dataset"
        )
        all_files = glob.glob(os.path.join(folder, "**", "*"), recursive=True)
        csv_files = [
            p for p in all_files
            if os.path.isfile(p) and p.lower().endswith(".csv")
        ]
        # Exact training filename first, but validate every candidate.
        csv_files.sort(
            key=lambda p: (
                expected_name not in os.path.basename(p).lower(),
                "train" not in os.path.basename(p).lower(),
                -os.path.getsize(p)
            )
        )
        for path in csv_files:
            candidates.append(("file", path))

        for path in all_files:
            if os.path.isfile(path) and path.lower().endswith(".zip"):
                try:
                    with zipfile.ZipFile(path) as archive:
                        for member in archive.namelist():
                            if member.lower().endswith(".csv"):
                                candidates.append(("zip", (path, member)))
                except Exception:
                    continue

        for kind, item in candidates:
            try:
                if kind == "file":
                    frame = None
                    for encoding in encoding_options:
                        try:
                            candidate = pd.read_csv(item, encoding=encoding)
                            break
                        except UnicodeDecodeError:
                            candidate = None
                    frame = candidate
                else:
                    archive_path, member = item
                    with zipfile.ZipFile(archive_path) as archive:
                        raw = archive.read(member)
                    frame = None
                    for encoding in encoding_options:
                        try:
                            frame = pd.read_csv(BytesIO(raw), encoding=encoding)
                            break
                        except UnicodeDecodeError:
                            continue
                if frame is not None and len(frame) >= expected_rows:
                    return frame
            except Exception:
                continue
    except Exception as exc:
        kaggle_error = exc

    # Stable public mirror used by the source notebook; its CSV is encoded
    # in ISO-8859-1, which also handles the non-breaking spaces in its headers.
    mirror_url = (
        "https://raw.githubusercontent.com/dasarpai/DAI-Datasets/main/"
        "Liver_Patient/Liver%20Patient%20Dataset%20(LPD)_train.csv"
    )
    try:
        with urlopen(mirror_url, timeout=45) as response:
            raw = response.read()
        for encoding in encoding_options:
            try:
                frame = pd.read_csv(BytesIO(raw), encoding=encoding)
                if len(frame) >= expected_rows:
                    return frame
            except UnicodeDecodeError:
                continue
    except Exception as mirror_error:
        raise RuntimeError(
            "Could not retrieve the full LPD training CSV. "
            f"KaggleHub issue: {kaggle_error or 'no valid CSV with at least 30,000 rows was found'}. "
            f"Public mirror issue: {mirror_error}. "
            "Download 'Liver Patient Dataset (LPD)_train.csv' from Kaggle and upload it in the sidebar."
        ) from mirror_error

    raise RuntimeError(
        "The downloaded file did not contain the full training data "
        "(at least 30,000 rows). The app rejected it rather than training on a small file. "
        "Upload the full 'Liver Patient Dataset (LPD)_train.csv' from Kaggle."
    )


def _encode_target(series):
    # Preserve the convention documented in the uploaded notebook:
    # Result 1 = liver disease; Result 2 = no liver disease.
    if pd.api.types.is_numeric_dtype(series):
        values = set(series.dropna().unique().tolist())
        if values == {0, 1}:
            return series.astype(int)
        if values == {1, 2}:
            return series.map({1: 1, 2: 0}).astype(int)
        if len(values) == 2:
            ordered = sorted(values)
            return series.map({ordered[0]: 0, ordered[1]: 1}).astype(int)
        raise ValueError(f"Target must contain exactly two numeric classes; found {sorted(values)}")
    s = series.astype(str).str.strip().str.lower()
    mapping = {
        "0":0, "0.0":0, "1":1, "1.0":1, "2":0, "2.0":0,
        "disease":1, "liver disease":1, "patient":1, "liver patient":1,
        "yes":1, "true":1, "positive":1,
        "no disease":0, "non-patient":0, "non patient":0,
        "non-liver patient":0, "no":0, "false":0, "negative":0
    }
    mapped = s.map(mapping)
    if mapped.isna().any():
        labels = list(pd.unique(s.dropna()))
        if len(labels) == 2:
            mapped = s.map({labels[0]:0, labels[1]:1})
        else:
            raise ValueError(f"Target cannot be converted to binary classes: {labels}")
    return mapped.astype(int)

def load_dataset(df=None):
    if df is None:
        df = _download_kaggle()
    df = normalize_input_columns(df)
    target = next((c for c in TARGET_CANDIDATES if c in df.columns), None)
    if target is None:
        target = next((c for c in df.columns if _norm(c) == "result"), None)
    if target is None:
        raise ValueError("Target column `Result` was not found. Please upload the LPD CSV with its Result target.")
    # Normalize known original Kaggle headers not covered by generic aliases
    df = df.rename(columns={
        "Alkphos_Alkaline_Phosphotase":"Alkphos_Alkaline_Phosphotase"
    })
    required = EXPECTED_FEATURES
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("Missing required feature columns after header normalization: " + ", ".join(missing) +
                         ". Please use the Liver Patient Dataset CSV from the project.")
    X = df[required].copy()
    y = _encode_target(df[target])
    # Avoid silently accepting a dataset with a single class
    if y.nunique() != 2:
        raise ValueError("The target must contain both classes (0 and 1).")
    for c in NUMERIC_FEATURES:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    X["Gender_of_the_patient"] = X["Gender_of_the_patient"].astype("object")
    return df, X, y, {c:c for c in required}

def _make_preprocessor(X):
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                         ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("numeric", num_pipe, numeric), ("categorical", cat_pipe, categorical)])


class QuantumFeatureMap:
    """Small state-vector simulator for an IQP-style quantum feature map."""
    def __init__(self, n_qubits=4):
        self.n_qubits = n_qubits
        self._bits = np.array(
            [[(i >> q) & 1 for q in range(n_qubits)] for i in range(2 ** n_qubits)],
            dtype=int
        )
        self._signs = 1 - 2 * self._bits

    def state(self, angles):
        x = np.asarray(angles, dtype=float)
        phase = self._signs @ x
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                phase += (np.pi - x[i]) * (np.pi - x[j]) * self._signs[:, i] * self._signs[:, j]
        return np.exp(1j * phase) / np.sqrt(2 ** self.n_qubits)

    def kernel(self, A, B):
        A = np.asarray(A, dtype=float)
        B = np.asarray(B, dtype=float)
        states_a = np.vstack([self.state(row) for row in A])
        states_b = np.vstack([self.state(row) for row in B])
        overlaps = states_a.conj() @ states_b.T
        return np.abs(overlaps) ** 2


class QuantumKernelSVM:
    """SVM trained with a quantum-circuit statevector kernel."""
    def __init__(self, n_qubits=4, C=1.0):
        self.n_qubits = n_qubits
        self.C = C
        self.preprocessor = _make_preprocessor
        self.fitted_preprocessor = None
        self.pca = None
        self.angle_scaler = None
        self.feature_map = QuantumFeatureMap(n_qubits)
        self.classifier = SVC(C=C, kernel="precomputed", probability=True,
                              class_weight="balanced", random_state=RANDOM_STATE)

    def _transform_fit(self, X):
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import MinMaxScaler
        self.fitted_preprocessor = _make_preprocessor(X)
        transformed = self.fitted_preprocessor.fit_transform(X)
        self.pca = PCA(n_components=self.n_qubits, random_state=RANDOM_STATE)
        reduced = self.pca.fit_transform(transformed)
        self.angle_scaler = MinMaxScaler(feature_range=(0.0, np.pi), clip=True)
        return self.angle_scaler.fit_transform(reduced)

    def _transform(self, X):
        transformed = self.fitted_preprocessor.transform(X)
        reduced = self.pca.transform(transformed)
        return self.angle_scaler.transform(reduced)

    def fit(self, X, y):
        self.X_train_angles = self._transform_fit(X)
        K_train = self.feature_map.kernel(self.X_train_angles, self.X_train_angles)
        self.classifier.fit(K_train, y)
        self.classes_ = self.classifier.classes_
        return self

    def predict_proba(self, X):
        X_angles = self._transform(X)
        K_test = self.feature_map.kernel(X_angles, self.X_train_angles)
        return self.classifier.predict_proba(K_test)

    def decision_function(self, X):
        K_test = self.feature_map.kernel(self._transform(X), self.X_train_angles)
        return self.classifier.decision_function(K_test)

    def predict(self, X):
        return self.classifier.predict(
            self.feature_map.kernel(self._transform(X), self.X_train_angles)
        )


def _apply_single_qubit(state, matrix, qubit, n_qubits):
    tensor = state.reshape([2] * n_qubits)
    moved = np.moveaxis(tensor, qubit, 0)
    transformed = np.tensordot(matrix, moved, axes=(1, 0))
    return np.moveaxis(transformed, 0, qubit).reshape(-1)


def _ry(theta):
    return np.array([
        [np.cos(theta / 2), -np.sin(theta / 2)],
        [np.sin(theta / 2),  np.cos(theta / 2)]
    ], dtype=complex)


def _apply_cnot(state, control, target, n_qubits):
    result = state.copy()
    for index in range(2 ** n_qubits):
        if (index >> control) & 1 and not ((index >> target) & 1):
            partner = index | (1 << target)
            result[index], result[partner] = state[partner], state[index]
    return result


class VariationalQuantumClassifier:
    """Variational circuit classifier optimized on a statevector simulator."""
    def __init__(self, n_qubits=4, layers=2):
        self.n_qubits = n_qubits
        self.layers = layers
        self.n_params = n_qubits * layers

    def _expectation(self, x, params):
        n = self.n_qubits
        state = np.zeros(2 ** n, dtype=complex)
        state[0] = 1.0
        # Angle encoding
        for q in range(n):
            state = _apply_single_qubit(state, _ry(float(x[q])), q, n)
        # Trainable variational layers with entanglement
        theta = np.asarray(params).reshape(self.layers, n)
        for layer in range(self.layers):
            for q in range(n):
                state = _apply_single_qubit(state, _ry(float(theta[layer, q])), q, n)
            for q in range(n - 1):
                state = _apply_cnot(state, q, q + 1, n)
        probabilities = np.abs(state) ** 2
        z_values = 1 - 2 * np.array([(i >> 0) & 1 for i in range(2 ** n)])
        return float(np.dot(probabilities, z_values))

    def fit(self, X, y):
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import MinMaxScaler, StandardScaler
        from scipy.optimize import minimize
        self.preprocessor = _make_preprocessor(X)
        transformed = self.preprocessor.fit_transform(X)
        self.pca = PCA(n_components=self.n_qubits, random_state=RANDOM_STATE)
        reduced = self.pca.fit_transform(transformed)
        self.scaler = MinMaxScaler(feature_range=(0.0, np.pi), clip=True)
        self.X_train = self.scaler.fit_transform(reduced)
        y_arr = np.asarray(y, dtype=int)
        initial = np.full(self.n_params, 0.15, dtype=float)

        def objective(params):
            expectations = np.array([self._expectation(row, params) for row in self.X_train])
            probabilities = np.clip((1.0 - expectations) / 2.0, 1e-7, 1 - 1e-7)
            loss = -np.mean(y_arr * np.log(probabilities) + (1-y_arr) * np.log(1-probabilities))
            return loss + 1e-4 * np.sum(params ** 2)

        optimized = minimize(objective, initial, method="L-BFGS-B",
                             options={"maxiter": 60, "ftol": 1e-7})
        self.params_ = optimized.x
        self.classes_ = np.array([0, 1])
        return self

    def _transform(self, X):
        return self.scaler.transform(self.pca.transform(self.preprocessor.transform(X)))

    def predict_proba(self, X):
        probabilities = []
        for row in self._transform(X):
            expectation = self._expectation(row, self.params_)
            probabilities.append(np.clip((1.0 - expectation) / 2.0, 1e-7, 1 - 1e-7))
        p1 = np.asarray(probabilities)
        return np.column_stack([1-p1, p1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class QuantumClassicalHybrid:
    """Probability ensemble of full-data classical learners and a quantum-kernel SVM."""
    def __init__(self, lr, rf, qsvm, weights=(1, 2, 2)):
        self.lr = lr
        self.rf = rf
        self.qsvm = qsvm
        self.weights = np.asarray(weights, dtype=float)
        self.classes_ = np.array([0, 1])
        self.quantum_training_size = 0

    def fit(self, X, y):
        # Train classical learners on every available training record.
        self.lr.fit(X, y)
        self.rf.fit(X, y)

        # Quantum-kernel construction is quadratic; use a reproducible,
        # stratified subset from the training partition only.
        q_n = min(800, len(X))
        if len(X) > q_n:
            X_q, _, y_q, _ = train_test_split(
                X, y, train_size=q_n, stratify=y, random_state=RANDOM_STATE
            )
        else:
            X_q, y_q = X, y
        self.qsvm.fit(X_q, y_q)
        self.quantum_training_size = len(X_q)
        return self

    def predict_proba(self, X):
        probs = np.stack([
            self.lr.predict_proba(X)[:, 1],
            self.rf.predict_proba(X)[:, 1],
            self.qsvm.predict_proba(X)[:, 1]
        ])
        p1 = np.average(probs, axis=0, weights=self.weights)
        return np.column_stack([1-p1, p1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def train_models(X, y):
    """Train and compare only the three selected models on the full LPD dataset."""
    X_train_full, X_test_full, y_train_full, y_test_full = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    # Evaluate every model on the complete held-out test partition.
    X_test, y_test = X_test_full, y_test_full

    pre = _make_preprocessor(X_train_full)
    gradient_boosting = Pipeline([
        ("prep", clone(pre)),
        ("model", GradientBoostingClassifier(
            n_estimators=180, learning_rate=0.05, max_depth=3,
            min_samples_leaf=10, subsample=0.85, random_state=RANDOM_STATE
        ))
    ])

    q_train_n = min(800, len(X_train_full))
    if len(X_train_full) > q_train_n:
        X_qtrain, _, y_qtrain, _ = train_test_split(
            X_train_full, y_train_full, train_size=q_train_n,
            stratify=y_train_full, random_state=RANDOM_STATE
        )
    else:
        X_qtrain, y_qtrain = X_train_full, y_train_full

    qsvm = QuantumKernelSVM(n_qubits=4, C=1.0)

    lr = Pipeline([
        ("prep", clone(pre)),
        ("model", LogisticRegression(max_iter=2000, class_weight="balanced"))
    ])
    rf = Pipeline([
        ("prep", clone(pre)),
        ("model", RandomForestClassifier(
            n_estimators=250, min_samples_leaf=2,
            class_weight="balanced_subsample", random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ])
    quantum_hybrid = QuantumClassicalHybrid(
        clone(lr), clone(rf), QuantumKernelSVM(n_qubits=4, C=1.0)
    )

    models = {
        "Gradient Boosting": (gradient_boosting, X_train_full, y_train_full),
        "Quantum Kernel SVM (QSVM)": (qsvm, X_qtrain, y_qtrain),
        "Quantum-Classical Hybrid Ensemble": (
            quantum_hybrid, X_train_full, y_train_full
        )
    }

    metrics, confusions, reports, fitted = [], {}, {}, {}
    training_sizes = {}
    for name, (model, X_fit, y_fit) in models.items():
        model.fit(X_fit, y_fit)
        pred = model.predict(X_test)
        try:
            if hasattr(model, "decision_function"):
                auc_score = model.decision_function(X_test)
            else:
                auc_score = model.predict_proba(X_test)[:, 1]
            auc = roc_auc_score(y_test, auc_score)
        except Exception:
            auc = np.nan

        metrics.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1": f1_score(y_test, pred, zero_division=0),
            "ROC-AUC": auc
        })
        confusions[name] = confusion_matrix(y_test, pred, labels=[0, 1])
        reports[name] = classification_report(
            y_test, pred, target_names=["Non-patient", "Patient"],
            zero_division=0
        )
        fitted[name] = model
        training_sizes[name] = len(X_fit)

    metric_df = pd.DataFrame(metrics).set_index("Model")
    metric_df = metric_df.sort_values("F1", ascending=False)
    return {
        "models": fitted, "metrics": metric_df, "confusion": confusions,
        "reports": reports, "X_test": X_test, "y_test": y_test,
        "training_sizes": training_sizes,
        "evaluation_size": len(X_test),
        "full_training_size": len(X_train_full),
        "quantum_training_size": len(X_qtrain)
    }

def predict_one(model, values, feature_map=None):
    row = pd.DataFrame([values])
    row = normalize_input_columns(row)
    # Map form's readable names to canonical training headers
    manual = {
        "Age of the patient":"Age_of_the_patient",
        "Gender of the patient":"Gender_of_the_patient",
        "Alkphos Alkaline Phosphotase":"Alkphos_Alkaline_Phosphotase",
        "Sgpt Alamine Aminotransferase":"Sgpt_Alamine_Aminotransferase",
        "Sgot Aspartate Aminotransferase":"Sgot_Aspartate_Aminotransferase",
        "Total Protiens":"Total_Protiens",
        "ALB Albumin":"ALB_Albumin",
        "A/G Ratio":"A_G_Ratio"
    }
    row = row.rename(columns=manual)
    row = row[EXPECTED_FEATURES]
    label = int(model.predict(row)[0])
    probability = None
    if hasattr(model, "predict_proba"):
        probability = float(model.predict_proba(row)[0,1])
    return label, probability
