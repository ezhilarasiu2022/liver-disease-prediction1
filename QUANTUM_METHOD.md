# Quantum implementation

## Quantum Kernel SVM (QSVM)
Four clinical-data components are selected after preprocessing and PCA, scaled to circuit angles, and encoded with a four-qubit IQP-style feature map. A state-vector simulator computes the fidelity kernel:

K(x, y) = |<phi(x) | phi(y)>|^2

An SVM with a precomputed kernel performs classification.

## Quantum-Classical Hybrid Ensemble
The ensemble combines Logistic Regression and Random Forest trained on the full training partition with a QSVM trained on a reproducible, stratified subset of up to 800 records. The positive-class probabilities are combined using fixed weights.

## Selected classical benchmark
Gradient Boosting is trained on the complete training partition and compared with both quantum approaches.

## Evaluation design
All three models share a stratified 80:20 train-test split and the complete held-out test partition. The QSVM uses fewer training records because kernel construction scales quadratically. Training sample sizes are displayed in the application and must be disclosed in reports.

The circuits run in a local state-vector simulator. This is quantum-circuit simulation on a classical CPU, not execution on a physical quantum processor.
