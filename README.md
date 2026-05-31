# Iris Flower Classification with K‑Nearest Neighbors

## Project Overview
This is my first complete machine learning project. It uses the classic Iris dataset to classify flowers into three species (Setosa, Versicolor, Virginica) based on four measurements: sepal length, sepal width, petal length, petal width.

**Goal:** Demonstrate the end‑to‑end scikit‑learn workflow:
- Load and explore data
- Train/test split
- Feature scaling
- Train a KNN classifier
- Evaluate accuracy
- Save the model for future use

## Dataset
- **Source:** Built into `sklearn.datasets.load_iris`
- **Samples:** 150
- **Features:** 4 (numeric)
- **Classes:** 3 (balanced)

## Results
- **Model:** K‑Nearest Neighbors (k=3)
- **Accuracy on test set:** 100%
- **Note:** 100% is possible on this simple dataset – real‑world data will be lower.

## How to Run

### 1. Clone this repository
```bash
git clone https://github.com/YOUR_USERNAME/iris-classification.git
cd iris-classification