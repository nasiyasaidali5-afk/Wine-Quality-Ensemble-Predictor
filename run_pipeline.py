import json
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

def train_and_save_model():
    print("Loading Wine dataset...")
    wine = load_wine()
    X = pd.DataFrame(wine.data, columns=wine.feature_names)
    y = pd.Series(wine.target)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("Training Random Forest...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train_scaled, y_train)

    rf_preds = rf_model.predict(X_test_scaled)
    rf_acc = accuracy_score(y_test, rf_preds)
    print(f"Random Forest Accuracy: {rf_acc:.4f}")

    print("Training Decision Tree for comparison...")
    dt_model = DecisionTreeClassifier(random_state=42)
    dt_model.fit(X_train_scaled, y_train)
    dt_acc = accuracy_score(y_test, dt_model.predict(X_test_scaled))
    print(f"Decision Tree Accuracy: {dt_acc:.4f}")

    print("Training SVM for comparison...")
    svm_model = SVC(random_state=42)
    svm_model.fit(X_train_scaled, y_train)
    svm_acc = accuracy_score(y_test, svm_model.predict(X_test_scaled))
    print(f"SVM Accuracy: {svm_acc:.4f}")

    print("Saving model to rf_model.joblib...")
    # Create a dictionary containing the model, scaler, and target names to use in the frontend
    model_data = {
        'model': rf_model,
        'scaler': scaler,
        'feature_names': wine.feature_names,
        'target_names': wine.target_names
    }
    joblib.dump(model_data, 'rf_model.joblib')
    print("Model saved successfully.")

def create_notebook():
    notebook = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Ensemble Learning Techniques\n",
                    "This notebook demonstrates the implementation of the Random Forest algorithm, which is an Ensemble Learning technique based on Bagging.\n",
                    "\n",
                    "## Tasks:\n",
                    "- Load and preprocess a dataset (Wine Quality)\n",
                    "- Train a Random Forest model\n",
                    "- Evaluate its performance\n",
                    "- Compare it with other algorithms (Decision Tree, SVM)\n",
                    "- Save the trained model for deployment"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import pandas as pd\n",
                    "import numpy as np\n",
                    "from sklearn.datasets import load_wine\n",
                    "from sklearn.model_selection import train_test_split\n",
                    "from sklearn.preprocessing import StandardScaler\n",
                    "from sklearn.ensemble import RandomForestClassifier\n",
                    "from sklearn.tree import DecisionTreeClassifier\n",
                    "from sklearn.svm import SVC\n",
                    "from sklearn.metrics import accuracy_score, classification_report, confusion_matrix\n",
                    "import joblib"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 1. Load and Preprocess Data"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Load the wine dataset\n",
                    "wine = load_wine()\n",
                    "X = pd.DataFrame(wine.data, columns=wine.feature_names)\n",
                    "y = pd.Series(wine.target)\n",
                    "\n",
                    "# Split the data into training and testing sets\n",
                    "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)\n",
                    "\n",
                    "# Scale the features\n",
                    "scaler = StandardScaler()\n",
                    "X_train_scaled = scaler.fit_transform(X_train)\n",
                    "X_test_scaled = scaler.transform(X_test)\n",
                    "\n",
                    "print(f\"Training data shape: {X_train_scaled.shape}\")\n",
                    "print(f\"Testing data shape: {X_test_scaled.shape}\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 2. Train and Evaluate Random Forest Model"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Initialize and train the model\n",
                    "rf_model = RandomForestClassifier(n_estimators=100, random_state=42)\n",
                    "rf_model.fit(X_train_scaled, y_train)\n",
                    "\n",
                    "# Predict on the test set\n",
                    "rf_preds = rf_model.predict(X_test_scaled)\n",
                    "\n",
                    "# Evaluate\n",
                    "rf_acc = accuracy_score(y_test, rf_preds)\n",
                    "print(f\"Random Forest Accuracy: {rf_acc:.4f}\\n\")\n",
                    "print(\"Classification Report:\\n\", classification_report(y_test, rf_preds))"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 3. Compare with Other Algorithms"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Decision Tree\n",
                    "dt_model = DecisionTreeClassifier(random_state=42)\n",
                    "dt_model.fit(X_train_scaled, y_train)\n",
                    "dt_preds = dt_model.predict(X_test_scaled)\n",
                    "dt_acc = accuracy_score(y_test, dt_preds)\n",
                    "print(f\"Decision Tree Accuracy: {dt_acc:.4f}\")\n",
                    "\n",
                    "# Support Vector Machine\n",
                    "svm_model = SVC(random_state=42)\n",
                    "svm_model.fit(X_train_scaled, y_train)\n",
                    "svm_preds = svm_model.predict(X_test_scaled)\n",
                    "svm_acc = accuracy_score(y_test, svm_preds)\n",
                    "print(f\"SVM Accuracy: {svm_acc:.4f}\")\n",
                    "\n",
                    "print(\"\\n--- Comparison ---\")\n",
                    "print(f\"Random Forest clearly shows robust performance (Acc: {rf_acc:.2f}) compared to Decision Tree ({dt_acc:.2f}) and SVM ({svm_acc:.2f}).\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 4. Save the Model for Deployment"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "model_data = {\n",
                    "    'model': rf_model,\n",
                    "    'scaler': scaler,\n",
                    "    'feature_names': wine.feature_names,\n",
                    "    'target_names': wine.target_names\n",
                    "}\n",
                    "joblib.dump(model_data, 'rf_model.joblib')\n",
                    "print(\"Model and scaler saved to 'rf_model.joblib'\")"
                ]
            }
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {
                    "name": "ipython",
                    "version": 3
                },
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.8.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }

    with open('Ensemble_Learning_Techniques.ipynb', 'w') as f:
        json.dump(notebook, f, indent=2)
    print("Generated Ensemble_Learning_Techniques.ipynb")

if __name__ == "__main__":
    train_and_save_model()
    create_notebook()
