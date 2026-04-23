# ============================================================
# PROJECT 2: Data Classification Using AI
# DecodeLabs Industrial Training | Batch 2026
# Algorithm: K-Nearest Neighbors (KNN)
# Dataset: Iris Benchmark (150 samples, 3 classes, 4 features)
# ============================================================

# ── IMPORTS ──────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (confusion_matrix, f1_score,
                             classification_report)

# ── STEP 1: LOAD & UNDERSTAND THE DATASET ────────────────────
print("=" * 55)
print("  STEP 1: LOADING DATASET")
print("=" * 55)

iris = load_iris()

# Convert to DataFrame for easy exploration
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = iris.target_names[iris.target]

print("\nFirst 5 rows of dataset:")
print(df.head())

print(f"\nDataset Shape   : {df.shape}  (rows x columns)")
print(f"Total Samples   : {len(df)}")
print(f"Total Features  : {len(iris.feature_names)}")
print(f"Total Classes   : {len(iris.target_names)}")

print("\nFeature Names:")
for i, name in enumerate(iris.feature_names):
    print(f"  Feature {i+1}: {name}")

print("\nClass Distribution:")
print(df['species'].value_counts())

print("\nBasic Statistics:")
print(df.describe())

# ── STEP 2: PREPARE FEATURES & LABELS ────────────────────────
print("\n" + "=" * 55)
print("  STEP 2: PREPARING DATA")
print("=" * 55)

X = iris.data    # Features (sepal/petal length & width)
y = iris.target  # Labels (0=setosa, 1=versicolor, 2=virginica)

print(f"\nFeatures (X) shape : {X.shape}")
print(f"Labels   (y) shape : {y.shape}")

# ── STEP 3: FEATURE SCALING ───────────────────────────────────
print("\n" + "=" * 55)
print("  STEP 3: FEATURE SCALING (StandardScaler)")
print("=" * 55)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\nBefore Scaling (first 3 rows):")
print(X[:3])
print("\nAfter Scaling  (first 3 rows):")
print(X_scaled[:3].round(4))
print("\nScaling done → Mean = 0, Variance = 1")

# ── STEP 4: TRAIN / TEST SPLIT ────────────────────────────────
print("\n" + "=" * 55)
print("  STEP 4: TRAIN / TEST SPLIT  (80% / 20%)")
print("=" * 55)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y,
    test_size=0.2,      # 20% for testing
    shuffle=True,       # randomize to remove order bias
    random_state=42     # fixed seed for reproducibility
)

print(f"\nTotal Samples    : {len(X_scaled)}")
print(f"Training Samples : {len(X_train)}  (80%)")
print(f"Testing Samples  : {len(X_test)}   (20%)")

# ── STEP 5: FIND OPTIMAL K (ELBOW METHOD) ────────────────────
print("\n" + "=" * 55)
print("  STEP 5: FINDING OPTIMAL K VALUE")
print("=" * 55)

error_rates = []
k_range = range(1, 20)

for k in k_range:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    preds = knn.predict(X_test)
    error_rates.append(np.mean(preds != y_test))

# Find the best K
best_k = error_rates.index(min(error_rates)) + 1
print(f"\nBest K found     : {best_k}")
print(f"Lowest Error Rate: {min(error_rates):.4f}")

# Plot Elbow Graph
plt.figure(figsize=(10, 5))
plt.plot(k_range, error_rates, marker='o',
         color='navy', linewidth=2, markersize=8)
plt.axvline(x=best_k, color='red', linestyle='--',
            label=f'Best K = {best_k}')
plt.title('Error Rate vs K Value — Elbow Method', fontsize=14)
plt.xlabel('K Value')
plt.ylabel('Error Rate')
plt.xticks(k_range)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('optimal_k.png', dpi=150)
plt.show()
print("Chart saved → optimal_k.png")

# ── STEP 6: TRAIN THE FINAL KNN MODEL ────────────────────────
print("\n" + "=" * 55)
print(f"  STEP 6: TRAINING KNN MODEL  (K = {best_k})")
print("=" * 55)

model = KNeighborsClassifier(n_neighbors=best_k)
model.fit(X_train, y_train)        # FIT   → memorize the map
predictions = model.predict(X_test) # PREDICT → apply logic

print(f"\nModel trained successfully with K = {best_k}")
print(f"\nSample Predictions vs Actual:")
print(f"  Predicted : {list(iris.target_names[predictions[:10]])}")
print(f"  Actual    : {list(iris.target_names[y_test[:10]])}")

# ── STEP 7: CONFUSION MATRIX ──────────────────────────────────
print("\n" + "=" * 55)
print("  STEP 7: CONFUSION MATRIX")
print("=" * 55)

cm = confusion_matrix(y_test, predictions)

print("\nConfusion Matrix (raw):")
print(cm)

plt.figure(figsize=(8, 6))
sns.heatmap(cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=iris.target_names,
            yticklabels=iris.target_names,
            linewidths=0.5)
plt.title('Confusion Matrix — KNN Iris Classifier', fontsize=14)
plt.ylabel('Actual Label',    fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
plt.show()
print("Chart saved → confusion_matrix.png")

# ── STEP 8: F1 SCORE & FINAL RESULTS ─────────────────────────
print("\n" + "=" * 55)
print("  STEP 8: FINAL RESULTS")
print("=" * 55)

accuracy = np.mean(predictions == y_test) * 100
f1       = f1_score(y_test, predictions, average='weighted')

print(f"\nAccuracy  : {accuracy:.2f}%")
print(f"F1 Score  : {f1:.4f}")

print("\nDetailed Classification Report:")
print(classification_report(
    y_test, predictions,
    target_names=iris.target_names
))

# ── STEP 9: TEST WITH CUSTOM INPUT ───────────────────────────
print("=" * 55)
print("  STEP 9: PREDICT A CUSTOM FLOWER")
print("=" * 55)

# Example: enter your own measurements to predict species
# Format: [sepal_length, sepal_width, petal_length, petal_width]
custom_flower = np.array([[5.1, 3.5, 1.4, 0.2]])   # change values here
custom_scaled = scaler.transform(custom_flower)
custom_pred   = model.predict(custom_scaled)

print(f"\nCustom Input    : {custom_flower[0]}")
print(f"  sepal_length  : {custom_flower[0][0]} cm")
print(f"  sepal_width   : {custom_flower[0][1]} cm")
print(f"  petal_length  : {custom_flower[0][2]} cm")
print(f"  petal_width   : {custom_flower[0][3]} cm")
print(f"\nPredicted Species → {iris.target_names[custom_pred[0]].upper()}")

# ── DONE ──────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("  PROJECT 2 COMPLETE ✓")
print("  Files saved:")
print("    → optimal_k.png")
print("    → confusion_matrix.png")
print("=" * 55)