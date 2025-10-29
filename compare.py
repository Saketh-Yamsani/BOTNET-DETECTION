import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, roc_curve, auc,
    precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

# Load dataset
df = pd.read_csv('selected_features.csv')

# Set target column
target_column = 'Label'
if target_column not in df.columns:
    raise ValueError(f"Column '{target_column}' not found in dataset.")

X = df.drop(target_column, axis=1)
y = df[target_column]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Define models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "Naive Bayes": GaussianNB(),
    "SVM": SVC(probability=True)
}

# Train and evaluate models
results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)

    results[name] = {
        'model': model,
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1_score': f1,
        'fpr': fpr,
        'tpr': tpr,
        'roc_auc': roc_auc,
        'y_pred': y_pred
    }

# ROC Curve
plt.figure(figsize=(8,6))
for name, res in results.items():
    plt.plot(res['fpr'], res['tpr'], label=f"{name} (AUC = {res['roc_auc']:.4f})")
plt.plot([0,1], [0,1], 'k--')
plt.title("ROC Curve Comparison")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.grid()
plt.show()

# Zoomed-in ROC Curve
plt.figure(figsize=(8,6))
for name, res in results.items():
    plt.plot(res['fpr'], res['tpr'], label=f"{name} (AUC = {res['roc_auc']:.4f})")
plt.plot([0,1], [0,1], 'k--')
plt.xlim([0, 0.1])
plt.ylim([0.9, 1.01])
plt.title("ROC Curve (Zoomed In)")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.grid()
plt.show()

# Accuracy vs AUC Bar Plot (Improved: Text inside bars)
names = list(results.keys())
accuracies = [results[n]['accuracy'] for n in names]
aucs = [results[n]['roc_auc'] for n in names]

x = range(len(names))
bar_width = 0.35

plt.figure(figsize=(10,6))
bars1 = plt.bar([i - bar_width/2 for i in x], accuracies, bar_width, label='Accuracy', color='skyblue')
bars2 = plt.bar([i + bar_width/2 for i in x], aucs, bar_width, label='AUC', color='orange')

plt.xticks(x, names, rotation=20)
plt.ylabel("Score")
plt.title("Accuracy vs AUC Comparison")
plt.legend()

# Add text inside bars (centered and readable)
for bar in bars1:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, height - 0.002, f'{height:.4f}', ha='center', va='top', color='black', fontsize=9)

for bar in bars2:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, height - 0.002, f'{height:.4f}', ha='center', va='top', color='black', fontsize=9)

plt.ylim(0.95, 1.005)
plt.tight_layout()
plt.show()

# Detailed metrics, confusion matrices, and plots for each model
for name, res in results.items():
    print(f"\n===== {name} =====")
    print("Classification Report:")
    print(classification_report(y_test, res['y_pred']))

    # Confusion Matrix
    cm = confusion_matrix(y_test, res['y_pred'])
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title(f'Confusion Matrix - {name}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.show()

    # Metric Bar Chart (All text inside bars)
    labels = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
    metrics = [res['accuracy'], res['precision'], res['recall'], res['f1_score']]
    colors = ['skyblue', 'orange', 'green', 'red']

    plt.figure(figsize=(6,4))
    bars = plt.bar(labels, metrics, color=colors)
    plt.ylim(0, 1)
    plt.title(f'Metrics for {name}')
    plt.ylabel('Score')

    # Put values inside bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, height/2, f'{height:.4f}', ha='center', va='center', color='black', fontsize=10)

    plt.tight_layout()
    plt.show()

# Print Accuracy of all models
print("\nModel Accuracies:")
for name in results:
    print(f"{name}: Accuracy = {results[name]['accuracy']:.4f}")

# Print best model by Accuracy
best_model = max(results.items(), key=lambda x: x[1]['accuracy'])
print(f"\n✅ Best model by accuracy: {best_model[0]} with accuracy = {best_model[1]['accuracy']:.4f}")
