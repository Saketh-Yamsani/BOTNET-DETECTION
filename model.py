import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib  # Import joblib for model saving
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load dataset
df1 = pd.read_csv(r"C:\Users\5sake\Downloads\UNSW_NB15.csv")

# Exclude non-numeric columns before correlation computation
numeric_df = df1.select_dtypes(include=[np.number])

# Compute correlation matrix
method = "pearson"
corr_mat = numeric_df.corr(method=method)

# Plot heatmap
plt.figure(figsize=(12,12)) 
sns.heatmap(corr_mat, square=True)
plt.show()

# Identify highly correlated features
limit = 0.9
columns = corr_mat.columns
for i in range(corr_mat.shape[0]):
    for j in range(i+1, corr_mat.shape[0]):
        if corr_mat.iloc[i, j] >= limit:
            print(f"{columns[i]:20s} {columns[j]:20s} {corr_mat.iloc[i, j]}")

# Select upper triangle of correlation matrix
upper = corr_mat.where(np.triu(np.ones(corr_mat.shape), k=1).astype(bool))

# Find features with correlation > 0.95
to_drop = [column for column in upper.columns if any(upper[column] > 0.95)]
print("Features to drop:", to_drop)

# Drop identified highly correlated features
df1.drop(columns=to_drop, inplace=True)

# Feature Engineering: Creating new column
df1['network_bytes'] = df1['sbytes'] + df1['dbytes']

# Drop non-useful columns
df1.drop(columns=['attack_cat', 'dstip', 'srcip', 'dsport'], inplace=True)

# Splitting into features (X) and target (y)
X = df1.drop(columns=['Label'])
y = df1['Label']

# Identify categorical and numerical columns
cat_cols = ['proto', 'service', 'state']
num_cols = list(set(X.columns) - set(cat_cols))

# Standardize numerical columns
scaler = StandardScaler()
X[num_cols] = scaler.fit_transform(X[num_cols])

# One-Hot Encode categorical columns
encoders = {col: OneHotEncoder() for col in cat_cols}

for col, encoder in encoders.items():
    transformed = encoder.fit_transform(X[col].values.reshape(-1,1))
    encoded_df = pd.DataFrame(transformed.toarray(), columns=[f"{col}_{cat}" for cat in encoder.categories_[0]])
    X = pd.concat([X.drop(columns=[col]), encoded_df], axis=1)

# Feature Selection using Mutual Information
K = 50  # Number of features to select
selector = SelectKBest(mutual_info_classif, k=K)
X_selected = selector.fit_transform(X, y)

# Get selected feature names
selected_columns = X.columns[selector.get_support()]
print("Top Selected Features:", selected_columns)

# Create a new DataFrame with selected features and target variable
df_selected = pd.DataFrame(X_selected, columns=selected_columns)
df_selected['Label'] = y.values  # Ensure alignment of target variable

# Save the dataset with selected features and target variable
df_selected.to_csv("selected_features.csv", index=False)
print("Feature-selected dataset with target variable saved as 'selected_features.csv'")

# ------------------------------------
# Train Random Forest Model
# ------------------------------------

# Load selected feature dataset
df_selected = pd.read_csv("selected_features.csv")

# Split into train and test sets (80-20 split)
X = df_selected.drop(columns=['Label'])
y = df_selected['Label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# ------------------- Random Forest Classifier -------------------
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

# Evaluate Random Forest
accuracy_rf = accuracy_score(y_test, y_pred_rf)
print(f"\nRandom Forest Accuracy: {accuracy_rf:.4f}")
print("\nRandom Forest Classification Report:\n", classification_report(y_test, y_pred_rf))

# Confusion Matrix
plt.figure(figsize=(6, 4))
sns.heatmap(confusion_matrix(y_test, y_pred_rf), annot=True, fmt='d', cmap="Greens", xticklabels=['Normal', 'Attack'], yticklabels=['Normal', 'Attack'])
plt.title("Random Forest Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ------------------- Hyperparameter Tuning for Random Forest -------------------
param_grid_rf = {'n_estimators': [50, 100, 200], 'max_depth': [10, 20, None]}
grid_search_rf = GridSearchCV(RandomForestClassifier(), param_grid_rf, cv=5)
grid_search_rf.fit(X_train, y_train)

print("\nBest Random Forest Parameters:", grid_search_rf.best_params_)
print(f"Best Random Forest Accuracy: {grid_search_rf.best_score_:.4f}")

# Train final model with best hyperparameters
best_rf = RandomForestClassifier(**grid_search_rf.best_params_, random_state=42)
best_rf.fit(X_train, y_train)

# Save the trained model
# Save the columns used during training
joblib.dump(X_train.columns, "random_forest_columns.pkl")

joblib.dump(best_rf, "random_forest_model.pkl")
print("Trained Random Forest model saved as 'random_forest_model.pkl'")

y_test_pred = best_rf.predict(X_test)
print("\nPredicted Labels:\n", y_test_pred)
print("\nActual Labels:\n", y_test.values)
comparison_df = pd.DataFrame({'Actual': y_test.values, 'Predicted': y_test_pred})
print("\nComparison of Actual vs Predicted:\n", comparison_df.head(20))
