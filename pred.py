import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.model_selection import train_test_split
import joblib

# Generate random synthetic data
num_test_samples = 5
synthetic_data = {
    "srcip": np.random.choice(["175.45.176.3", "175.45.176.1", "149.171.126.14"], num_test_samples),
    "sport": np.random.randint(10000, 50000, num_test_samples),
    "dstip": np.random.choice(["149.171.126.14", "149.171.126.18", "149.171.126.16"], num_test_samples),
    "dsport": np.random.randint(1, 65535, num_test_samples),
    "proto": np.random.choice(["tcp", "udp", "icmp"], num_test_samples),
    "state": np.random.choice(["FIN", "CON", "INT"], num_test_samples),
    "dur": np.random.uniform(0, 100, num_test_samples),
    "sbytes": np.random.randint(0, 50000, num_test_samples),
    "dbytes": np.random.randint(0, 50000, num_test_samples),
    "sttl": np.random.randint(1, 255, num_test_samples),
    "dttl": np.random.randint(1, 255, num_test_samples),
    "sloss": np.random.randint(0, 10, num_test_samples),
    "dloss": np.random.randint(0, 10, num_test_samples),
    "service": np.random.choice(["http", "ftp", "-", "dns"], num_test_samples),
    "sload": np.random.uniform(0, 1e6, num_test_samples),
    "dload": np.random.uniform(0, 1e6, num_test_samples),
    "spkts": np.random.randint(1, 1000, num_test_samples),
    "dpkts": np.random.randint(1, 1000, num_test_samples),
    "swin": np.random.randint(0, 1000, num_test_samples),
    "dwin": np.random.randint(0, 1000, num_test_samples),
    "stcpb": np.random.randint(0, 2, num_test_samples),
    "dtcpb": np.random.randint(0, 2, num_test_samples),
    "smeansz": np.random.randint(0, 500, num_test_samples),
    "dmeansz": np.random.randint(0, 500, num_test_samples),
    "trans_depth": np.random.randint(0, 5, num_test_samples),
    "res_bdy_len": np.random.randint(0, 500, num_test_samples),
    "sjit": np.random.uniform(0, 1, num_test_samples),
    "djit": np.random.uniform(0, 1, num_test_samples),
    "Stime": np.random.randint(0, 10000, num_test_samples),
    "Ltime": np.random.randint(0, 10000, num_test_samples),
    "Sintpkt": np.random.uniform(0, 10, num_test_samples),
    "Dintpkt": np.random.uniform(0, 10, num_test_samples),
    "tcprtt": np.random.uniform(0, 1, num_test_samples),
    "synack": np.random.uniform(0, 1, num_test_samples),
    "ackdat": np.random.uniform(0, 1, num_test_samples),
    "is_sm_ips_ports": np.random.randint(0, 2, num_test_samples),
    "ct_state_ttl": np.random.randint(0, 100, num_test_samples),
    "ct_flw_http_mthd": np.random.randint(0, 10, num_test_samples),
    "is_ftp_login": np.random.randint(0, 2, num_test_samples),
    "ct_ftp_cmd": np.random.randint(0, 5, num_test_samples),
    "ct_srv_src": np.random.randint(0, 100, num_test_samples),
    "ct_srv_dst": np.random.randint(0, 100, num_test_samples),
    "ct_dst_ltm": np.random.randint(0, 100, num_test_samples),
    "ct_src_ltm": np.random.randint(0, 100, num_test_samples),
    "ct_src_dport_ltm": np.random.randint(0, 100, num_test_samples),
    "ct_dst_sport_ltm": np.random.randint(0, 100, num_test_samples),
    "ct_dst_src_ltm": np.random.randint(0, 100, num_test_samples),
}

# Convert to DataFrame
X_test = pd.DataFrame(synthetic_data)
X_test['Label'] = np.random.choice([0, 1], num_test_samples)

# Save raw input before transformations
X_raw_inputs = X_test.drop(columns=['Label']).copy()

# Separate X and y
X = X_test.drop(columns=['Label'])
y = X_test['Label']

# Drop correlated features
numeric_df = X.select_dtypes(include=[np.number])
corr_mat = numeric_df.corr(method="pearson")
upper = corr_mat.where(np.triu(np.ones(corr_mat.shape), k=1).astype(bool))
to_drop = [column for column in upper.columns if any(upper[column] > 0.95)]
X.drop(columns=to_drop, inplace=True)

# Feature engineering
X['network_bytes'] = X['sbytes'] + X['dbytes']
X.drop(columns=['srcip', 'dstip', 'dsport'], inplace=True)

# Identify column types
cat_cols = ['proto', 'service', 'state']
num_cols = list(set(X.columns) - set(cat_cols))

# Standardize numeric features
scaler = StandardScaler()
X[num_cols] = scaler.fit_transform(X[num_cols])

# One-hot encode categorical features
encoders = {col: OneHotEncoder(sparse_output=False) for col in cat_cols}
for col, encoder in encoders.items():
    transformed = encoder.fit_transform(X[col].values.reshape(-1, 1))
    encoded_df = pd.DataFrame(transformed, columns=[f"{col}_{cat}" for cat in encoder.categories_[0]])
    X = pd.concat([X.drop(columns=[col]), encoded_df], axis=1)

# Feature selection
K = 50
selector = SelectKBest(mutual_info_classif, k=K)
X_selected = selector.fit_transform(X, y)
selected_columns = X.columns[selector.get_support()]
print("Top Selected Features:", selected_columns.tolist())

# Create DataFrame for prediction
df_selected = pd.DataFrame(X_selected, columns=selected_columns)
df_selected['Label'] = y.values

# Load model and training columns
model = joblib.load("random_forest_model.pkl")
trained_columns = joblib.load("random_forest_columns.pkl")

# Add missing columns with default values
for col in set(trained_columns) - set(df_selected.columns):
    df_selected[col] = 0

# Ensure correct column order
df_selected = df_selected[trained_columns]
print(df_selected)
# Predict
y_pred = model.predict(df_selected)

# Print raw inputs and predictions
for i in range(len(y_pred)):
    print(f"\nSample {i+1} =>")
    raw_row = X_raw_inputs.iloc[i]
    for col, val in raw_row.items():
        print(f"{col}: {val}",end=' ')
    print()
    print(f"Prediction => {'Botnet Detected' if y_pred[i] == 1 else 'No Botnet Detected'}")
