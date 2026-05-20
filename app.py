import streamlit as st
import pandas as pd
import numpy as np
import joblib
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from sklearn.base import BaseEstimator, ClassifierMixin
from collections import defaultdict, Counter
import re
from typing import List

# ==========================================
# 1. NEW ARCHITECTURE CLASSES (TreeDrivenEncoder & DeepTFL)
# ==========================================
node_info_re = re.compile(r"f(\d+)<([0-9\.]+)")

def parse_node_info(node_info: str):
    matched = node_info_re.findall(node_info)
    if not matched:
        return None, None
    feature, threshold = matched[0]
    return int(feature), float(threshold)

def extract_node_data_from_tree(tree_number, tree):
    node_data = defaultdict(dict)
    for node in tree.split("\n"):
        cleaned_node = re.sub(r"\s+", "", node)
        if ":" not in cleaned_node:
            continue
        node_id, node_info = map(str.strip, cleaned_node.split(":"))
        feature, threshold = parse_node_info(node_info)
        if feature is not None and threshold is not None:
            node_data[(tree_number, int(node_id))] = {
                "feature": feature,
                "threshold": threshold,
            }
    return node_data

class TreeDrivenEncoder:
    def __init__(self, min_freq=2):
        self.all_conditions = []
        self.min_freq = min_freq

    def fit(self, trees: List[str]):
        node_data = defaultdict(dict)
        for tree_number, tree in enumerate(trees):
            node_data.update(extract_node_data_from_tree(tree_number, tree))

        feature_counter = Counter(data["feature"] for data in node_data.values())
        self.all_conditions = [
            data for key, data in sorted(node_data.items())
            if feature_counter[data["feature"]] >= self.min_freq
        ]

    def transform(self, X):
        X = np.array(X)
        n_conditions = len(self.all_conditions)
        encoded_X = np.zeros((X.shape[0], n_conditions), dtype=int)
        for i, condition in enumerate(self.all_conditions):
            encoded_X[:, i] = (
                X[:, condition["feature"]] < condition["threshold"]
            ).astype(int)
        return encoded_X

class myDataset(Dataset):
    def __init__(self, data, labels):
        self.data = data
        self.labels = labels
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

class EarlyStopping:
    pass # Not needed for pure inference, but kept for class structure

class NeuralNet(nn.Module):
    def __init__(self, input_dim, hidden_dim, n_layers, num_classes, drop):
        super(NeuralNet, self).__init__()
        layers = []
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.BatchNorm1d(hidden_dim))
        layers.append(nn.PReLU())
        layers.append(nn.Dropout(drop))

        for _ in range(n_layers):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(drop))

        layers.append(nn.Linear(hidden_dim, num_classes))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)

class DeepTFL(ClassifierMixin, BaseEstimator):
    def __init__(self, n_est=23, max_depth=4, drop=0.23, xgb_lr=0.5, batch_size=320, n_epoch=100,
                 hidden_dim=256, n_layers=4, task="class", debug=False, checkpoint_name="checkpoint_ensemble_deeptfl.pt"):
        self.n_est = n_est
        self.max_depth = max_depth
        self.n_epoch = n_epoch
        self.hidden_dim = hidden_dim
        self.drop = drop
        self.debug = debug
        self.xgb_lr = xgb_lr
        self.n_layers = n_layers
        self.checkpoint_name = checkpoint_name
        self.batch_size = batch_size
        self.task = task
        self.xgb_model = None
        self.nn_model = None
        self.TDE_encoder = TreeDrivenEncoder()
        self.input_shape = None
        # Force mapping to CPU for Streamlit Web Servers
        self.device = torch.device("cpu")
        self.last_y = None
        self.classes_ = None

    @property
    def _estimator_type(self):
        return "classifier" if self.task == "class" else "regressor"
        
    def fit(self, X_train, y_train, X_val=None, y_val=None): pass
    def fit_xgb(self, X_train): pass
    def fit_nn(self, enc_X_train, y_train, X_val=None, y_val=None): pass

    def predict(self, X):
        if isinstance(X, pd.DataFrame): X = X.values
        return self._predict_internal(X, proba=False)

    def predict_proba(self, X):
        if isinstance(X, pd.DataFrame): X = X.values
        return self._predict_internal(X, proba=True)

    def _predict_internal(self, X, proba=False):
        if self.nn_model is None:
             num_outputs = 1 if self.task == "reg" else len(np.unique(self.last_y))
             self.nn_model = NeuralNet(self.input_shape, self.hidden_dim, self.n_layers, num_outputs, self.drop).to(self.device)

        try:
            # Map tensors to CPU safely during loading
            self.nn_model.load_state_dict(torch.load(self.checkpoint_name, map_location=self.device))
        except Exception as e:
            pass

        self.nn_model.eval()
        n_samples = len(X)
        n_batches = (n_samples + self.batch_size - 1) // self.batch_size
        results = []

        with torch.no_grad():
            for i in range(n_batches):
                batch_X = X[i * self.batch_size : min((i + 1) * self.batch_size, n_samples)]
                enc_X_batch = self.TDE_encoder.transform(batch_X)
                y_hat = self.nn_model(torch.Tensor(enc_X_batch).to(self.device))

                if self.task == "class":
                    if proba:
                        y_hat = torch.softmax(y_hat, dim=1).cpu().numpy()
                    else:
                        y_hat = torch.argmax(y_hat, dim=1).cpu().numpy()
                else:
                    y_hat = y_hat.detach().cpu().numpy()
                results.append(y_hat)

        predictions = np.concatenate(results)
        if self.task == "reg" and not proba: return predictions.reshape(-1, 1)
        elif not proba: return predictions.reshape(-1)
        return predictions

# ==========================================
# 2. LOAD MODELS
# ==========================================
@st.cache_resource 
def load_models():
    scaler = joblib.load('scaler.pkl')
    # Load the singular VotingClassifier which contains all 4 models inside!
    ensemble = joblib.load('ensemble_model.pkl')
    return scaler, ensemble

scaler, ensemble_model = load_models()

# ==========================================
# 3. WEB APP UI (STREAMLIT)
# ==========================================
st.set_page_config(page_title="CVD Guard AI", page_icon="🫀", layout="wide")

st.title("🫀 Cardiovascular Disease Prediction")
st.markdown("Enter the patient's clinical parameters below. Hover over the **(?)** icons to understand what each medical term means.")

# Input Form (With Tooltips Added!)
with st.sidebar:
    st.header("Patient Data")
    
    age = st.slider("Age", 20, 100, 50, 
                    help="The patient's biological age in years. Risk generally increases with age.")
    
    gender_display = st.selectbox("Gender", ["M", "F"], 
                                  help="Biological sex of the patient.")
    
    chestpain_display = st.selectbox("Chest Pain Type", 
                                     ["TA (Typical)", "ATA (Atypical)", "NAP (Non-Anginal)", "ASY (Asymptomatic)"],
                                     help="TA: Heart-related chest pain.\nATA: Pain not likely from the heart.\nNAP: Non-heart muscle pain.\nASY: No chest pain (Beware: silent ischemia can occur here).")
    
    restingBP = st.number_input("Resting Blood Pressure", 80, 200, 130, 
                                help="Blood pressure in mm Hg while the patient is resting. Normal is generally under 120.")
    
    serumcholestrol = st.number_input("Serum Cholesterol", 0, 600, 240, 
                                      help="Total cholesterol in mg/dl. A level below 200 is considered optimal.")
    
    fastingbloodsugar = st.selectbox("Fasting Blood Sugar > 120 mg/dl (0=False, 1=True)", [0, 1], 
                                     help="Indicates if the patient's blood sugar is high after fasting. A '1' (True) indicates a potential diabetic risk, which correlates with heart disease.")
    
    restingrelectro = st.selectbox("Resting ECG Results (0-2)", [0, 1, 2], 
                                   help="0: Normal.\n1: ST-T wave abnormality (minor irregular rhythms).\n2: Left ventricular hypertrophy (enlarged heart muscle warning).")
    
    maxheartrate = st.number_input("Maximum Heart Rate Achieved", 60, 220, 150, 
                                   help="The highest heart rate the patient reached during an exercise stress test. A higher number generally indicates a healthier, stronger heart.")
    
    exerciseangia = st.selectbox("Exercise Induced Angina (0=No, 1=Yes)", [0, 1], 
                                 help="Did the patient experience chest pain while exercising? '1' (Yes) is a strong indicator of restricted blood flow to the heart.")
    
    oldpeak = st.number_input("Oldpeak (ST Depression)", 0.0, 6.0, 1.5, step=0.1, 
                              help="Measures the electrical stress on the heart after exercise. A value closer to 0 is healthier.")
    
    slope = st.selectbox("ST Slope (1-3)", [1, 2, 3], 
                         help="The slope of the peak exercise ECG signal.\n1: Upsloping (Healthy response).\n2: Flat (Warning sign).\n3: Downsloping (High risk indicator).")
    
    noofmajorvessels = st.selectbox("Number of Major Vessels (0-3)", [0, 1, 2, 3], 
                                    help="Number of major blood vessels visible via fluoroscopy. 0 means blood is flowing perfectly. Higher numbers indicate blockages.")


if st.button("Run Ensemble Prediction", type="primary"):
    
    gender_numeric = 1 if gender_display == "M" else 0
    cp_mapping = {"TA (Typical)": 0, "ATA (Atypical)": 1, "NAP (Non-Anginal)": 2, "ASY (Asymptomatic)": 3}
    chestpain_numeric = cp_mapping[chestpain_display]
    
    input_data = {
        'age': age, 'gender': gender_numeric, 'chestpain': chestpain_numeric, 
        'restingBP': restingBP, 'serumcholestrol': serumcholestrol, 
        'fastingbloodsugar': fastingbloodsugar, 'restingrelectro': restingrelectro, 
        'maxheartrate': maxheartrate, 'exerciseangia': exerciseangia, 
        'oldpeak': oldpeak, 'slope': slope, 'noofmajorvessels': noofmajorvessels
    }
    input_df = pd.DataFrame([input_data])
    
    try:
        # Scale the input
        X_scaled = scaler.transform(input_df)
        X_scaled_df = pd.DataFrame(X_scaled, columns=input_df.columns)
        
        # Scikit-Learn's VotingClassifier averages probabilities from all 4 models
        final_prob = ensemble_model.predict_proba(X_scaled_df)[:, 1][0]
        
        # We can extract the underlying models dynamically to show the breakdown!
        prob_xgb = ensemble_model.estimators_[0].predict_proba(X_scaled_df)[:, 1][0]
        prob_rf  = ensemble_model.estimators_[1].predict_proba(X_scaled_df)[:, 1][0]
        prob_svm = ensemble_model.estimators_[2].predict_proba(X_scaled_df)[:, 1][0]
        prob_tfl = ensemble_model.estimators_[3].predict_proba(X_scaled_df)[:, 1][0]
        
        st.divider()
        st.subheader("Diagnostic Results")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric(label="Overall Risk Probability (VotingClassifier)", value=f"{final_prob * 100:.2f}%")
            if final_prob >= 0.5:
                st.error("🚨 **High Risk:** Cardiovascular condition likely detected.")
            else:
                st.success("✅ **Low Risk:** Normal cardiac pattern.")
                
        with col2:
            st.markdown("**Ensemble Breakdown**")
            st.progress(float(prob_tfl), text=f"Deep TFL -> {prob_tfl*100:.1f}%")
            st.progress(float(prob_xgb), text=f"XGBoost -> {prob_xgb*100:.1f}%")
            st.progress(float(prob_rf),  text=f"Random Forest -> {prob_rf*100:.1f}%")
            st.progress(float(prob_svm), text=f"SVM -> {prob_svm*100:.1f}%")

    except Exception as e:
        st.error(f"Error generating prediction. Please ensure you exported the new VotingClassifier ensemble! Details: {e}")