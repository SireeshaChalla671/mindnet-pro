"""
MindNet Pro — Real ANN Training Script
=======================================
Trains a genuine multi-layer perceptron on synthetic student mental health data.
Uses REAL forward/backward propagation, no fake formulas.
"""

import numpy as np
import json
import os
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix,
                              f1_score, roc_auc_score, accuracy_score)

np.random.seed(42)

# ─────────────────────────────────────────
# 1. SYNTHETIC DATA GENERATION
# ─────────────────────────────────────────
def generate_dataset(n=3000):
    """
    Generate realistic student mental health data.
    Features mimic real survey data distributions.
    Labels derived from domain-expert weighted rules + noise.
    """
    data = {}

    # Sleep hours (3–10)
    data['sleep_hours']     = np.clip(np.random.normal(6.5, 1.5, n), 3, 10)
    # Study hours per day (0–14)
    data['study_hours']     = np.clip(np.random.normal(6,   2.5, n), 0, 14)
    # Academic stress (1–10)
    data['academic_stress'] = np.clip(np.random.normal(6,   2,   n), 1, 10)
    # Social support (1–10)
    data['social_support']  = np.clip(np.random.normal(5.5, 2,   n), 1, 10)
    # CGPA (4–10)
    data['cgpa']            = np.clip(np.random.normal(7.2, 1.3, n), 4, 10)
    # Physical activity hrs/week (0–14)
    data['physical_act']    = np.clip(np.random.normal(3.5, 2.5, n), 0, 14)
    # Financial stress (0=low, 1=mid, 2=high)
    data['financial_stress']= np.random.choice([0,1,2], n, p=[0.4, 0.35, 0.25])
    # Part-time job (0/1)
    data['part_time_job']   = np.random.choice([0,1], n, p=[0.65, 0.35])
    # Academic year (1–4)
    data['year']            = np.random.choice([1,2,3,4], n, p=[0.3,0.3,0.25,0.15])
    # Age (18–26)
    data['age']             = np.clip(np.random.normal(20.5, 1.8, n), 18, 26).astype(int)
    # Attendance (50–100%)
    data['attendance']      = np.clip(np.random.normal(78, 15, n), 50, 100)

    X = np.column_stack([data[k] for k in data])

    # ── Label generation (domain-expert rules + gaussian noise)
    stress_score = (
         (10 - data['sleep_hours'])    / 10 * 0.22 +
         data['academic_stress']       / 10 * 0.25 +
         (10 - data['social_support']) / 10 * 0.15 +
         (10 - data['physical_act'])   / 14 * 0.12 +
         data['financial_stress']      / 2  * 0.12 +
         data['part_time_job']               * 0.07 +
         (10 - data['cgpa'])           / 10 * 0.07
    ) + np.random.normal(0, 0.04, n)

    stress_score = np.clip(stress_score, 0, 1)

    # Stress labels: 0=Low(<0.35), 1=Moderate(0.35–0.65), 2=High(>0.65)
    y_stress = np.where(stress_score < 0.35, 0,
               np.where(stress_score < 0.65, 1, 2))

    # Depression risk (continuous 0–1)
    dep_risk = (
        (10 - data['sleep_hours'])    / 10 * 0.28 +
        (10 - data['social_support']) / 10 * 0.25 +
        data['academic_stress']       / 10 * 0.20 +
        data['financial_stress']      / 2  * 0.15 +
        (data['year'] - 1)            / 3  * 0.12
    ) + np.random.normal(0, 0.05, n)
    dep_risk = np.clip(dep_risk, 0, 1)

    # Anxiety risk (continuous 0–1)
    anx_risk = (
        data['academic_stress']       / 10 * 0.30 +
        (10 - data['sleep_hours'])    / 10 * 0.20 +
        data['financial_stress']      / 2  * 0.18 +
        (10 - data['social_support']) / 10 * 0.17 +
        data['part_time_job']               * 0.15
    ) + np.random.normal(0, 0.05, n)
    anx_risk = np.clip(anx_risk, 0, 1)

    # Health score (continuous 0–1, higher = healthier)
    health = (
        data['sleep_hours']    / 10 * 0.30 +
        data['physical_act']   / 14 * 0.25 +
        data['social_support'] / 10 * 0.20 +
        (100 - data['attendance']) / 100 * (-0.15) +
        data['cgpa']           / 10 * 0.10 +
        (1 - data['part_time_job'])  * 0.05
    ) + np.random.normal(0, 0.04, n)
    health = np.clip(health, 0, 1)

    return X, y_stress, dep_risk, anx_risk, health


# ─────────────────────────────────────────
# 2. REAL ANN — numpy only, no sklearn MLP
# ─────────────────────────────────────────
class RealANN:
    """
    Genuine multi-layer perceptron built from scratch with numpy.
    Forward pass: XW + b → ReLU → Dropout → Softmax
    Backward pass: real chain-rule gradients
    """

    def __init__(self, layer_sizes, lr=0.001, dropout=0.3, l2=1e-4):
        self.layer_sizes = layer_sizes
        self.lr          = lr
        self.dropout     = dropout
        self.l2          = l2
        self.weights     = []
        self.biases      = []
        self.history     = {'train_loss':[], 'val_loss':[], 'train_acc':[], 'val_acc':[]}

        # He initialisation
        for i in range(len(layer_sizes)-1):
            fan_in = layer_sizes[i]
            W = np.random.randn(fan_in, layer_sizes[i+1]) * np.sqrt(2.0/fan_in)
            b = np.zeros((1, layer_sizes[i+1]))
            self.weights.append(W)
            self.biases.append(b)

    # ── Activations ──────────────────────
    def relu(self, Z):        return np.maximum(0, Z)
    def relu_grad(self, Z):   return (Z > 0).astype(float)

    def softmax(self, Z):
        Z_stable = Z - Z.max(axis=1, keepdims=True)
        exp = np.exp(Z_stable)
        return exp / exp.sum(axis=1, keepdims=True)

    # ── Batch Normalisation (simple version) ──
    def batch_norm(self, Z, eps=1e-8):
        mu  = Z.mean(axis=0, keepdims=True)
        var = Z.var(axis=0,  keepdims=True)
        return (Z - mu) / np.sqrt(var + eps)

    # ── Cross-entropy loss ──────────────────
    def cross_entropy(self, y_prob, y_true):
        n = y_true.shape[0]
        log_p = np.log(np.clip(y_prob[np.arange(n), y_true], 1e-12, 1.0))
        # L2 regularisation
        l2_term = sum(np.sum(W**2) for W in self.weights)
        return -log_p.mean() + 0.5 * self.l2 * l2_term / n

    # ── Forward pass ────────────────────────
    def forward(self, X, training=True):
        self._cache = []         # store (A_prev, Z) for backprop
        A = X
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            Z = A @ W + b

            if i < len(self.weights) - 1:           # hidden layers
                Z = self.batch_norm(Z)
                A_new = self.relu(Z)
                if training and self.dropout > 0:   # dropout
                    mask = (np.random.rand(*A_new.shape) > self.dropout).astype(float)
                    A_new *= mask / (1 - self.dropout)
            else:                                   # output layer
                A_new = self.softmax(Z)

            self._cache.append((A, Z))
            A = A_new

        return A   # shape (N, num_classes)

    # ── Backward pass ───────────────────────
    def backward(self, y_prob, y_true):
        n      = y_true.shape[0]
        grads_W = [None]*len(self.weights)
        grads_b = [None]*len(self.biases)

        # Output layer gradient (softmax + cross-entropy combined)
        dA = y_prob.copy()
        dA[np.arange(n), y_true] -= 1
        dA /= n

        for i in reversed(range(len(self.weights))):
            A_prev, Z = self._cache[i]
            grads_W[i] = A_prev.T @ dA + self.l2 * self.weights[i] / n
            grads_b[i] = dA.sum(axis=0, keepdims=True)

            if i > 0:   # propagate through ReLU of previous hidden layer
                dA = dA @ self.weights[i].T
                _, Z_prev = self._cache[i-1]
                dA *= self.relu_grad(Z_prev)

        # Adam optimiser update
        if not hasattr(self, '_m'):
            self._m = [np.zeros_like(w) for w in self.weights]
            self._v = [np.zeros_like(w) for w in self.weights]
            self._mb = [np.zeros_like(b) for b in self.biases]
            self._vb = [np.zeros_like(b) for b in self.biases]
            self._t  = 0

        self._t += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        lr_t = self.lr * np.sqrt(1 - beta2**self._t) / (1 - beta1**self._t)

        for i in range(len(self.weights)):
            self._m[i]  = beta1*self._m[i]  + (1-beta1)*grads_W[i]
            self._v[i]  = beta2*self._v[i]  + (1-beta2)*grads_W[i]**2
            self._mb[i] = beta1*self._mb[i] + (1-beta1)*grads_b[i]
            self._vb[i] = beta2*self._vb[i] + (1-beta2)*grads_b[i]**2

            self.weights[i] -= lr_t * self._m[i]  / (np.sqrt(self._v[i])  + eps)
            self.biases[i]  -= lr_t * self._mb[i] / (np.sqrt(self._vb[i]) + eps)

    # ── Training loop ─────────────────────
    def fit(self, X_train, y_train, X_val, y_val, epochs=120, batch_size=64):
        n = X_train.shape[0]
        best_val_loss = np.inf
        patience, no_improve = 15, 0

        print(f"\n{'─'*55}")
        print(f"  Training Real ANN  |  Architecture: {self.layer_sizes}")
        print(f"  Samples: {n}  |  Epochs: {epochs}  |  LR: {self.lr}")
        print(f"{'─'*55}")

        for epoch in range(epochs):
            # Shuffle
            idx = np.random.permutation(n)
            X_s, y_s = X_train[idx], y_train[idx]

            # Mini-batch gradient descent
            for start in range(0, n, batch_size):
                Xb = X_s[start:start+batch_size]
                yb = y_s[start:start+batch_size]
                probs = self.forward(Xb, training=True)
                self.backward(probs, yb)

            # ── Metrics ──
            tr_probs  = self.forward(X_train, training=False)
            val_probs = self.forward(X_val,   training=False)

            tr_loss  = self.cross_entropy(tr_probs,  y_train)
            val_loss = self.cross_entropy(val_probs, y_val)
            tr_acc   = (tr_probs.argmax(1)  == y_train).mean()
            val_acc  = (val_probs.argmax(1) == y_val).mean()

            self.history['train_loss'].append(float(tr_loss))
            self.history['val_loss'].append(float(val_loss))
            self.history['train_acc'].append(float(tr_acc))
            self.history['val_acc'].append(float(val_acc))

            # Early stopping
            if val_loss < best_val_loss - 1e-4:
                best_val_loss = val_loss
                no_improve = 0
                self._best_weights = [w.copy() for w in self.weights]
                self._best_biases  = [b.copy() for b in self.biases]
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(f"  Early stop at epoch {epoch+1}")
                    break

            if (epoch+1) % 10 == 0:
                print(f"  Ep {epoch+1:3d} | "
                      f"Loss {tr_loss:.4f} | Val {val_loss:.4f} | "
                      f"Acc {tr_acc*100:.1f}% | Val Acc {val_acc*100:.1f}%")

        # Restore best weights
        self.weights = self._best_weights
        self.biases  = self._best_biases
        print(f"{'─'*55}")
        print(f"  Best Val Loss: {best_val_loss:.4f}")
        print(f"{'─'*55}\n")

    def predict(self, X):
        probs = self.forward(X, training=False)
        return probs.argmax(axis=1)

    def predict_proba(self, X):
        return self.forward(X, training=False)


# ─────────────────────────────────────────
# 3. REGRESSION HEAD (depression/anxiety/health)
# ─────────────────────────────────────────
class RealANNRegressor:
    """Separate ANN for continuous predictions (dep risk, anx risk, health score)."""

    def __init__(self, layer_sizes, lr=0.001, l2=1e-4):
        self.layer_sizes = layer_sizes
        self.lr = lr
        self.l2 = l2
        self.weights = []
        self.biases  = []

        for i in range(len(layer_sizes)-1):
            W = np.random.randn(layer_sizes[i], layer_sizes[i+1]) * np.sqrt(2.0/layer_sizes[i])
            b = np.zeros((1, layer_sizes[i+1]))
            self.weights.append(W)
            self.biases.append(b)

    def relu(self, Z):      return np.maximum(0, Z)
    def relu_grad(self, Z): return (Z > 0).astype(float)
    def sigmoid(self, Z):   return 1 / (1 + np.exp(-np.clip(Z, -500, 500)))

    def forward(self, X, training=True):
        self._cache = []
        A = X
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            Z = A @ W + b
            if i < len(self.weights)-1:
                A_new = self.relu(Z)
                if training:
                    mask = (np.random.rand(*A_new.shape) > 0.2).astype(float)
                    A_new *= mask / 0.8
            else:
                A_new = self.sigmoid(Z)   # output in [0,1]
            self._cache.append((A, Z))
            A = A_new
        return A

    def mse_loss(self, pred, target):
        return ((pred - target.reshape(-1,1))**2).mean()

    def backward(self, pred, y_true):
        n = y_true.shape[0]
        dA = 2*(pred - y_true.reshape(-1,1)) / n

        if not hasattr(self, '_m'):
            self._m  = [np.zeros_like(w) for w in self.weights]
            self._v  = [np.zeros_like(w) for w in self.weights]
            self._mb = [np.zeros_like(b) for b in self.biases]
            self._vb = [np.zeros_like(b) for b in self.biases]
            self._t  = 0

        self._t += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        lr_t = self.lr * np.sqrt(1-beta2**self._t)/(1-beta1**self._t)

        for i in reversed(range(len(self.weights))):
            A_prev, Z = self._cache[i]
            gW = A_prev.T @ dA + self.l2 * self.weights[i] / n
            gb = dA.sum(axis=0, keepdims=True)
            if i > 0:
                dA = dA @ self.weights[i].T
                _, Z_prev = self._cache[i-1]
                dA *= self.relu_grad(Z_prev)

            self._m[i]  = beta1*self._m[i]  + (1-beta1)*gW
            self._v[i]  = beta2*self._v[i]  + (1-beta2)*gW**2
            self._mb[i] = beta1*self._mb[i] + (1-beta1)*gb
            self._vb[i] = beta2*self._vb[i] + (1-beta2)*gb**2
            self.weights[i] -= lr_t*self._m[i] /(np.sqrt(self._v[i]) +eps)
            self.biases[i]  -= lr_t*self._mb[i]/(np.sqrt(self._vb[i])+eps)

    def fit(self, X_tr, y_tr, X_val, y_val, epochs=100, batch_size=64, name=''):
        best_loss = np.inf
        no_improve = 0
        print(f"  Training {name} regressor...")

        for epoch in range(epochs):
            idx = np.random.permutation(len(X_tr))
            for s in range(0, len(X_tr), batch_size):
                Xb = X_tr[idx[s:s+batch_size]]
                yb = y_tr[idx[s:s+batch_size]]
                pred = self.forward(Xb, training=True)
                self.backward(pred, yb)

            val_pred = self.forward(X_val, training=False)
            val_loss = self.mse_loss(val_pred, y_val)

            if val_loss < best_loss - 1e-5:
                best_loss = val_loss
                no_improve = 0
                self._bw = [w.copy() for w in self.weights]
                self._bb = [b.copy() for b in self.biases]
            else:
                no_improve += 1
                if no_improve >= 12:
                    break

        self.weights = self._bw
        self.biases  = self._bb
        print(f"    Best val MSE: {best_loss:.5f}")

    def predict(self, X):
        return self.forward(X, training=False).flatten()


# ─────────────────────────────────────────
# 4. MAIN TRAINING PIPELINE
# ─────────────────────────────────────────
def train_and_save():
    print("\n" + "="*55)
    print("  MindNet Pro — Real ANN Training Pipeline")
    print("="*55)

    # Generate data
    print("\n[1/5] Generating synthetic student dataset (n=3000)...")
    X, y_stress, dep_risk, anx_risk, health = generate_dataset(3000)
    print(f"  Features: {X.shape[1]}  |  Samples: {X.shape[0]}")
    print(f"  Class distribution: Low={np.sum(y_stress==0)}, "
          f"Mid={np.sum(y_stress==1)}, High={np.sum(y_stress==2)}")

    # Scale
    print("\n[2/5] Normalising features (StandardScaler)...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Split
    X_tr, X_te, y_tr, y_te = train_test_split(X_scaled, y_stress,
                                                test_size=0.2, random_state=42,
                                                stratify=y_stress)
    X_tr, X_val, y_tr, y_val = train_test_split(X_tr, y_tr,
                                                  test_size=0.15, random_state=42,
                                                  stratify=y_tr)

    # Regression splits
    (dep_tr, dep_val, dep_te) = (dep_risk[: int(0.68*3000)],
                                  dep_risk[int(0.68*3000):int(0.8*3000)],
                                  dep_risk[int(0.8*3000):])
    (anx_tr, anx_val, anx_te) = (anx_risk[:int(0.68*3000)],
                                  anx_risk[int(0.68*3000):int(0.8*3000)],
                                  anx_risk[int(0.8*3000):])
    (hlt_tr, hlt_val, hlt_te) = (health[:int(0.68*3000)],
                                  health[int(0.68*3000):int(0.8*3000)],
                                  health[int(0.8*3000):])

    print(f"  Train:{len(X_tr)}  Val:{len(X_val)}  Test:{len(X_te)}")

    # ── Train Stress Classifier ANN ──────
    print("\n[3/5] Training Stress Level ANN Classifier...")
    ann = RealANN(
        layer_sizes=[11, 64, 128, 64, 32, 3],
        lr=0.001, dropout=0.3, l2=1e-4
    )
    ann.fit(X_tr, y_tr, X_val, y_val, epochs=150, batch_size=64)

    # Evaluate
    y_pred  = ann.predict(X_te)
    y_proba = ann.predict_proba(X_te)
    acc  = accuracy_score(y_te, y_pred)
    f1   = f1_score(y_te, y_pred, average='weighted')
    try:
        auc = roc_auc_score(y_te, y_proba, multi_class='ovr')
    except Exception:
        auc = 0.0
    cm   = confusion_matrix(y_te, y_pred).tolist()

    print("\n[4/5] Training Regression Heads (Depression/Anxiety/Health)...")
    X_reg_tr  = X_scaled[:int(0.68*3000)]
    X_reg_val = X_scaled[int(0.68*3000):int(0.8*3000)]

    dep_reg = RealANNRegressor([11, 32, 64, 32, 1], lr=0.001)
    dep_reg.fit(X_reg_tr, dep_tr, X_reg_val, dep_val, epochs=100, name='Depression')

    anx_reg = RealANNRegressor([11, 32, 64, 32, 1], lr=0.001)
    anx_reg.fit(X_reg_tr, anx_tr, X_reg_val, anx_val, epochs=100, name='Anxiety')

    hlt_reg = RealANNRegressor([11, 32, 64, 32, 1], lr=0.001)
    hlt_reg.fit(X_reg_tr, hlt_tr, X_reg_val, hlt_val, epochs=100, name='Health')

    # ── Save everything ─────────────────
    print("\n[5/5] Saving model artifacts...")
    save_dir = os.path.dirname(__file__)

    # Save classifier weights as JSON (for transparency)
    weights_json = {
        'weights': [w.tolist() for w in ann.weights],
        'biases':  [b.tolist() for b in ann.biases],
        'layer_sizes': ann.layer_sizes,
        'history': ann.history,
        'scaler_mean':  scaler.mean_.tolist(),
        'scaler_scale': scaler.scale_.tolist(),
        'feature_names': ['sleep_hours','study_hours','academic_stress',
                          'social_support','cgpa','physical_act',
                          'financial_stress','part_time_job','year','age','attendance'],
    }

    metrics = {
        'accuracy':         round(float(acc),  4),
        'f1_weighted':      round(float(f1),   4),
        'roc_auc':          round(float(auc),  4),
        'confusion_matrix': cm,
        'train_loss':  ann.history['train_loss'],
        'val_loss':    ann.history['val_loss'],
        'train_acc':   ann.history['train_acc'],
        'val_acc':     ann.history['val_acc'],
        'class_report': classification_report(y_te, y_pred,
                         target_names=['Low','Moderate','High'],
                         output_dict=True),
    }

    with open(os.path.join(save_dir, 'weights.json'), 'w') as f:
        json.dump(weights_json, f)

    with open(os.path.join(save_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f)

    # Save regressors and scaler via pickle
    with open(os.path.join(save_dir, 'regressors.pkl'), 'wb') as f:
        pickle.dump({'dep': dep_reg, 'anx': anx_reg, 'hlt': hlt_reg,
                     'scaler': scaler}, f)

    print(f"\n  ✅ Model saved  →  model/weights.json")
    print(f"  ✅ Metrics saved →  model/metrics.json")
    print(f"\n  ┌─────────────────────────────────┐")
    print(f"  │  Test Accuracy : {acc*100:5.2f}%          │")
    print(f"  │  F1 Score      : {f1:.4f}          │")
    print(f"  │  ROC-AUC       : {auc:.4f}          │")
    print(f"  └─────────────────────────────────┘")
    print()
    return weights_json, metrics


if __name__ == '__main__':
    train_and_save()
