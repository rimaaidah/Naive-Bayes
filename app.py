import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix


CSV_PATH = "breast_cancer_wisconsin_diagnostic.csv"
LABEL_MAP = {0: "Malignant (Ganas)", 1: "Benign (Jinak)"}

st.set_page_config(page_title="SVM — Kanker Payudara", layout="wide")


# -------------------------
# Data + Model
# -------------------------
@st.cache_data
def load_data():
    df = pd.read_csv(CSV_PATH)
    X = df.drop(columns=["target", "diagnosis", "diagnosis_MB"])
    y = df["target"]  # 0=malignant, 1=benign
    return df, X, y


@st.cache_resource
def train_model(X, y, kernel: str, C: float, gamma: str):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    svc_kwargs = {"kernel": kernel, "C": C, "probability": True, "random_state": 42}
    if kernel == "rbf":
        svc_kwargs["gamma"] = gamma  # "scale" / "auto"

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(**svc_kwargs))
    ])

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)  # urutan label: 0,1 (malignant, benign)

    return model, acc, cm, X_test, y_test


# -------------------------
# Plot helpers
# -------------------------
def plot_proba_bar(proba):
    # proba: [P(malignant), P(benign)]
    fig = plt.figure()
    plt.bar(["P(malignant)", "P(benign)"], [proba[0], proba[1]])
    plt.ylim(0, 1)
    plt.title("Probabilitas Prediksi (predict_proba)")
    plt.ylabel("Probabilitas")
    st.pyplot(fig)
    plt.close(fig)


def plot_feature_hist_with_value(df, feature, x_value):
    fig = plt.figure()
    for t in [0, 1]:
        subset = df[df["target"] == t][feature]
        plt.hist(subset, bins=25, alpha=0.5, label=LABEL_MAP[t])
    plt.axvline(float(x_value), linewidth=2, linestyle="--")
    plt.title(f"Distribusi Fitur: {feature} (garis = nilai input)")
    plt.xlabel(feature)
    plt.ylabel("Frekuensi")
    plt.legend()
    st.pyplot(fig)
    plt.close(fig)


def explain_prediction(proba, threshold=0.5):
    p_mal = float(proba[0])
    p_ben = float(proba[1])
    pred = 0 if p_mal >= threshold else 1

    confidence = max(p_mal, p_ben)
    if confidence >= 0.80:
        conf_text = "Sangat yakin"
    elif confidence >= 0.60:
        conf_text = "Cukup yakin"
    else:
        conf_text = "Ragu / borderline"

    if pred == 0:
        msg = (
            f"Model memprediksi **Malignant (Ganas)** karena **P(malignant)={p_mal:.3f} ≥ {threshold}**. "
            f"Artinya model lebih condong bahwa sampel termasuk kelas ganas.\n\n"
            f"Tingkat keyakinan: **{conf_text}** (confidence={confidence:.3f})."
        )
    else:
        msg = (
            f"Model memprediksi **Benign (Jinak)** karena **P(malignant)={p_mal:.3f} < {threshold}**, "
            f"sehingga **P(benign)={p_ben:.3f}** lebih besar.\n\n"
            f"Tingkat keyakinan: **{conf_text}** (confidence={confidence:.3f})."
        )

    return pred, msg, conf_text, confidence


# -------------------------
# Sidebar — settings
# -------------------------
st.sidebar.title("Pengaturan")
st.sidebar.caption("Model akan otomatis di-train ulang jika pengaturan berubah.")

kernel = st.sidebar.selectbox("Kernel", ["rbf", "linear"], index=0)
C = st.sidebar.slider("C (Regularisasi)", 0.1, 10.0, 1.0, 0.1)
gamma = "scale"
if kernel == "rbf":
    gamma = st.sidebar.selectbox("Gamma (RBF)", ["scale", "auto"], index=0)

threshold = st.sidebar.slider(
    "Threshold P(malignant) untuk menyatakan Ganas",
    0.10, 0.90, 0.50, 0.05
)
st.sidebar.caption("Default umumnya 0.50. Threshold lebih kecil → lebih sensitif mendeteksi ganas.")


# -------------------------
# Main
# -------------------------
df, X, y = load_data()
model, acc, cm, X_test, y_test = train_model(X, y, kernel=kernel, C=C, gamma=gamma)

st.title("Support Vector Machine (SVM)")
st.caption("Studi Kasus: Klasifikasi Kanker Payudara (Ganas vs Jinak)")

k1, k2, k3 = st.columns(3)
k1.metric("Jumlah Data", f"{df.shape[0]}")
k2.metric("Jumlah Fitur", f"{X.shape[1]}")
k3.metric("Accuracy (split 80/20)", f"{acc:.4f}")

tab1, tab2, tab3 = st.tabs(["Ringkasan", "EDA (Grafik)", "Prediksi + Grafik"])


# -------------------------
# Tab 1 — Summary
# -------------------------
with tab1:
    left, right = st.columns([1.2, 0.8])

    with left:
        st.subheader("Preview Dataset")
        st.dataframe(df.head(15), use_container_width=True)

    with right:
        st.subheader("Info Singkat")
        st.write("Shape:", df.shape)
        st.write("Distribusi kelas (diagnosis):")
        st.write(df["diagnosis"].value_counts())
        st.write("Missing values (top 10):")
        st.write(df.isna().sum().sort_values(ascending=False).head(10))

    st.subheader("Confusion Matrix")
    st.caption("Baris = aktual, Kolom = prediksi | Urutan kelas: [malignant, benign]")
    st.write(cm)


# -------------------------
# Tab 2 — EDA
# -------------------------
with tab2:
    st.subheader("Visualisasi Distribusi Data (Histogram per kelas)")
    st.caption("Mirip ipynb: bandingkan sebaran fitur untuk kelas malignant vs benign.")

    default_features = ["mean radius", "mean texture", "mean area", "worst perimeter"]
    chosen = st.multiselect(
        "Pilih fitur yang ditampilkan",
        options=list(X.columns),
        default=[f for f in default_features if f in X.columns]
    )

    if not chosen:
        st.info("Pilih minimal 1 fitur untuk ditampilkan.")
    else:
        for feat in chosen:
            # garis default pakai mean agar tetap ada garis referensi
            plot_feature_hist_with_value(df, feat, x_value=float(df[feat].mean()))


# -------------------------
# Tab 3 — Predict
# -------------------------
with tab3:
    st.subheader("Prediksi")
    st.caption("Hasil prediksi akan menampilkan: label, probabilitas, penjelasan, dan grafik.")

    colA, colB = st.columns([1.05, 0.95])

    with colA:
        mode = st.radio(
            "Metode input",
            ["Pilih sampel dari data test", "Input manual (30 fitur)"],
            horizontal=True
        )

        if mode == "Pilih sampel dari data test":
            options = list(X_test.index[:120])
            idx = st.selectbox("Pilih index sampel (dari data test)", options=options)
            sample = X.loc[[idx]].copy()
            st.dataframe(sample, use_container_width=True)
        else:
            st.caption("Tips: kalau bingung, biarkan default (mean).")
            defaults = X.mean()
            sample_dict = {}

            feat_cols = list(X.columns)
            chunks = [feat_cols[i:i + 10] for i in range(0, len(feat_cols), 10)]
            for ci, chunk in enumerate(chunks, start=1):
                with st.expander(f"Fitur set {ci} (10 fitur)", expanded=(ci == 1)):
                    c1, c2 = st.columns(2)
                    for j, col in enumerate(chunk):
                        container = c1 if j % 2 == 0 else c2
                        with container:
                            sample_dict[col] = st.number_input(
                                label=col,
                                value=float(defaults[col]),
                                format="%.6f"
                            )
            sample = pd.DataFrame([sample_dict], columns=X.columns)

        do_predict = st.button("Prediksi", type="primary")

    with colB:
        st.subheader("Hasil & Grafik")
        if do_predict:
            pred = int(model.predict(sample)[0])
            proba = model.predict_proba(sample)[0]  # [P(malignant), P(benign)]

            # Jelaskan dengan threshold user
            pred_thr, explanation, conf_text, confidence = explain_prediction(proba, threshold=threshold)

            # Label hasil (pakai aturan SVM default untuk konsisten)
            st.success(f"Prediksi (default model): **{LABEL_MAP[pred]}**")
            st.write("Probabilitas:")
            st.write({
                "P(malignant)": float(proba[0]),
                "P(benign)": float(proba[1]),
            })

            st.markdown("### Penjelasan")
            st.info(explanation)
            st.caption("Catatan: probabilitas SVM biasanya hasil kalibrasi, bukan ‘peluang medis absolut’.")

            st.markdown("### Grafik Probabilitas")
            plot_proba_bar(proba)

            st.markdown("### Grafik Distribusi Fitur (garis = nilai input)")
            base_feats = ["mean radius", "mean texture", "mean area", "worst perimeter"]
            base_feats = [f for f in base_feats if f in X.columns]

            extra_feat = st.selectbox(
                "Tambahan 1 fitur (opsional)",
                options=["(tidak ada)"] + list(X.columns),
                index=0
            )

            feats_to_plot = base_feats.copy()
            if extra_feat != "(tidak ada)" and extra_feat not in feats_to_plot:
                feats_to_plot.append(extra_feat)

            for feat in feats_to_plot:
                x_val = float(sample.iloc[0][feat])
                plot_feature_hist_with_value(df, feat, x_value=x_val)

        else:
            st.info("Klik **Prediksi** untuk menampilkan hasil dan grafik.")


st.divider()
st.caption("Model: SVM + StandardScaler | Target: 0=malignant, 1=benign")
