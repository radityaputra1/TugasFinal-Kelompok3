
import streamlit as st
import joblib
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix, roc_curve, auc, classification_report

# ================== PAGE CONFIG ==================
st.set_page_config(
    page_title="Accident Severity Prediction",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ================== LOAD MODEL ==================
@st.cache_resource
def load_model_and_scaler():
    try:
        model = joblib.load("accident_model.pkl")
        feature_cols = joblib.load("feature_columns.pkl")
        scaler = joblib.load("scaler.pkl")
        return model, feature_cols, scaler, True
    except FileNotFoundError:
        return None, None, None, False
    except Exception as e:
        st.error(f"Error loading model or scaler: {str(e)}")
        return None, None, None, False


# ================== STATE INIT ==================
def init_state():
    if "history" not in st.session_state:
        st.session_state.history = []  # list[dict]
    if "last_prediction" not in st.session_state:
        st.session_state.last_prediction = None  # dict
    if "eval_y_true" not in st.session_state:
        st.session_state.eval_y_true = None
    if "eval_y_prob" not in st.session_state:
        st.session_state.eval_y_prob = None


init_state()

model, feature_cols, scaler, model_loaded = load_model_and_scaler()

# ================== HELPERS ==================
def ensure_feature_order(df_encoded: pd.DataFrame, expected_cols: list) -> pd.DataFrame:
    """Ensure all expected columns exist and are in the right order."""
    if not expected_cols:
        return df_encoded

    missing = set(expected_cols) - set(df_encoded.columns)
    for c in missing:
        df_encoded[c] = 0

    # Drop extras and reorder
    return df_encoded.reindex(columns=expected_cols, fill_value=0)


def make_input_frame(num_vehicles, num_casualties, day, weather, collision, light):
    # Numerical features
    numerical_input_df = pd.DataFrame(
        {
            "Number_of_casualties": [num_casualties],
            "Number_of_vehicles_involved": [num_vehicles],
        }
    )

    if model_loaded and scaler is not None:
        numerical_scaled = scaler.transform(numerical_input_df)
        numerical_scaled_df = pd.DataFrame(numerical_scaled, columns=numerical_input_df.columns)
    else:
        numerical_scaled_df = numerical_input_df.copy()

    # Categorical features
    categorical_input_df = pd.DataFrame(
        {
            "Day_of_week": [day],
            "Weather_conditions": [weather],
            "Type_of_collision": [collision],
            "Light_conditions": [light],
        }
    )
    categorical_encoded = pd.get_dummies(categorical_input_df)

    df_input_encoded = pd.concat([numerical_scaled_df, categorical_encoded], axis=1)

    if model_loaded and feature_cols:
        df_input_encoded = ensure_feature_order(df_input_encoded, feature_cols)

    return df_input_encoded


def plot_probability_bar(prob_low, prob_high):
    dfp = pd.DataFrame(
        {"Kategori": ["Risiko Rendah", "Risiko Tinggi"], "Probabilitas (%)": [prob_low, prob_high]}
    )
    fig = px.bar(dfp, x="Kategori", y="Probabilitas (%)", text="Probabilitas (%)")
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_layout(yaxis=dict(range=[0, 100]))
    return fig


def plot_gauge(prob_high):
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=float(prob_high),
            title={"text": "Probabilitas Risiko Tinggi (%)"},
            gauge={"axis": {"range": [0, 100]}},
        )
    )
    fig.update_layout(height=280)
    return fig


def plot_confusion_matrix_plotly(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    labels = ["Risiko Rendah", "Risiko Tinggi"]
    fig = px.imshow(
        cm,
        text_auto=True,
        x=labels,
        y=labels,
        labels={"x": "Predicted", "y": "Actual", "color": "Count"},
    )
    fig.update_layout(title="Confusion Matrix", height=420)
    return fig


def plot_roc_curve_plotly(y_true, y_prob):
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"ROC (AUC={roc_auc:.3f})"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(dash="dash")))

    # Optimal threshold: max(tpr - fpr)
    optimal_idx = int(np.argmax(tpr - fpr))
    optimal_threshold = float(thresholds[optimal_idx])

    fig.add_trace(
        go.Scatter(
            x=[float(fpr[optimal_idx])],
            y=[float(tpr[optimal_idx])],
            mode="markers",
            name=f"Optimal thr={optimal_threshold:.3f}",
        )
    )

    fig.update_layout(
        title="ROC Curve",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        height=420,
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1]),
    )
    return fig, float(roc_auc), optimal_threshold


def generate_sample_predictions_for_eval(model, n_samples=1500, seed=42):
    """
    DEMO evaluasi (karena test-set berlabel tidak tersedia).
    Ini hanya agar ROC/CM/metrics bisa tampil.
    """
    rng = np.random.default_rng(seed)
    n_features = len(feature_cols) if feature_cols else 20
    X_sample = rng.normal(size=(n_samples, n_features))

    y_prob = model.predict_proba(X_sample)[:, 1]
    y_pred_default = (y_prob >= 0.5).astype(int)

    # synthetic "true": flip 30% to simulate noise
    y_true = y_pred_default.copy()
    flip_idx = rng.choice(n_samples, size=int(n_samples * 0.3), replace=False)
    y_true[flip_idx] = 1 - y_true[flip_idx]

    return y_true.astype(int), y_prob.astype(float)


# ================== SIDEBAR ==================
with st.sidebar:
    st.subheader("Informasi Aplikasi")
    st.caption("Masukkan data kecelakaan untuk memprediksi tingkat keparahan.")

    st.divider()

    if model_loaded:
        st.success("✅ Model Loaded")
        st.metric("Jumlah Fitur", len(feature_cols) if feature_cols else 0)
    else:
        st.error("❌ Model Not Found")
        st.info("Pastikan file berikut ada di folder yang sama:")
        st.code("accident_model.pkl\nfeature_columns.pkl\nscaler.pkl", language="text")

    st.divider()
    st.subheader("Riwayat Prediksi")
    st.caption("Dipakai untuk grafik dinamis di tab Analisis Data.")

    if st.session_state.history:
        st.write(f"Total prediksi tersimpan: **{len(st.session_state.history)}**")
        if st.button("Hapus Riwayat Prediksi"):
            st.session_state.history = []
            st.session_state.last_prediction = None
            st.rerun()
    else:
        st.write("Belum ada prediksi.")


# ================== TITLE ==================
st.title("🚨 Accident Severity Prediction")
st.caption("Sistem prediksi tingkat keparahan kecelakaan menggunakan Machine Learning (Logistic Regression).")

# ================== TABS ==================
tab1, tab2, tab3 = st.tabs(["Prediksi", "Analisis Data", "Evaluasi Model"])

# ================== TAB 1: PREDICTION ==================
with tab1:
    if not model_loaded:
        st.warning("Model belum tersedia. Letakkan file model dulu.")
        st.stop()

    st.subheader("Data Input")

    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.markdown("**Informasi Kecelakaan**")
        num_vehicles = st.number_input("Jumlah Kendaraan Terlibat", 1, 10, 2, 1)
        num_casualties = st.number_input("Jumlah Korban", 1, 10, 1, 1)
        day = st.selectbox(
            "Hari Kejadian",
            ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
        )

    with col2:
        st.markdown("**Kondisi Lingkungan**")
        weather = st.selectbox("Kondisi Cuaca", ["Normal", "Raining", "Fog", "Cloudy", "Windy"])
        collision = st.selectbox("Jenis Tabrakan", ["Rear collision", "Head-on", "Side collision", "Other"])
        light = st.selectbox("Kondisi Pencahayaan", ["Daylight", "Darkness-lighted", "Darkness-no lighting"])

    st.divider()
    st.markdown("**Ringkasan Input**")
    df_input = pd.DataFrame(
        {
            "Jumlah Kendaraan": [num_vehicles],
            "Jumlah Korban": [num_casualties],
            "Hari": [day],
            "Cuaca": [weather],
            "Jenis Tabrakan": [collision],
            "Pencahayaan": [light],
        }
    )
    st.dataframe(df_input, use_container_width=True, hide_index=True)

    st.divider()
    if st.button("Prediksi Tingkat Keparahan", type="primary", use_container_width=True):
        X = make_input_frame(num_vehicles, num_casualties, day, weather, collision, light)

        pred = int(model.predict(X)[0])
        prob_high = float(model.predict_proba(X)[0][1]) * 100.0
        prob_low = 100.0 - prob_high

        label = "Serious / Fatal Injury (Risiko Tinggi)" if pred == 1 else "Slight Injury (Risiko Rendah)"
        st.success("Prediksi berhasil dibuat.")

        record = {
            "day": day,
            "weather": weather,
            "collision": collision,
            "light": light,
            "num_vehicles": int(num_vehicles),
            "num_casualties": int(num_casualties),
            "pred_class": int(pred),
            "prob_high": float(prob_high),
            "prob_low": float(prob_low),
        }
        st.session_state.last_prediction = record
        st.session_state.history.append(record)

        st.subheader("Hasil Prediksi")
        st.write(f"**Kelas Prediksi:** {label}")

        c1, c2 = st.columns(2)
        c1.metric("Probabilitas Risiko Tinggi", f"{prob_high:.1f}%")
        c2.metric("Probabilitas Risiko Rendah", f"{prob_low:.1f}%")

        st.markdown("**Visualisasi Probabilitas**")
        st.plotly_chart(plot_probability_bar(prob_low, prob_high), use_container_width=True)

        st.markdown("**Indikator Risiko**")
        st.plotly_chart(plot_gauge(prob_high), use_container_width=True)

        st.info("Tab **Analisis Data** otomatis mengikuti riwayat prediksi yang Anda buat.")

# ================== TAB 2: DATA ANALYSIS (DYNAMIC) ==================
with tab2:
    st.subheader("Analisis Data")

    if not st.session_state.history:
        st.warning("Belum ada riwayat prediksi. Buat minimal 1 prediksi di tab Prediksi.")
    else:
        dfh = pd.DataFrame(st.session_state.history)
        st.caption("Ini ringkasan input & output dari prediksi yang Anda jalankan (bukan dataset asli).")
        st.dataframe(dfh.tail(30), use_container_width=True)

        st.divider()

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Jumlah Prediksi per Hari**")
            day_counts = dfh["day"].value_counts().rename_axis("day").reset_index(name="count")
            fig = px.bar(day_counts, x="day", y="count")
            fig.update_layout(xaxis_title="", yaxis_title="Jumlah")
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            st.markdown("**Rata-rata Probabilitas Risiko Tinggi per Hari**")
            agg = dfh.groupby("day", as_index=False)["prob_high"].mean()
            fig = px.line(agg, x="day", y="prob_high", markers=True)
            fig.update_layout(xaxis_title="", yaxis_title="Prob. Risiko Tinggi (%)", yaxis=dict(range=[0, 100]))
            st.plotly_chart(fig, use_container_width=True)

        st.divider()

        c3, c4 = st.columns(2)
        with c3:
            st.markdown("**Distribusi Cuaca**")
            fig = px.pie(dfh, names="weather")
            st.plotly_chart(fig, use_container_width=True)

        with c4:
            st.markdown("**Distribusi Jenis Tabrakan**")
            fig = px.pie(dfh, names="collision")
            st.plotly_chart(fig, use_container_width=True)

        st.divider()

        st.markdown("**Monitoring Output Model**")
        fig = px.histogram(dfh, x="prob_high", nbins=20)
        fig.update_layout(xaxis_title="Prob. Risiko Tinggi (%)", yaxis_title="Frekuensi")
        st.plotly_chart(fig, use_container_width=True)

# ================== TAB 3: MODEL EVALUATION (DYNAMIC THRESHOLD) ==================
with tab3:
    st.subheader("Evaluasi Model")

    if not model_loaded:
        st.warning("Model tidak ditemukan. Tidak dapat melakukan evaluasi.")
        st.stop()

    # Generate once per session to keep stable
    if st.session_state.eval_y_true is None or st.session_state.eval_y_prob is None:
        y_true, y_prob = generate_sample_predictions_for_eval(model, n_samples=1500, seed=42)
        st.session_state.eval_y_true = y_true
        st.session_state.eval_y_prob = y_prob

    y_true = st.session_state.eval_y_true
    y_prob = st.session_state.eval_y_prob

    # Slider untuk menentukan threshold dinamis
    threshold = st.slider(
        "Pilih Threshold untuk Prediksi",
        min_value=0.0,
        max_value=1.0,
        value=0.5,  # Nilai default threshold
        step=0.01,
    )

    # Hitung prediksi berdasarkan threshold yang dipilih
    y_pred = (y_prob >= threshold).astype(int)

    st.markdown("### Ringkasan Metrik (Threshold Aktif)")

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    total = cm.sum()

    accuracy = (tp + tn) / total if total else 0
    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0
    specificity = tn / (tn + fp) if (tn + fp) else 0
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accuracy", f"{accuracy:.3f}")
    c2.metric("Precision", f"{precision:.3f}")
    c3.metric("Recall", f"{recall:.3f}")
    c4.metric("Specificity", f"{specificity:.3f}")
    c5.metric("F1", f"{f1:.3f}")

    st.divider()
    st.markdown("### Confusion Matrix")
    st.plotly_chart(plot_confusion_matrix_plotly(y_true, y_pred), use_container_width=True)

    st.markdown("**Detail Confusion Matrix**")
    st.dataframe(
        pd.DataFrame(
            {
                "": ["Actual Rendah", "Actual Tinggi"],
                "Pred Rendah": [int(tn), int(fn)],
                "Pred Tinggi": [int(fp), int(tp)],
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.divider()
    st.markdown("### ROC Curve")
    fig_roc, roc_auc, optimal_threshold = plot_roc_curve_plotly(y_true, y_prob)
    st.plotly_chart(fig_roc, use_container_width=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("ROC AUC", f"{roc_auc:.3f}")
    c2.metric("Optimal Threshold (Demo)", f"{optimal_threshold:.3f}")
    c3.metric("Threshold Aktif", f"{threshold:.2f}")  # Menampilkan threshold yang dipilih oleh pengguna

    st.divider()
    st.markdown("### Classification Report")
    rep = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    rep_df = pd.DataFrame(rep).transpose()
    st.dataframe(rep_df, use_container_width=True)

    st.divider()
    st.markdown("### Monitoring Prediksi Terakhir (dari Tab Prediksi)")
    if st.session_state.last_prediction is None:
        st.info("Belum ada prediksi terakhir.")
    else:
        lp = st.session_state.last_prediction
        st.write("Ringkasan prediksi terakhir (bukan evaluasi akurasi karena tidak ada label aktual):")
        st.json(
            {
                "day": lp["day"],
                "weather": lp["weather"],
                "collision": lp["collision"],
                "light": lp["light"],
                "num_vehicles": lp["num_vehicles"],
                "num_casualties": lp["num_casualties"],
                "pred_class": lp["pred_class"],
                "prob_high": round(lp["prob_high"], 2),
                "prob_low": round(lp["prob_low"], 2),
            }
        )
quit()