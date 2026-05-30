import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import seaborn as sns
import io
import csv
import warnings
from datetime import datetime
warnings.filterwarnings("ignore")

from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    silhouette_score
)
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from scipy import stats

st.set_page_config(
    page_title="NIDS — Network Intelligence Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

PLOTLY_TEMPLATE = "plotly_dark"
ACCENT = "#00ff41"
ACCENT2 = "#0ff"
DANGER = "#ff4b4b"
WARN = "#ffa500"
INFO = "#1e90ff"

# ─── Session state ────────────────────────────────────────────────────────────
def _init_state():
    defaults = {
        "raw_df": None,
        "proc_df": None,
        "dataset_type": None,
        "label_col": None,
        "feature_cols": [],
        "dt_model": None,
        "dt_results": None,
        "kmeans_labels": None,
        "dbscan_labels": None,
        "alerts": [],
        "report_rows": [],
        "encoders": {},
        "scaler": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()

# ─── Helpers ──────────────────────────────────────────────────────────────────
NSL_KDD_COLS = [
    "duration","protocol_type","service","flag","src_bytes","dst_bytes",
    "land","wrong_fragment","urgent","hot","num_failed_logins","logged_in",
    "num_compromised","root_shell","su_attempted","num_root","num_file_creations",
    "num_shells","num_access_files","num_outbound_cmds","is_host_login",
    "is_guest_login","count","srv_count","serror_rate","srv_serror_rate",
    "rerror_rate","srv_rerror_rate","same_srv_rate","diff_srv_rate",
    "srv_diff_host_rate","dst_host_count","dst_host_srv_count",
    "dst_host_same_srv_rate","dst_host_diff_srv_rate","dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate","dst_host_serror_rate","dst_host_srv_serror_rate",
    "dst_host_rerror_rate","dst_host_srv_rerror_rate","label","difficulty"
]

UNSW_COLS = [
    "id","dur","proto","service","state","spkts","dpkts","sbytes","dbytes",
    "rate","sttl","dttl","sload","dload","sloss","dloss","sinpkt","dinpkt",
    "sjit","djit","swin","stcpb","dtcpb","dwin","tcprtt","synack","ackdat",
    "smean","dmean","trans_depth","response_body_len","ct_srv_src","ct_state_ttl",
    "ct_dst_ltm","ct_src_dport_ltm","ct_dst_sport_ltm","ct_dst_src_ltm",
    "is_ftp_login","ct_ftp_cmd","ct_flw_http_mthd","ct_src_ltm","ct_srv_dst",
    "is_sm_ips_ports","attack_cat","label"
]

def detect_dataset(df):
    cols_lower = [str(c).lower() for c in df.columns]
    if "difficulty" in cols_lower or "num_failed_logins" in cols_lower:
        return "NSL-KDD"
    if "attack_cat" in cols_lower or "sinpkt" in cols_lower or "sjit" in cols_lower:
        return "UNSW-NB15"
    if "protocol_type" in cols_lower or "src_bytes" in cols_lower:
        return "NSL-KDD"
    if len(df.columns) in (41, 42, 43):
        return "NSL-KDD"
    if len(df.columns) >= 40:
        return "UNSW-NB15"
    return "Unknown"

def get_label_col(df, dtype):
    if dtype == "NSL-KDD":
        candidates = ["label"]
    else:
        candidates = ["label"]
    for c in df.columns:
        if str(c).lower() in candidates:
            return c
    return None

def preprocess(df, dtype):
    df = df.copy()

    # Reassign column names only when NSL-KDD was loaded without headers (int indices)
    if dtype == "NSL-KDD" and df.columns.dtype == "int64":
        n = min(len(NSL_KDD_COLS), len(df.columns))
        df.columns = NSL_KDD_COLS[:n]

    label_col = get_label_col(df, dtype)

    # Drop irrelevant / non-feature columns
    drop_cols = []
    if dtype == "NSL-KDD":
        drop_cols = [c for c in ["difficulty"] if c in df.columns]
    if dtype == "UNSW-NB15":
        drop_cols = [c for c in ["id", "attack_cat"]
                     if c in df.columns and c != label_col]

    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)

    # Missing values
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    # include both object and pyarrow-backed string dtypes
    cat_cols = [
        c for c in df.columns
        if not pd.api.types.is_numeric_dtype(df[c])
    ]
    if label_col in num_cols:
        num_cols.remove(label_col)
    if label_col in cat_cols:
        cat_cols.remove(label_col)

    if num_cols:
        imp_num = SimpleImputer(strategy="median")
        df[num_cols] = imp_num.fit_transform(df[num_cols])

    if cat_cols:
        imp_cat = SimpleImputer(strategy="most_frequent")
        df[cat_cols] = imp_cat.fit_transform(df[cat_cols])

    # Encode categoricals
    encoders = {}
    for c in cat_cols:
        le = LabelEncoder()
        df[c] = le.fit_transform(df[c].astype(str))
        encoders[c] = le

    # Encode label if not numeric (handles object AND pyarrow-backed string dtypes)
    if label_col and not pd.api.types.is_numeric_dtype(df[label_col]):
        le_label = LabelEncoder()
        df[label_col] = le_label.fit_transform(df[label_col].astype(str))
        encoders[label_col] = le_label

    feature_cols = [c for c in df.columns if c != label_col]

    # Scale
    scaler = StandardScaler()
    df_scaled = df.copy()
    df_scaled[feature_cols] = scaler.fit_transform(df[feature_cols])

    st.session_state["encoders"] = encoders
    st.session_state["scaler"] = scaler
    st.session_state["label_col"] = label_col
    st.session_state["feature_cols"] = feature_cols

    return df_scaled

def risk_score(prob_attack):
    if prob_attack >= 0.85:
        return "CRITICAL", DANGER
    if prob_attack >= 0.60:
        return "HIGH", "#ff6b35"
    if prob_attack >= 0.35:
        return "MEDIUM", WARN
    return "LOW", ACCENT

def metric_card(col, title, value, delta=None, color=ACCENT):
    col.markdown(
        f"""
        <div style="background:#0d1117;border:1px solid {color};border-radius:8px;
                    padding:16px;text-align:center;">
            <div style="color:#8b949e;font-size:12px;letter-spacing:1px;">{title}</div>
            <div style="color:{color};font-size:28px;font-weight:700;margin:4px 0;">{value}</div>
            {"<div style='color:#8b949e;font-size:11px;'>"+str(delta)+"</div>" if delta else ""}
        </div>
        """,
        unsafe_allow_html=True,
    )

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        "<h2 style='color:#00ff41;letter-spacing:2px;'>🛡️ NIDS</h2>"
        "<p style='color:#8b949e;font-size:11px;margin-top:-10px;'>Network Intelligence Dashboard</p>",
        unsafe_allow_html=True,
    )
    st.divider()
    page = st.radio(
        "Navigation",
        [
            "🏠  Overview",
            "📂  Data Upload",
            "🔬  Preprocessing",
            "📊  Exploratory Analysis",
            "🤖  Intrusion Detection",
            "🔵  Clustering",
            "📈  Data Drift",
            "🌐  Network Intelligence",
            "🚨  Alert Management",
                "📄  Reports & Export",
        ],
        label_visibility="collapsed",
    )
    st.divider()

    if st.session_state["raw_df"] is not None:
        df_info = st.session_state["raw_df"]
        st.markdown(f"**Dataset:** `{st.session_state['dataset_type']}`")
        st.markdown(f"**Rows:** `{len(df_info):,}`")
        st.markdown(f"**Cols:** `{len(df_info.columns)}`")
        if st.session_state["proc_df"] is not None:
            st.markdown("**Status:** ✅ Processed")
        else:
            st.markdown("**Status:** ⚠️ Raw")
    else:
        st.markdown("*No dataset loaded.*")

    st.divider()
    st.caption(f"Last refresh: {datetime.now().strftime('%H:%M:%S')}")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: Overview
# ─────────────────────────────────────────────────────────────────────────────
if page == "🏠  Overview":
    st.markdown(
        "<h1 style='color:#00ff41;'>Network Intrusion Detection System</h1>"
        "<p style='color:#8b949e;'>AI-powered SOC dashboard for real-time threat detection, "
        "network intelligence, and infrastructure analytics.</p>",
        unsafe_allow_html=True,
    )
    st.divider()

    c1, c2, c3, c4 = st.columns(4)
    proc_df = st.session_state["proc_df"]
    raw_df = st.session_state["raw_df"]

    if raw_df is not None:
        total = len(raw_df)
        label_col = st.session_state["label_col"]
        if proc_df is not None and label_col and label_col in proc_df.columns:
            attacks = int((proc_df[label_col] != 0).sum())
            normal = total - attacks
            atk_pct = attacks / total * 100
        else:
            attacks = normal = 0
            atk_pct = 0.0
    else:
        total = attacks = normal = 0
        atk_pct = 0.0

    metric_card(c1, "TOTAL RECORDS", f"{total:,}")
    metric_card(c2, "ATTACK EVENTS", f"{attacks:,}", color=DANGER)
    metric_card(c3, "NORMAL TRAFFIC", f"{normal:,}", color=ACCENT)
    metric_card(c4, "ATTACK RATE", f"{atk_pct:.1f}%", color=WARN)

    st.markdown("---")
    st.subheader("Platform Capabilities")
    caps = [
        ("📂", "Multi-format Upload", "NSL-KDD & UNSW-NB15 auto-detection"),
        ("🔬", "Preprocessing Pipeline", "Imputation, encoding, scaling"),
        ("📊", "Exploratory Analysis", "Distributions, correlations, heatmaps"),
        ("🤖", "Decision Tree Detector", "Supervised intrusion classification"),
        ("🔵", "KMeans + DBSCAN", "Unsupervised traffic clustering"),
        ("📈", "Drift Detection", "Statistical data distribution analysis"),
        ("🌐", "Network Intelligence", "Protocol & traffic pattern analytics"),
        ("🚨", "Alert Management", "Severity scoring, rule-based alerts"),
        ("📄", "CSV Export", "Full report generation"),
    ]
    rows = [caps[i:i+5] for i in range(0, len(caps), 5)]
    for row in rows:
        cols = st.columns(len(row))
        for col, (icon, title, desc) in zip(cols, row):
            col.markdown(
                f"""<div style="background:#0d1117;border:1px solid #21262d;
                border-radius:8px;padding:14px;text-align:center;">
                <div style="font-size:28px;">{icon}</div>
                <div style="color:#00ff41;font-size:13px;font-weight:600;">{title}</div>
                <div style="color:#8b949e;font-size:11px;">{desc}</div></div>""",
                unsafe_allow_html=True,
            )

    if raw_df is None:
        st.info("👉 Navigate to **Data Upload** to get started.")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: Data Upload
# ─────────────────────────────────────────────────────────────────────────────
elif page == "📂  Data Upload":
    st.header("Dataset Upload")
    st.markdown("Upload an **NSL-KDD** or **UNSW-NB15** CSV dataset. "
                "The system will auto-detect the format.")

    uploaded = st.file_uploader(
        "Drop CSV file here", type=["csv"], help="NSL-KDD or UNSW-NB15 format"
    )

    if uploaded:
        with st.spinner("Reading dataset…"):
            try:
                raw_bytes = uploaded.read()
                # Try with header row first (both NSL-KDD and UNSW-NB15 supply headers)
                df = pd.read_csv(io.BytesIO(raw_bytes), header=0, encoding="utf-8-sig")
                dtype = detect_dataset(df)

                # If detection still fails, try without header (legacy headerless NSL-KDD)
                if dtype == "Unknown":
                    df_nh = pd.read_csv(io.BytesIO(raw_bytes), header=None)
                    dtype_nh = detect_dataset(df_nh)
                    if dtype_nh != "Unknown":
                        df, dtype = df_nh, dtype_nh

                # For headerless NSL-KDD, assign canonical column names
                if dtype == "NSL-KDD" and df.columns.dtype != object:
                    n = min(len(NSL_KDD_COLS), len(df.columns))
                    df.columns = NSL_KDD_COLS[:n]

                st.session_state["raw_df"] = df
                st.session_state["dataset_type"] = dtype
                st.session_state["proc_df"] = None
                st.session_state["label_col"] = None
                st.session_state["dt_results"] = None
                st.session_state["kmeans_labels"] = None
                st.session_state["dbscan_labels"] = None
                st.session_state["alerts"] = []

                st.success(f"✅ Loaded **{len(df):,}** rows × **{len(df.columns)}** columns")
            except Exception as e:
                st.error(f"Error reading file: {e}")

    if st.session_state["raw_df"] is not None:
        df = st.session_state["raw_df"]
        dtype = st.session_state["dataset_type"]

        c1, c2, c3 = st.columns(3)
        badge_color = ACCENT if dtype != "Unknown" else WARN
        c1.markdown(
            f"<div style='background:#0d1117;border:1px solid {badge_color};"
            f"border-radius:6px;padding:10px;text-align:center;'>"
            f"<div style='color:#8b949e;font-size:11px;'>DATASET TYPE</div>"
            f"<div style='color:{badge_color};font-size:20px;font-weight:700;'>{dtype}</div></div>",
            unsafe_allow_html=True,
        )
        metric_card(c2, "ROWS", f"{len(df):,}")
        metric_card(c3, "COLUMNS", str(len(df.columns)))

        st.subheader("Data Preview")
        st.dataframe(df.head(20), use_container_width=True)

        st.subheader("Column Overview")
        info = pd.DataFrame({
            "dtype": df.dtypes.astype(str),
            "non_null": df.notnull().sum(),
            "null_pct": (df.isnull().mean() * 100).round(2),
            "unique": df.nunique(),
        })
        st.dataframe(info, use_container_width=True)

        null_pct = df.isnull().mean() * 100
        if null_pct.max() > 0:
            fig = px.bar(
                x=null_pct[null_pct > 0].index,
                y=null_pct[null_pct > 0].values,
                title="Missing Value % by Column",
                labels={"x": "Column", "y": "Missing %"},
                template=PLOTLY_TEMPLATE,
                color_discrete_sequence=[WARN],
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.success("No missing values detected.")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: Preprocessing
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🔬  Preprocessing":
    st.header("Data Preprocessing Pipeline")

    if st.session_state["raw_df"] is None:
        st.warning("Upload a dataset first.")
        st.stop()

    df = st.session_state["raw_df"]
    dtype = st.session_state["dataset_type"]

    with st.expander("Pipeline Configuration", expanded=True):
        c1, c2 = st.columns(2)
        impute_strategy = c1.selectbox("Numeric Imputation", ["median", "mean", "constant"])
        scale_method = c2.selectbox("Scaling Method", ["StandardScaler", "MinMaxScaler"])
        sample_n = st.slider(
            "Sample size (0 = all)", 0, min(len(df), 50_000), 0, step=1000,
            help="Downsample for speed"
        )

    if st.button("▶  Run Preprocessing Pipeline", type="primary"):
        with st.spinner("Preprocessing…"):
            proc = preprocess(df, dtype)
            if sample_n > 0:
                proc = proc.sample(n=min(sample_n, len(proc)), random_state=42).reset_index(drop=True)
            if scale_method == "MinMaxScaler":
                feat = st.session_state["feature_cols"]
                sc = MinMaxScaler()
                proc[feat] = sc.fit_transform(proc[feat])
                st.session_state["scaler"] = sc
            st.session_state["proc_df"] = proc
        st.success(f"✅ Preprocessing complete — {len(proc):,} rows ready.")

    if st.session_state["proc_df"] is not None:
        proc = st.session_state["proc_df"]
        st.subheader("Processed Data Preview")
        st.dataframe(proc.head(10), use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Feature Statistics")
            st.dataframe(proc[st.session_state["feature_cols"]].describe().T.round(4),
                         use_container_width=True)
        with col2:
            label_col = st.session_state["label_col"]
            if label_col and label_col in proc.columns:
                vc = proc[label_col].value_counts()
                fig = px.pie(
                    values=vc.values, names=vc.index.astype(str),
                    title="Label Distribution", template=PLOTLY_TEMPLATE,
                    color_discrete_sequence=px.colors.sequential.Plasma_r,
                )
                st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: EDA
# ─────────────────────────────────────────────────────────────────────────────
elif page == "📊  Exploratory Analysis":
    st.header("Exploratory Data Analysis")

    proc = st.session_state["proc_df"]
    if proc is None:
        st.warning("Run preprocessing first.")
        st.stop()

    label_col = st.session_state["label_col"]
    feature_cols = st.session_state["feature_cols"]

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Distributions", "Correlation Heatmap", "Feature Importance", "Class Balance"]
    )

    with tab1:
        feat = st.selectbox("Select feature", feature_cols, key="eda_feat")
        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(
                proc, x=feat, color=label_col if label_col else None,
                title=f"Distribution: {feat}", template=PLOTLY_TEMPLATE,
                barmode="overlay", opacity=0.7,
                color_discrete_sequence=px.colors.qualitative.Vivid,
            )
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig2 = px.box(
                proc, y=feat, color=label_col if label_col else None,
                title=f"Box Plot: {feat}", template=PLOTLY_TEMPLATE,
                color_discrete_sequence=px.colors.qualitative.Vivid,
            )
            st.plotly_chart(fig2, use_container_width=True)

    with tab2:
        st.subheader("Correlation Heatmap")
        max_feats = st.slider("Max features in heatmap", 5, min(40, len(feature_cols)), 20)
        top_feats = feature_cols[:max_feats]
        corr = proc[top_feats].corr()
        fig = px.imshow(
            corr, text_auto=".1f", aspect="auto",
            color_continuous_scale="RdBu_r", title="Feature Correlation Matrix",
            template=PLOTLY_TEMPLATE,
        )
        fig.update_layout(height=600)
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.subheader("Feature Variance Ranking")
        var_ser = proc[feature_cols].var().sort_values(ascending=False).head(30)
        fig = px.bar(
            x=var_ser.index, y=var_ser.values,
            title="Top Features by Variance", template=PLOTLY_TEMPLATE,
            color=var_ser.values, color_continuous_scale="Plasma",
            labels={"x": "Feature", "y": "Variance"},
        )
        st.plotly_chart(fig, use_container_width=True)

        if label_col and label_col in proc.columns:
            st.subheader("Feature vs Label Scatter (PCA)")
            with st.spinner("Computing PCA…"):
                pca = PCA(n_components=2, random_state=42)
                sample = proc.sample(n=min(5000, len(proc)), random_state=42)
                comps = pca.fit_transform(sample[feature_cols])
                fig2 = px.scatter(
                    x=comps[:, 0], y=comps[:, 1],
                    color=sample[label_col].astype(str),
                    title="PCA Projection (2D)", template=PLOTLY_TEMPLATE,
                    labels={"x": "PC1", "y": "PC2"},
                    opacity=0.6,
                )
                st.plotly_chart(fig2, use_container_width=True)

    with tab4:
        if label_col and label_col in proc.columns:
            vc = proc[label_col].value_counts()
            fig = px.bar(
                x=vc.index.astype(str), y=vc.values,
                title="Class Distribution", template=PLOTLY_TEMPLATE,
                color=vc.values, color_continuous_scale="Plasma",
                labels={"x": "Class", "y": "Count"},
            )
            st.plotly_chart(fig, use_container_width=True)

            c1, c2 = st.columns(2)
            metric_card(c1, "CLASSES", str(vc.shape[0]))
            max_class_pct = vc.max() / vc.sum() * 100
            metric_card(c2, "IMBALANCE RATIO",
                        f"{vc.max()}/{vc.min()}",
                        delta=f"Dominant class: {max_class_pct:.1f}%",
                        color=WARN if max_class_pct > 70 else ACCENT)
        else:
            st.info("No label column available.")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: Intrusion Detection
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🤖  Intrusion Detection":
    st.header("Intrusion Detection — Decision Tree Classifier")

    proc = st.session_state["proc_df"]
    if proc is None:
        st.warning("Run preprocessing first.")
        st.stop()

    label_col = st.session_state["label_col"]
    feature_cols = st.session_state["feature_cols"]

    if not label_col or label_col not in proc.columns:
        st.error("No label column found in dataset.")
        st.stop()

    with st.expander("Model Configuration", expanded=True):
        c1, c2, c3 = st.columns(3)
        max_depth = c1.slider("Max Depth", 3, 30, 10)
        min_samples = c2.slider("Min Samples Split", 2, 50, 10)
        test_size = c3.slider("Test Split %", 10, 40, 20)
        criterion = st.selectbox("Criterion", ["gini", "entropy", "log_loss"])

    if st.button("▶  Train Classifier", type="primary"):
        with st.spinner("Training Decision Tree…"):
            # Build a clean numeric feature matrix — label column is NOT scaled
            raw_proc = st.session_state["proc_df"]
            X = raw_proc[feature_cols].values.astype(np.float64)
            X = np.nan_to_num(X)  # replace any NaN/Inf with 0

            # Label must be integer — handle numeric AND string/pyarrow-backed dtypes
            y_series = raw_proc[label_col]
            if pd.api.types.is_numeric_dtype(y_series):
                y = np.round(y_series.to_numpy(dtype=np.float64, na_value=0)).astype(int)
            else:
                le_tmp = LabelEncoder()
                y = le_tmp.fit_transform(y_series.astype(str))

            # stratify only when every class has enough samples
            unique, counts = np.unique(y, return_counts=True)
            min_count = counts.min()
            do_stratify = (min_count >= 2) and (len(unique) <= 50)

            X_train, X_test, y_train, y_test = train_test_split(
                X, y,
                test_size=test_size / 100,
                random_state=42,
                stratify=y if do_stratify else None,
            )
            clf = DecisionTreeClassifier(
                max_depth=max_depth,
                min_samples_split=min_samples,
                criterion=criterion,
                random_state=42,
            )
            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_test)
            y_proba = clf.predict_proba(X_test)  # shape (n, n_classes)
            classes = clf.classes_

            # Attack probability = 1 - P(normal/0)
            # For binary: use class-1 column; for multi-class: 1 - P(class==0)
            if y_proba.shape[1] == 2:
                proba_attack = y_proba[:, 1]
            else:
                normal_idx = np.where(classes == 0)[0]
                if len(normal_idx) > 0:
                    proba_attack = 1.0 - y_proba[:, normal_idx[0]]
                else:
                    proba_attack = y_proba.max(axis=1)

            acc = accuracy_score(y_test, y_pred)
            report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
            cm = confusion_matrix(y_test, y_pred)
            feat_imp = pd.Series(clf.feature_importances_, index=feature_cols).sort_values(
                ascending=False
            )
            risk_labels = [risk_score(p)[0] for p in proba_attack[:500]]

            st.session_state["dt_model"] = clf
            st.session_state["dt_results"] = {
                "acc": acc, "report": report, "cm": cm,
                "feat_imp": feat_imp, "y_test": y_test, "y_pred": y_pred,
                "proba_attack": proba_attack, "risk_labels": risk_labels,
                "X_test": X_test, "classes": classes,
            }

        # Generate alerts using the standard schema (rule / details / affected)
        alerts = []
        high_risk_idx = np.where(proba_attack > 0.6)[0]
        if len(high_risk_idx) > 0:
            alerts.append({
                "time": datetime.now().strftime("%H:%M:%S"),
                "severity": "HIGH",
                "rule": "ML Detection",
                "details": f"DT classifier flagged {len(high_risk_idx)} records (prob > 0.6)",
                "affected": int(len(high_risk_idx)),
            })
        st.session_state["alerts"] = alerts

        st.success(f"✅ Model trained — Accuracy: **{acc:.4f}**")

    results = st.session_state["dt_results"]
    if results:
        c1, c2, c3, c4 = st.columns(4)
        r = results["report"]
        metric_card(c1, "ACCURACY", f"{results['acc']:.3f}", color=ACCENT)
        avg = r.get("macro avg", {})
        metric_card(c2, "PRECISION", f"{avg.get('precision', 0):.3f}", color=INFO)
        metric_card(c3, "RECALL", f"{avg.get('recall', 0):.3f}", color=INFO)
        metric_card(c4, "F1 SCORE", f"{avg.get('f1-score', 0):.3f}", color=ACCENT2)

        st.markdown("---")
        tab1, tab2, tab3, tab4 = st.tabs(
            ["Confusion Matrix", "Feature Importance", "Risk Distribution", "Classification Report"]
        )

        with tab1:
            cm = results["cm"]
            labels = sorted(list(set(results["y_test"])))
            fig = px.imshow(
                cm, text_auto=True, color_continuous_scale="Blues",
                title="Confusion Matrix", template=PLOTLY_TEMPLATE,
                labels={"x": "Predicted", "y": "Actual"},
                x=[str(l) for l in labels], y=[str(l) for l in labels],
            )
            st.plotly_chart(fig, use_container_width=True)

        with tab2:
            fi = results["feat_imp"].head(20)
            fig = px.bar(
                x=fi.values, y=fi.index, orientation="h",
                title="Top 20 Feature Importances", template=PLOTLY_TEMPLATE,
                color=fi.values, color_continuous_scale="Plasma",
                labels={"x": "Importance", "y": "Feature"},
            )
            fig.update_layout(yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig, use_container_width=True)

        with tab3:
            proba = results["proba_attack"]
            risk_counts = pd.Series(results["risk_labels"]).value_counts()
            c1, c2 = st.columns(2)
            with c1:
                fig = px.histogram(
                    x=proba, nbins=50,
                    title="Attack Probability Distribution",
                    template=PLOTLY_TEMPLATE, color_discrete_sequence=[ACCENT],
                    labels={"x": "P(Attack)"},
                )
                st.plotly_chart(fig, use_container_width=True)
            with c2:
                colors = {
                    "LOW": ACCENT, "MEDIUM": WARN,
                    "HIGH": "#ff6b35", "CRITICAL": DANGER,
                }
                fig2 = px.pie(
                    values=risk_counts.values,
                    names=risk_counts.index,
                    title="Risk Level Distribution",
                    template=PLOTLY_TEMPLATE,
                    color=risk_counts.index,
                    color_discrete_map=colors,
                )
                st.plotly_chart(fig2, use_container_width=True)

        with tab4:
            rpt_df = pd.DataFrame(results["report"]).T.round(3)
            st.dataframe(rpt_df, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: Clustering
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🔵  Clustering":
    st.header("Traffic Clustering — KMeans & DBSCAN")

    proc = st.session_state["proc_df"]
    if proc is None:
        st.warning("Run preprocessing first.")
        st.stop()

    feature_cols = st.session_state["feature_cols"]
    label_col = st.session_state["label_col"]

    st.markdown("Cluster network traffic using unsupervised learning to discover hidden patterns.")

    sample_size = st.slider("Sample size for clustering", 500, min(10_000, len(proc)), 3000, step=500)
    sample = proc.sample(n=sample_size, random_state=42).reset_index(drop=True)
    X = sample[feature_cols].values

    with st.spinner("Computing 2D PCA projection…"):
        pca = PCA(n_components=2, random_state=42)
        X2d = pca.fit_transform(X)

    tab1, tab2 = st.tabs(["KMeans", "DBSCAN"])

    with tab1:
        c1, c2 = st.columns(2)
        k = c1.slider("Number of clusters (K)", 2, 15, 5)
        km_init = c2.selectbox("Initialization", ["k-means++", "random"])

        if st.button("▶  Run KMeans", key="km_btn", type="primary"):
            with st.spinner("Running KMeans…"):
                km = KMeans(n_clusters=k, init=km_init, n_init=10, random_state=42)
                labels = km.fit_predict(X)
                sil = silhouette_score(X, labels) if k > 1 else 0
                st.session_state["kmeans_labels"] = labels

            c1, c2 = st.columns(2)
            metric_card(c1, "CLUSTERS", str(k))
            metric_card(c2, "SILHOUETTE SCORE", f"{sil:.4f}",
                        color=ACCENT if sil > 0.3 else WARN)

            fig = px.scatter(
                x=X2d[:, 0], y=X2d[:, 1], color=labels.astype(str),
                title=f"KMeans Clustering (K={k}) — PCA 2D",
                template=PLOTLY_TEMPLATE, opacity=0.7,
                labels={"x": "PC1", "y": "PC2", "color": "Cluster"},
            )
            st.plotly_chart(fig, use_container_width=True)

            # Elbow plot
            with st.spinner("Computing elbow curve…"):
                inertias = []
                ks = range(2, min(12, sample_size))
                for ki in ks:
                    inertias.append(
                        KMeans(n_clusters=ki, n_init=5, random_state=42).fit(X).inertia_
                    )
            fig2 = px.line(
                x=list(ks), y=inertias, markers=True,
                title="Elbow Curve", template=PLOTLY_TEMPLATE,
                labels={"x": "K", "y": "Inertia"},
            )
            st.plotly_chart(fig2, use_container_width=True)

        elif st.session_state["kmeans_labels"] is not None:
            labels = st.session_state["kmeans_labels"]
            fig = px.scatter(
                x=X2d[:, 0], y=X2d[:, 1], color=labels.astype(str),
                title="KMeans Clustering — PCA 2D",
                template=PLOTLY_TEMPLATE, opacity=0.7,
            )
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        c1, c2 = st.columns(2)
        eps = c1.slider("Epsilon (eps)", 0.1, 5.0, 0.5, 0.1)
        min_s = c2.slider("Min Samples", 2, 50, 5)

        if st.button("▶  Run DBSCAN", key="db_btn", type="primary"):
            with st.spinner("Running DBSCAN…"):
                db = DBSCAN(eps=eps, min_samples=min_s)
                labels = db.fit_predict(X)
                n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
                noise = int((labels == -1).sum())
                st.session_state["dbscan_labels"] = labels

            c1, c2, c3 = st.columns(3)
            metric_card(c1, "CLUSTERS FOUND", str(n_clusters))
            metric_card(c2, "NOISE POINTS", str(noise), color=WARN)
            metric_card(c3, "COVERAGE", f"{100*(1-noise/len(labels)):.1f}%")

            label_str = np.where(labels == -1, "Noise", labels.astype(str))
            fig = px.scatter(
                x=X2d[:, 0], y=X2d[:, 1], color=label_str,
                title=f"DBSCAN Clustering (eps={eps}, min_samples={min_s})",
                template=PLOTLY_TEMPLATE, opacity=0.7,
                labels={"x": "PC1", "y": "PC2", "color": "Cluster"},
            )
            st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: Data Drift
# ─────────────────────────────────────────────────────────────────────────────
elif page == "📈  Data Drift":
    st.header("Data Drift Detection")
    st.markdown(
        "Compare the statistical distribution of features between two subsets of the dataset "
        "to detect concept drift or data quality changes."
    )

    proc = st.session_state["proc_df"]
    if proc is None:
        st.warning("Run preprocessing first.")
        st.stop()

    feature_cols = st.session_state["feature_cols"]
    label_col = st.session_state["label_col"]

    split_method = st.radio(
        "Split strategy", ["First half vs Second half", "Random 50/50", "By label"]
    )

    if split_method == "First half vs Second half":
        mid = len(proc) // 2
        ref = proc.iloc[:mid]
        cur = proc.iloc[mid:]
    elif split_method == "Random 50/50":
        ref = proc.sample(frac=0.5, random_state=42)
        cur = proc.drop(ref.index)
    else:
        if label_col and label_col in proc.columns:
            classes = proc[label_col].unique()
            if len(classes) >= 2:
                ref = proc[proc[label_col] == classes[0]]
                cur = proc[proc[label_col] == classes[1]]
            else:
                ref, cur = proc.iloc[:len(proc)//2], proc.iloc[len(proc)//2:]
        else:
            ref, cur = proc.iloc[:len(proc)//2], proc.iloc[len(proc)//2:]

    st.write(f"Reference: `{len(ref):,}` rows | Current: `{len(cur):,}` rows")

    if st.button("▶  Run Drift Analysis", type="primary"):
        with st.spinner("Running KS tests…"):
            results = []
            for feat in feature_cols[:40]:
                try:
                    stat, p = stats.ks_2samp(ref[feat].dropna(), cur[feat].dropna())
                    drift = p < 0.05
                    results.append({
                        "feature": feat,
                        "ks_stat": round(stat, 4),
                        "p_value": round(p, 6),
                        "drift": "⚠️ DRIFT" if drift else "✅ Stable",
                        "drift_flag": drift,
                    })
                except Exception:
                    pass

        drift_df = pd.DataFrame(results)
        n_drift = drift_df["drift_flag"].sum()
        total = len(drift_df)

        c1, c2, c3 = st.columns(3)
        metric_card(c1, "FEATURES TESTED", str(total))
        metric_card(c2, "DRIFTED FEATURES", str(int(n_drift)),
                    color=DANGER if n_drift > total * 0.3 else WARN)
        metric_card(c3, "DRIFT RATE", f"{n_drift/total*100:.1f}%",
                    color=DANGER if n_drift > total * 0.3 else ACCENT)

        fig = px.bar(
            drift_df.sort_values("ks_stat", ascending=False).head(25),
            x="feature", y="ks_stat",
            color="drift_flag",
            title="KS Statistic by Feature (Top 25)",
            template=PLOTLY_TEMPLATE,
            labels={"ks_stat": "KS Stat", "drift_flag": "Drift"},
            color_discrete_map={True: DANGER, False: ACCENT},
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Drift Results Table")
        st.dataframe(
            drift_df[["feature", "ks_stat", "p_value", "drift"]].sort_values(
                "ks_stat", ascending=False
            ),
            use_container_width=True,
        )

        # Distribution comparison for top drifted feature
        if n_drift > 0:
            top_feat = drift_df[drift_df["drift_flag"]].sort_values("ks_stat", ascending=False).iloc[0]["feature"]
            st.subheader(f"Distribution Comparison: {top_feat}")
            fig2 = go.Figure()
            fig2.add_trace(go.Histogram(
                x=ref[top_feat], name="Reference", opacity=0.7,
                marker_color=INFO, nbinsx=50
            ))
            fig2.add_trace(go.Histogram(
                x=cur[top_feat], name="Current", opacity=0.7,
                marker_color=DANGER, nbinsx=50
            ))
            fig2.update_layout(
                barmode="overlay", template=PLOTLY_TEMPLATE,
                title=f"Distribution Shift: {top_feat}",
            )
            st.plotly_chart(fig2, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: Network Intelligence
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🌐  Network Intelligence":
    st.header("Network Usage Intelligence")

    proc = st.session_state["proc_df"]
    raw = st.session_state["raw_df"]
    if proc is None or raw is None:
        st.warning("Upload and preprocess a dataset first.")
        st.stop()

    feature_cols = st.session_state["feature_cols"]
    label_col = st.session_state["label_col"]
    dtype = st.session_state["dataset_type"]

    tab1, tab2, tab3 = st.tabs(
        ["Traffic Overview", "Protocol Analysis", "Traffic Complexity"]
    )

    with tab1:
        st.subheader("Byte Transfer Analysis")

        byte_cols = [c for c in raw.columns if "byte" in c.lower() or "bytes" in c.lower()]
        if byte_cols:
            top2 = byte_cols[:2]
            c1, c2 = st.columns(2)
            with c1:
                fig = px.histogram(
                    raw, x=top2[0], template=PLOTLY_TEMPLATE,
                    title=f"Distribution: {top2[0]}",
                    color_discrete_sequence=[ACCENT],
                    log_y=True,
                )
                st.plotly_chart(fig, use_container_width=True)
            if len(top2) > 1:
                with c2:
                    fig = px.scatter(
                        raw.sample(min(3000, len(raw))),
                        x=top2[0], y=top2[1],
                        color=label_col if label_col and label_col in raw.columns else None,
                        template=PLOTLY_TEMPLATE,
                        title=f"{top2[0]} vs {top2[1]}",
                        opacity=0.5,
                    )
                    st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No byte columns found for traffic analysis.")

        # Top stats
        num_feats = proc[feature_cols[:10]]
        c1, c2 = st.columns(2)
        with c1:
            fig = px.box(
                proc[feature_cols[:8]].sample(min(2000, len(proc))),
                template=PLOTLY_TEMPLATE, title="Feature Box Plots (Top 8)",
            )
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.subheader("Protocol & Service Distribution")
        cat_cols = [c for c in raw.columns
                    if raw[c].dtype == object and c not in [label_col, "attack_cat"]]
        if cat_cols:
            sel = st.selectbox("Categorical feature", cat_cols)
            vc = raw[sel].value_counts().head(20)
            fig = px.bar(
                x=vc.index, y=vc.values,
                title=f"Top Values: {sel}", template=PLOTLY_TEMPLATE,
                color=vc.values, color_continuous_scale="Viridis",
                labels={"x": sel, "y": "Count"},
            )
            st.plotly_chart(fig, use_container_width=True)

            if label_col and label_col in raw.columns:
                ct = pd.crosstab(raw[sel], raw[label_col])
                fig2 = px.imshow(
                    ct, title=f"{sel} × Label", template=PLOTLY_TEMPLATE,
                    color_continuous_scale="Blues", text_auto=True,
                )
                st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("No categorical columns available for protocol analysis.")

    with tab3:
        st.subheader("Traffic Complexity Scoring")
        with st.spinner("Computing complexity scores…"):
            scores = traffic_complexity(proc, feature_cols)

        fig = px.histogram(
            x=scores, nbins=60, title="Traffic Complexity Score Distribution",
            template=PLOTLY_TEMPLATE, color_discrete_sequence=[ACCENT2],
            labels={"x": "Complexity Score"},
        )
        st.plotly_chart(fig, use_container_width=True)

        thresholds = [scores.quantile(0.75), scores.quantile(0.90), scores.quantile(0.99)]
        c1, c2, c3 = st.columns(3)
        metric_card(c1, "75th PERCENTILE", f"{thresholds[0]:.3f}", color=ACCENT)
        metric_card(c2, "90th PERCENTILE", f"{thresholds[1]:.3f}", color=WARN)
        metric_card(c3, "99th PERCENTILE", f"{thresholds[2]:.3f}", color=DANGER)

        high_complex = (scores > thresholds[1]).sum()
        st.info(
            f"**{high_complex:,}** records ({high_complex/len(scores)*100:.1f}%) "
            f"exceed the 90th-percentile complexity threshold."
        )

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: Alert Management
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🚨  Alert Management":
    st.header("Intelligent Alert Management")

    proc = st.session_state["proc_df"]
    if proc is None:
        st.warning("Run preprocessing first.")
        st.stop()

    feature_cols = st.session_state["feature_cols"]
    label_col = st.session_state["label_col"]

    with st.expander("Alert Rule Configuration", expanded=True):
        c1, c2 = st.columns(2)
        attack_threshold = c1.slider("Attack probability threshold", 0.0, 1.0, 0.6, 0.05)
        complexity_threshold = c2.slider("Complexity score threshold", 0.0, 10.0, 2.0, 0.1)
        alert_limit = st.slider("Max alerts to display", 10, 500, 100)

    if st.button("▶  Generate Alerts", type="primary"):
        alerts = []
        scores = traffic_complexity(proc, feature_cols)
        high_complex_idx = scores[scores > complexity_threshold].index.tolist()
        if high_complex_idx:
            alerts.append({
                "time": datetime.now().strftime("%H:%M:%S"),
                "severity": "HIGH",
                "rule": "High Complexity",
                "affected": len(high_complex_idx),
                "details": f"Complexity score > {complexity_threshold}",
            })

        if label_col and label_col in proc.columns:
            attack_count = int((proc[label_col] != 0).sum())
            pct = attack_count / len(proc) * 100
            if pct > 20:
                alerts.append({
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "severity": "CRITICAL",
                    "rule": "High Attack Rate",
                    "affected": attack_count,
                    "details": f"Attack rate: {pct:.1f}%",
                })
            elif pct > 5:
                alerts.append({
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "severity": "MEDIUM",
                    "rule": "Elevated Attack Rate",
                    "affected": attack_count,
                    "details": f"Attack rate: {pct:.1f}%",
                })

        dt_results = st.session_state["dt_results"]
        if dt_results:
            proba = dt_results["proba_attack"]
            n_high = int((proba > attack_threshold).sum())
            if n_high > 0:
                alerts.append({
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "severity": "HIGH",
                    "rule": "ML Detection",
                    "affected": n_high,
                    "details": f"DT classifier flagged {n_high} records (prob > {attack_threshold})",
                })

        variance = proc[feature_cols].var()
        anomalous_feats = variance[variance > variance.quantile(0.95)].index.tolist()
        if anomalous_feats:
            alerts.append({
                "time": datetime.now().strftime("%H:%M:%S"),
                "severity": "LOW",
                "rule": "Feature Anomaly",
                "affected": len(anomalous_feats),
                "details": f"High variance in: {', '.join(anomalous_feats[:3])}…",
            })

        st.session_state["alerts"] = alerts

    alerts = st.session_state["alerts"]
    if alerts:
        sev_colors = {
            "CRITICAL": DANGER, "HIGH": "#ff6b35",
            "MEDIUM": WARN, "LOW": ACCENT,
        }
        c1, c2, c3, c4 = st.columns(4)
        counts = {s: sum(1 for a in alerts if a["severity"] == s)
                  for s in ["CRITICAL", "HIGH", "MEDIUM", "LOW"]}
        metric_card(c1, "CRITICAL", str(counts["CRITICAL"]), color=DANGER)
        metric_card(c2, "HIGH", str(counts["HIGH"]), color="#ff6b35")
        metric_card(c3, "MEDIUM", str(counts["MEDIUM"]), color=WARN)
        metric_card(c4, "LOW", str(counts["LOW"]), color=ACCENT)

        st.markdown("---")
        st.subheader("Active Alerts")
        for a in alerts[:alert_limit]:
            color = sev_colors.get(a.get("severity", "LOW"), ACCENT)
            rule = a.get("rule", a.get("message", "Alert"))
            details = a.get("details", "")
            affected = a.get("affected", a.get("count", 0))
            st.markdown(
                f"""<div style="background:#0d1117;border-left:4px solid {color};
                border-radius:4px;padding:12px;margin:8px 0;">
                <span style="color:{color};font-weight:700;">[{a.get('severity','?')}]</span>
                <span style="color:#8b949e;font-size:11px;margin-left:10px;">{a.get('time','')}</span>
                <br><span style="color:#c9d1d9;font-size:13px;">
                <b>{rule}</b>{' — ' + details if details else ''}
                </span>
                <br><span style="color:#8b949e;font-size:11px;">
                Affected records: {affected:,}</span></div>""",
                unsafe_allow_html=True,
            )

        sev_vals = pd.Series([a["severity"] for a in alerts]).value_counts()
        fig = px.pie(
            values=sev_vals.values, names=sev_vals.index,
            title="Alert Severity Breakdown", template=PLOTLY_TEMPLATE,
            color=sev_vals.index,
            color_discrete_map=sev_colors,
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No alerts generated yet. Click **Generate Alerts** to run the rules engine.")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: Reports & Export
# PAGE: Reports & Export
# ─────────────────────────────────────────────────────────────────────────────
elif page == "📄  Reports & Export":
    st.header("Reports & CSV Export")

    proc = st.session_state["proc_df"]
    raw = st.session_state["raw_df"]

    if raw is None:
        st.warning("No dataset loaded.")
        st.stop()

    tab1, tab2, tab3 = st.tabs(["Summary Report", "Processed Data", "Threat Report"])

    with tab1:
        st.subheader("Analysis Summary")
        dtype = st.session_state["dataset_type"]
        label_col = st.session_state["label_col"]

        summary = {
            "dataset_type": dtype,
            "raw_rows": len(raw),
            "raw_cols": len(raw.columns),
        }
        if proc is not None:
            summary["processed_rows"] = len(proc)
            summary["processed_cols"] = len(proc.columns)
            if label_col and label_col in proc.columns:
                vc = proc[label_col].value_counts()
                summary["attack_events"] = int((proc[label_col] != 0).sum())
                summary["normal_events"] = int((proc[label_col] == 0).sum())
                summary["attack_rate_pct"] = round(
                    summary["attack_events"] / len(proc) * 100, 2
                )

        dt_res = st.session_state["dt_results"]
        if dt_res:
            summary["dt_accuracy"] = round(dt_res["acc"], 4)
            avg = dt_res["report"].get("macro avg", {})
            summary["dt_precision"] = round(avg.get("precision", 0), 4)
            summary["dt_recall"] = round(avg.get("recall", 0), 4)
            summary["dt_f1"] = round(avg.get("f1-score", 0), 4)

        alerts = st.session_state["alerts"]
        summary["total_alerts"] = len(alerts)

        for k, v in summary.items():
            st.markdown(
                f"<div style='display:flex;justify-content:space-between;"
                f"padding:6px 12px;border-bottom:1px solid #21262d;'>"
                f"<span style='color:#8b949e;'>{k.replace('_',' ').title()}</span>"
                f"<span style='color:#00ff41;font-weight:600;'>{v}</span></div>",
                unsafe_allow_html=True,
            )

        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)
        st.download_button(
            "⬇  Download Summary CSV", buf.getvalue(),
            file_name="nids_summary_report.csv", mime="text/csv",
        )

    with tab2:
        if proc is not None:
            st.subheader(f"Processed Dataset ({len(proc):,} rows)")
            st.dataframe(proc.head(100), use_container_width=True)
            csv_data = proc.to_csv(index=False)
            st.download_button(
                "⬇  Download Processed Data CSV", csv_data,
                file_name="nids_processed_data.csv", mime="text/csv",
            )
        else:
            st.info("No processed data available yet.")

    with tab3:
        st.subheader("Threat Detection Report")
        dt_res = st.session_state["dt_results"]
        if dt_res is None:
            st.info("Run Intrusion Detection first.")
        else:
            feature_cols = st.session_state["feature_cols"]
            proba = dt_res["proba_attack"]
            y_test = dt_res["y_test"]
            y_pred = dt_res["y_pred"]
            risk_labels_list = [risk_score(p)[0] for p in proba]

            threat_df = pd.DataFrame({
                "actual_label": y_test,
                "predicted_label": y_pred,
                "attack_probability": proba.round(4),
                "risk_level": risk_labels_list,
            })
            st.dataframe(threat_df.head(200), use_container_width=True)

            risk_vc = threat_df["risk_level"].value_counts()
            fig = px.bar(
                x=risk_vc.index, y=risk_vc.values,
                title="Risk Level Counts", template=PLOTLY_TEMPLATE,
                color=risk_vc.index,
                color_discrete_map={
                    "LOW": ACCENT, "MEDIUM": WARN,
                    "HIGH": "#ff6b35", "CRITICAL": DANGER,
                },
                labels={"x": "Risk Level", "y": "Count"},
            )
            st.plotly_chart(fig, use_container_width=True)

            st.download_button(
                "⬇  Download Threat Report CSV", threat_df.to_csv(index=False),
                file_name="nids_threat_report.csv", mime="text/csv",
            )

            # Alert export
            alerts = st.session_state["alerts"]
            if alerts:
                alert_df = pd.DataFrame(alerts)
                st.download_button(
                    "⬇  Download Alert Log CSV", alert_df.to_csv(index=False),
                    file_name="nids_alerts.csv", mime="text/csv",
                )
