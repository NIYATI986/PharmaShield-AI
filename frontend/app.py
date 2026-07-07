"""
PharmaShield AI -- Streamlit Frontend

Run with:  streamlit run frontend/app.py
"""

import os
import sys
import io

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.pipeline import PharmaShieldPipeline
from src.reports.report_generator import generate_report

# Page config + global styling

st.set_page_config(
    page_title="PharmaShield AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
:root {
    --ps-black: #05050B;
    --ps-black-2: #0A0A16;
    --ps-blue: #2E7CFF;
    --ps-blue-light: #6FA6FF;
    --ps-pink: #FF2E7E;
    --ps-pink-light: #FF6FA8;
    --ps-green: #18E39C;
    --ps-amber: #FFC93C;
    --ps-orange: #FF8A3D;
    --ps-red: #FF3B5C;
    --ps-text-muted: #9AA0C3;
}

.stApp {
    background:
        radial-gradient(circle at 8% -5%, rgba(255,46,126,0.16) 0%, transparent 40%),
        radial-gradient(circle at 95% 0%, rgba(46,124,255,0.18) 0%, transparent 45%),
        radial-gradient(circle at 50% 100%, rgba(255,46,126,0.06) 0%, transparent 50%),
        linear-gradient(180deg, #060609 0%, #08080F 55%, #050507 100%);
    color: #F2F2FA;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0A0A14 0%, #050507 100%);
    border-right: 1px solid rgba(255,46,126,0.18);
}
.sidebar-section{
    background:rgba(255,255,255,0.03);
    border:1px solid rgba(255,255,255,0.08);
    border-radius:12px;
    padding:14px;
    margin-bottom:14px;
}
h1, h2, h3, h4, h5 {
    font-family: "Segoe UI", "Inter", "Helvetica Neue", sans-serif;
    color: #F5F7FF;
}

h1{
    font-size:2.4rem;
    font-weight:800;
    letter-spacing:-0.03em;
    margin-bottom:0.35rem;
}

h2{
    font-size:1.9rem;
    font-weight:700;
    margin-top:0.6rem;
    margin-bottom:0.75rem;
}

h3{
    font-size:1.45rem;
    font-weight:650;
    margin-top:0.5rem;
    margin-bottom:0.5rem;
}

h4{
    font-size:1.05rem;
    font-weight:600;
    letter-spacing:0.04em;
    text-transform:uppercase;
    color:#FF6FA8;
}

h5{
    font-size:0.92rem;
    font-weight:600;
    color:#D8DBF5;
}

.ps-hero {
    padding: 0.9rem 1.4rem;
    border-radius: 16px;
    background: linear-gradient(120deg,
        rgba(255,46,126,0.18),
        rgba(46,124,255,0.18));
    border: 1px solid rgba(255,255,255,0.08);
    box-shadow: 0 0 20px rgba(255,46,126,0.06),
                0 0 30px rgba(46,124,255,0.06);
    margin-bottom: 0.8rem;
    position: relative;
    overflow: hidden;
}

.ps-hero::before {
    content: "";
    position: absolute;
    top: -70px;
    right: -40px;
    width: 170px;
    height: 170px;
    border-radius: 50%;
    background: radial-gradient(circle,
        rgba(255,46,126,0.28),
        transparent 70%);
}

.ps-hero h1 {
    font-size: 1.8rem;
    margin: 0 0 0.15rem 0;
    font-weight: 800;
    line-height: 1.15;
    background: linear-gradient(90deg,#FF6FA8,#C589FF 45%,#6FA6FF);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.ps-hero p {
    color: var(--ps-text-muted);
    font-size: 0.92rem;
    margin: 0.15rem 0;
    line-height: 1.4;
}

.ps-steps {
    color: #D8DBF5;
    font-size: 0.78rem;
    margin-top: 0.45rem;
    line-height: 1.4;
}

.ps-steps b {
    color: var(--ps-pink-light);
}

.ps-card{
    background:linear-gradient(145deg,rgba(255,255,255,.04),rgba(255,255,255,.02));
    border:1px solid rgba(255,255,255,.08);
    border-radius:18px;
    padding:1.4rem;
    margin:0 0 1.4rem 0;
    box-shadow:0 10px 35px rgba(0,0,0,.28);
    transition:all .25s ease;
}

.ps-card:hover{
    transform:translateY(-3px);
    border-color:rgba(111,166,255,.35);
    box-shadow:0 18px 45px rgba(46,124,255,.18);
}
.ps-card h4 {
    margin-top:0; color: var(--ps-pink-light); font-size: 0.8rem;
    letter-spacing: 0.08em; text-transform: uppercase;
}

.badge {
    display: inline-block;
    padding: 0.4rem 1.1rem;
    border-radius: 999px;
    font-weight: 800;
    font-size: 1rem;
    letter-spacing: 0.03em;
}
.badge-genuine { background: rgba(24,227,156,0.16); color: #18E39C; border: 1px solid #18E39C; box-shadow: 0 0 16px rgba(24,227,156,0.25); }
.badge-probably { background: rgba(111,166,255,0.16); color: #6FA6FF; border: 1px solid #6FA6FF; box-shadow: 0 0 16px rgba(111,166,255,0.2); }
.badge-suspicious { background: rgba(255,201,60,0.16); color: #FFC93C; border: 1px solid #FFC93C; box-shadow: 0 0 16px rgba(255,201,60,0.2); }
.badge-highrisk { background: rgba(255,138,61,0.16); color: #FF8A3D; border: 1px solid #FF8A3D; box-shadow: 0 0 16px rgba(255,138,61,0.2); }
.badge-counterfeit { background: rgba(255,46,126,0.18); color: #FF2E7E; border: 1px solid #FF2E7E; box-shadow: 0 0 16px rgba(255,46,126,0.3); }

.issue-pill {
    display:block;
    padding: 0.55rem 0.85rem;
    border-radius: 10px;
    background: rgba(255,46,126,0.07);
    border-left: 3px solid var(--ps-pink);
    margin-bottom: 0.5rem;
    font-size: 0.88rem;
    color: #F3E8F0;
}
.metric-label { color: var(--ps-text-muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em;}
.metric-value { font-size: 1.5rem; font-weight: 800; color: #FDFDFF; }
div[data-testid="stFileUploader"] > label {
    margin-bottom: 12px !important;
}

div[data-testid="stFileUploader"] {
    border-radius: 12px;
    border: 1.5px dashed rgba(255,46,126,0.35) !important;
    background: rgba(255,46,126,0.02);
}
div[data-testid="stFileUploader"]:hover { border-color: rgba(111,166,255,0.6) !important; }

.stButton>button {
    background: linear-gradient(90deg, #FF2E7E, #2E7CFF);
    color: white; border: none; border-radius: 12px; font-weight: 700;
    padding: 0.65rem 1.3rem; letter-spacing: 0.02em;
    box-shadow: 0 4px 18px rgba(255,46,126,0.3);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.stButton>button:hover { transform: translateY(-1px); box-shadow: 0 6px 22px rgba(0,0,0,0.4); }

.stTabs [data-baseweb="tab-list"] { gap: 4px; }
.stTabs [data-baseweb="tab"] {
    background: rgba(255,255,255,0.03); border-radius: 10px 10px 0 0; color: #B8BCE0;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(90deg, rgba(255,46,126,0.18), rgba(46,124,255,0.18)) !important;
    color: #FDFDFF !important;
}

.stRadio > label, .stDataFrame { color: #F2F2FA; }
hr { border-color: rgba(111,166,255,0.15); }
::-webkit-scrollbar { width: 8px; }
::-webkit-scrollbar-thumb { background: linear-gradient(180deg,#FF2E7E,#2E7CFF); border-radius: 8px; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading PharmaShield AI pipeline (CV + OCR + NLP + ML)...")
def get_pipeline():
    return PharmaShieldPipeline()


def badge_class(verdict: str) -> str:
    return {
        "Genuine": "badge-genuine",
        "Probably Genuine": "badge-probably",
        "Suspicious": "badge-suspicious",
        "High Risk": "badge-highrisk",
        "Counterfeit": "badge-counterfeit",
    }.get(verdict, "badge-suspicious")


def verdict_color(verdict: str) -> str:
    return {
        "Genuine": "#18E39C", "Probably Genuine": "#6FA6FF", "Suspicious": "#FFC93C",
        "High Risk": "#FF8A3D", "Counterfeit": "#FF2E7E",
    }.get(verdict, "#FFC93C")


def gauge_chart(score: float, verdict: str) -> go.Figure:
    color = verdict_color(verdict)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"suffix": " / 100", "font": {"size": 42, "color": "#FDFDFF"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#8B90B8", "tickfont": {"color": "#8B90B8"}},
            "bar": {"color": color, "thickness": 0.3},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 30], "color": "rgba(255,46,126,0.20)"},
                {"range": [30, 50], "color": "rgba(255,138,61,0.18)"},
                {"range": [50, 70], "color": "rgba(255,201,60,0.18)"},
                {"range": [70, 85], "color": "rgba(111,166,255,0.16)"},
                {"range": [85, 100], "color": "rgba(24,227,156,0.18)"},
            ],
        },
    ))
    fig.update_layout(
        height=260, margin=dict(l=20, r=20, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)", font={"color": "#F2F2FA"},
    )
    return fig


def sub_score_bar(sub_scores: dict) -> go.Figure:
    labels = [k.replace("_", " ").title() for k in sub_scores]
    values = [round(v * 100, 1) for v in sub_scores.values()]
    colors = ["#18E39C" if v >= 70 else ("#FFC93C" if v >= 45 else "#FF2E7E") for v in values]
    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h", marker_color=colors,
        text=[f"{v}%" for v in values], textposition="outside",
    ))
    fig.update_layout(
        height=340, margin=dict(l=10, r=30, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(range=[0, 115], showgrid=False, color="#8B90B8"),
        yaxis=dict(color="#F2F2FA", autorange="reversed"),
        font={"color": "#F2F2FA"},
    )
    return fig


def shap_chart(shap_values: dict) -> go.Figure:
    if not shap_values:
        return None
    items = sorted(shap_values.items(), key=lambda kv: abs(kv[1]))
    labels = [k.replace("_", " ").title() for k, _ in items]
    values = [v for _, v in items]
    colors = ["#FF2E7E" if v > 0 else "#2E7CFF" for v in values]  # positive SHAP => pushes toward counterfeit
    fig = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker_color=colors))
    fig.update_layout(
        height=320, margin=dict(l=10, r=20, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(title="SHAP value (→ push toward Counterfeit)", color="#8B90B8", zeroline=True, zerolinecolor="#444"),
        yaxis=dict(color="#F2F2FA"),
        font={"color": "#F2F2FA"},
    )
    return fig


def decode_upload(uploaded_file) -> np.ndarray:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    return cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)


# Sidebar
with st.sidebar:

    st.markdown("""
    <h2 style="margin-bottom:0;">
        🛡️ PharmaShield
        <span style="
            background:linear-gradient(90deg,#FF2E7E,#2E7CFF);
            -webkit-background-clip:text;
            -webkit-text-fill-color:transparent;">
            AI
        </span>
    </h2>
    """, unsafe_allow_html=True)

    st.caption("Intelligent Fake Medicine Detection")
    st.markdown("---")

    # ==========================
    # Navigation
    # ==========================
    st.markdown("###  Navigation")

    page = st.radio(
        "",
        [
            " Analyze Medicine",
            " Drug Registry",
            " About"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    if page == " Analyze Medicine":

        # Upload Images
        st.markdown("<h4>Medicine Package</h4>", unsafe_allow_html=True)

        packaging_file = st.file_uploader(
            "",
            type=["png", "jpg", "jpeg"],
            label_visibility="collapsed"
        )

        pill_file = st.file_uploader(
            "Tablet / Capsule (Optional)",
            type=["png", "jpg", "jpeg"]
        )

        st.markdown("---")

        # Demo Samples
        st.markdown("###  Demo Samples")

        col1, col2 = st.columns(2)

        use_genuine = col1.button(
            " Genuine",
            use_container_width=True
        )

        use_fake = col2.button(
            "🚫 Fake",
            use_container_width=True
        )

        st.markdown("---")

        # Run Analysis
        st.markdown("### 🚀 Analysis")

        analyze_clicked = st.button(
            "Analyze Authenticity",
            use_container_width=True
        )

        st.caption(
            "CV • OCR • NLP • Machine Learning"
        )

# Page: About
if page == " About":
    st.markdown(
        """
        <div class="ps-hero">
        <h1>PharmaShield AI</h1>
        <p>Intelligent Fake Medicine Detection and Drug Authenticity Verification System</p>
        </div>
        """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""<div class="ps-card"><h4>Pipeline Stages</h4>
        1. Image preprocessing (denoise, CLAHE contrast, deskew)<br>
        2. OCR text extraction (Tesseract)<br>
        3. NLP entity extraction + fuzzy registry matching<br>
        4. Computer-vision features (color, logo/ORB, tamper heuristics)<br>
        5. Barcode/QR structural verification<br>
        6. ML counterfeit-probability classifier (Logistic Regression / RF / XGBoost)<br>
        7. Authenticity Scoring Engine (weighted + calibrated 0-100 score)<br>
        8. Explainability layer (SHAP + rule-based plain-language summary)<br>
        9. PDF authenticity report generation
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""<div class="ps-card"><h4>Score Interpretation</h4>
        <span class="badge badge-genuine">85-100 Genuine</span><br><br>
        <span class="badge badge-probably">70-84 Probably Genuine</span><br><br>
        <span class="badge badge-suspicious">50-69 Suspicious</span><br><br>
        <span class="badge badge-highrisk">30-49 High Risk</span><br><br>
        <span class="badge badge-counterfeit">0-29 Counterfeit</span>
        </div>""", unsafe_allow_html=True)

    st.markdown("""<div class="ps-card"><h4>Disclaimer</h4>
    This is a research/portfolio-grade demonstration system trained on synthetic data and a small mock
    drug registry. It illustrates a production-style architecture (multimodal CV+OCR+NLP+ML fusion,
    explainability, MLOps structure) but is <b>not</b> connected to a live government drug database and
    should not be used for real authenticity decisions without proper regulatory-grade data and validation.
    </div>""", unsafe_allow_html=True)
    st.stop()

# Page: Registry
if page == " Drug Registry":
    st.markdown("""<div class="ps-hero"><h1>Official Drug Registry (Demo)</h1>
    <p>Mock CDSCO/WHO-style registry used as the ground-truth reference for verification</p></div>""",
                unsafe_allow_html=True)
    pipeline = get_pipeline()
    df = pd.DataFrame(pipeline.registry_matcher.registry)
    st.dataframe(
        df[["brand_name", "medicine_name", "manufacturer", "composition", "license_number", "typical_mrp_range"]],
        use_container_width=True, hide_index=True,
    )
    st.stop()

# Page: Analyze
st.markdown("""
<div class="ps-hero">
<h1>🛡️ PharmaShield AI</h1>
<p>Upload a medicine packaging photo to verify its authenticity using computer vision, OCR, NLP, and machine learning.</p>
<div class="ps-steps"><b>① Upload</b> a photo &nbsp;→&nbsp; <b>② Click Analyze</b> &nbsp;→&nbsp; <b>③ Get score, explanation & PDF report</b> — all in under 5 seconds.</div>
</div>
""", unsafe_allow_html=True)

pipeline = get_pipeline()

# Resolve which image to analyze (upload vs sample buttons)
image_to_analyze = None
image_source_label = None

if 'use_genuine' in dir() and use_genuine:
    image_to_analyze = cv2.imread("static/sample_images/sample_genuine.png")
    image_source_label = "Sample: Genuine Calpol packaging"
elif 'use_fake' in dir() and use_fake:
    image_to_analyze = cv2.imread("static/sample_images/sample_counterfeit.png")
    image_source_label = "Sample: Suspicious Calpol packaging"
elif analyze_clicked and packaging_file is not None:
    image_to_analyze = decode_upload(packaging_file)
    image_source_label = packaging_file.name
elif analyze_clicked and packaging_file is None:
    st.warning("Please upload a packaging image first, or use one of the sample buttons.")

if image_to_analyze is not None:
    with st.spinner("Running CV + OCR + NLP + ML pipeline..."):
        result = pipeline.analyze(image_to_analyze)

    left, right = st.columns([1, 1.55])

    with left:
        st.image(cv2.cvtColor(image_to_analyze, cv2.COLOR_BGR2RGB), caption=image_source_label, use_container_width=True)
        st.plotly_chart(gauge_chart(result["authenticity_score"], result["verdict"]), use_container_width=True)
        st.markdown(
            f'<div style="text-align:center;margin-top:-1rem;">'
            f'<span class="badge {badge_class(result["verdict"])}">{result["verdict"].upper()}</span>'
            f'</div>', unsafe_allow_html=True,
        )

        m1, gap, m2 = st.columns([1,0.08,1])
        m1.markdown(f'<div class="ps-card"><div class="metric-label">Confidence</div>'
                    f'<div class="metric-value">{result["confidence"]}%</div></div>', unsafe_allow_html=True)
        ml_prob = result.get("ml_counterfeit_probability")
        m2.markdown(f'<div class="ps-card"><div class="metric-label">ML Counterfeit Prob.</div>'
                    f'<div class="metric-value">{round(ml_prob*100,1) if ml_prob is not None else "N/A"}%</div></div>',
                    unsafe_allow_html=True)

        # PDF report download
        pdf_bytes = generate_report({
            "medicine_name": result.get("medicine_name"),
            "manufacturer": result.get("manufacturer"),
            "authenticity_score": result.get("authenticity_score"),
            "verdict": result.get("verdict"),
            "confidence": result.get("confidence"),
            "extracted_text": result.get("extracted_text", ""),
            "sub_scores": result.get("sub_scores", {}),
            "issues": result.get("issues", []),
            "explanation": result.get("explanation", ""),
            "barcode_status": f'{result.get("barcode_result", {}).get("codes_found", 0)} code(s) found',
            "batch_number": result.get("batch_number"),
            "expiry_date": result.get("expiry_date"),
        })
        st.download_button(" Download Full PDF Report", data=pdf_bytes,
                            file_name="pharmashield_authenticity_report.pdf", mime="application/pdf",
                            use_container_width=True)

    with right:
        tabs = st.tabs([" Verification Breakdown", " Explainability", " OCR & Entities", "Issues⚠️ "])

        with tabs[0]:
            st.markdown("##### Medicine Identification")
            id_col1, id_col2 = st.columns(2)
            id_col1.markdown(f'<div class="ps-card"><div class="metric-label">Best Match Medicine</div>'
                              f'<div class="metric-value" style="font-size:1.1rem;">{result.get("medicine_name") or "Not identified"}</div></div>',
                              unsafe_allow_html=True)
            id_col2.markdown(f'<div class="ps-card"><div class="metric-label">Manufacturer</div>'
                              f'<div class="metric-value" style="font-size:1.1rem;">{result.get("manufacturer") or "Not identified"}</div></div>',
                              unsafe_allow_html=True)
            st.markdown("##### Verification Signals (0-100)")
            st.plotly_chart(sub_score_bar(result["sub_scores"]), use_container_width=True)

        with tabs[1]:
            st.markdown("##### AI Explanation")
            st.info(result["explanation"])
            if result.get("shap_values"):
                st.markdown("##### SHAP Feature Attribution (ML Model)")
                st.caption("Red bars push the prediction toward Counterfeit; green bars push toward Genuine.")
                fig = shap_chart(result["shap_values"])
                if fig:
                    st.plotly_chart(fig, use_container_width=True)
            else:
                st.caption("SHAP values unavailable for this model type in this run.")

        with tabs[2]:
            st.markdown("##### Extracted Fields")
            f1, f2, f3 = st.columns(3)
            f1.markdown(f'<div class="ps-card"><div class="metric-label">Batch Number</div>'
                        f'<div class="metric-value" style="font-size:1.1rem;">{result.get("batch_number") or "—"}</div></div>', unsafe_allow_html=True)
            f2.markdown(f'<div class="ps-card"><div class="metric-label">Mfg. Date</div>'
                        f'<div class="metric-value" style="font-size:1.1rem;">{result.get("manufacturing_date") or "—"}</div></div>', unsafe_allow_html=True)
            f3.markdown(f'<div class="ps-card"><div class="metric-label">Expiry Date</div>'
                        f'<div class="metric-value" style="font-size:1.1rem;">{result.get("expiry_date") or "—"}</div></div>', unsafe_allow_html=True)
            st.markdown("##### Raw OCR Text")
            st.code(result.get("extracted_text", "") or "(no text extracted)", language=None)
            st.caption(f"OCR mean confidence: {result.get('ocr_confidence', 0)}%")

        with tabs[3]:
            st.markdown("##### Detected Issues")
            issues = result.get("issues", [])
            if issues:
                for issue in issues:
                    st.markdown(f'<div class="issue-pill">⚠️ {issue}</div>', unsafe_allow_html=True)
            else:
                st.success("No issues detected. All verification signals look strong.")
else:
    st.info(" Upload a medicine packaging image in the sidebar, or click a sample button, then press **Analyze Authenticity**.")
    st.markdown("""<div class="ps-card"><h4>What this system checks</h4>
    Packaging OCR text vs official registry &nbsp;•&nbsp; Batch number validity &nbsp;•&nbsp;
    Expiry/manufacturing date sanity &nbsp;•&nbsp; Manufacturer name match &nbsp;•&nbsp;
    Image quality &nbsp;•&nbsp; Packaging color consistency &nbsp;•&nbsp; Logo/seal tamper heuristics &nbsp;•&nbsp;
    Barcode/QR structural validity &nbsp;•&nbsp; ML-based counterfeit probability
    </div>""", unsafe_allow_html=True)
