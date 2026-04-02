import streamlit as st
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import warnings
warnings.filterwarnings("ignore")

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Resume Screening System",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.main { background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%); }

.metric-card {
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.15);
    border-radius: 16px;
    padding: 20px 24px;
    text-align: center;
    backdrop-filter: blur(10px);
}
.metric-value { font-size: 2.2rem; font-weight: 700; color: #a78bfa; }
.metric-label { font-size: 0.85rem; color: rgba(255,255,255,0.6); margin-top: 4px; }

.section-header {
    font-size: 1.4rem; font-weight: 600;
    color: #e2e8f0;
    border-left: 4px solid #7c3aed;
    padding-left: 12px;
    margin: 24px 0 16px 0;
}

.rank-badge {
    display: inline-block;
    background: linear-gradient(135deg, #7c3aed, #a78bfa);
    color: white;
    border-radius: 50%;
    width: 32px; height: 32px;
    line-height: 32px;
    text-align: center;
    font-weight: 700;
    font-size: 0.9rem;
}

.score-bar-container {
    background: rgba(255,255,255,0.1);
    border-radius: 8px;
    height: 8px;
    margin-top: 4px;
}
.score-bar {
    height: 8px;
    border-radius: 8px;
    background: linear-gradient(90deg, #7c3aed, #a78bfa);
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1e1b4b 0%, #312e81 100%);
}
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }

h1, h2, h3 { color: #e2e8f0 !important; }
p, li { color: #cbd5e1 !important; }

.stDataFrame { border-radius: 12px; overflow: hidden; }
div[data-testid="stDataFrame"] > div { border-radius: 12px; }
</style>
""", unsafe_allow_html=True)

# ── Load data ─────────────────────────────────────────────────────────────────
BASE = os.path.dirname(__file__)

@st.cache_data
def load_resumes():
    return pd.read_csv(os.path.join(BASE, "data", "resumes.csv"))

@st.cache_data
def load_jobs():
    return pd.read_csv(os.path.join(BASE, "data", "job_descriptions.csv"))

resumes_df = load_resumes()
jobs_df    = load_jobs()

# ── Scoring logic (mirrors notebook) ─────────────────────────────────────────
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re, string
import nltk

# Download all required NLTK data eagerly at startup (before any submodule imports)
_NLTK_PACKAGES = {
    "punkt":     "tokenizers/punkt",
    "punkt_tab": "tokenizers/punkt_tab",
    "stopwords": "corpora/stopwords",
    "wordnet":   "corpora/wordnet",
    "omw-1.4":   "corpora/omw-1.4",
}
for _pkg, _path in _NLTK_PACKAGES.items():
    try:
        nltk.data.find(_path)
    except LookupError:
        nltk.download(_pkg, quiet=True)

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

STOP_WORDS = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

SKILLS_DB = {
    "python","r","sql","java","c++","scala","julia",
    "machine learning","deep learning","nlp","computer vision",
    "tensorflow","pytorch","keras","scikit-learn","xgboost","lightgbm",
    "pandas","numpy","matplotlib","seaborn","plotly","tableau","power bi",
    "spark","hadoop","kafka","airflow","dbt",
    "aws","azure","gcp","docker","kubernetes","git","linux",
    "statistics","probability","hypothesis testing","a/b testing",
    "regression","classification","clustering","time series","forecasting",
    "neural networks","transformers","bert","llm","generative ai",
    "data engineering","etl","data warehousing","data modeling",
    "react","node.js","django","flask","fastapi","rest api","graphql",
    "excel","powerpoint","communication","leadership","agile","scrum",
}

JOB_SKILLS = {
    "Data Scientist":       ["python","machine learning","deep learning","nlp","statistics","sql","tensorflow","pytorch","pandas","numpy","tableau"],
    "Software Engineer":    ["python","java","c++","react","node.js","docker","kubernetes","git","rest api","sql","linux","agile"],
    "Data Engineer":        ["python","sql","spark","hadoop","kafka","airflow","dbt","aws","docker","data modeling","etl","data warehousing"],
    "ML Engineer":          ["python","machine learning","deep learning","tensorflow","pytorch","docker","kubernetes","aws","mlops","sql","git","statistics"],
    "Business Analyst":     ["sql","excel","tableau","power bi","statistics","communication","agile","python","data modeling","powerpoint"],
}

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = word_tokenize(text)
    tokens = [lemmatizer.lemmatize(t) for t in tokens if t not in STOP_WORDS and len(t) > 2]
    return " ".join(tokens)

def extract_skills(text):
    text_l = str(text).lower()
    found = set()
    for skill in SKILLS_DB:
        if skill in text_l:
            found.add(skill)
    return found

def score_candidates(job_role, resumes):
    if job_role not in JOB_SKILLS:
        return pd.DataFrame()
    req_skills = set(JOB_SKILLS[job_role])
    job_text   = " ".join(req_skills)

    results = []
    for _, row in resumes.iterrows():
        resume_text   = str(row.get("resume_text", row.get("text", "")))
        cleaned       = clean_text(resume_text)
        found_skills  = extract_skills(resume_text)

        vec      = TfidfVectorizer()
        tfidf    = vec.fit_transform([job_text, cleaned])
        cos_sim  = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]

        matched   = found_skills & req_skills
        skill_rat = len(matched) / len(req_skills) if req_skills else 0

        final_score = round(0.6 * cos_sim * 100 + 0.4 * skill_rat * 100, 1)
        missing     = req_skills - matched

        results.append({
            "Rank":           0,
            "Candidate":      row.get("name", row.get("candidate_name", f"Candidate {_}")),
            "Score":          final_score,
            "Skills Matched": f"{len(matched)}/{len(req_skills)}",
            "Missing Skills": ", ".join(sorted(missing)) if missing else "None 🎉",
            "_matched_n":     len(matched),
            "_missing":       missing,
            "_found":         found_skills,
        })

    results = sorted(results, key=lambda x: x["Score"], reverse=True)
    for i, r in enumerate(results):
        r["Rank"] = i + 1
    return pd.DataFrame(results)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📄 Resume Screening")
    st.markdown("---")
    job_roles = list(JOB_SKILLS.keys())
    selected_role = st.selectbox("🎯 Select Job Role", job_roles)
    top_n = st.slider("👥 Top N Candidates", 3, min(20, len(resumes_df)), 5)
    st.markdown("---")
    st.markdown("### 📊 View Saved Charts")
    show_saved = st.checkbox("Show notebook output charts", value=True)
    st.markdown("---")
    st.markdown("**Model:** TF-IDF + Cosine Similarity")
    st.markdown("**Scoring:** 60% similarity + 40% skills")

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='text-align:center; padding: 32px 0 8px 0;'>
  <h1 style='font-size:2.6rem; font-weight:700; 
             background: linear-gradient(135deg,#a78bfa,#60a5fa);
             -webkit-background-clip:text; -webkit-text-fill-color:transparent;
             margin-bottom:8px;'>
    📄 Resume Screening System
  </h1>
  <p style='color: rgba(255,255,255,0.55); font-size:1.05rem;'>
    AI-powered candidate ranking · NLP · TF-IDF · Skill Gap Analysis
  </p>
</div>
""", unsafe_allow_html=True)

# ── Compute scores ────────────────────────────────────────────────────────────
df = score_candidates(selected_role, resumes_df)

if df.empty:
    st.error("No data available.")
    st.stop()

top_df = df.head(top_n)

# ── KPI row ───────────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f"""<div class='metric-card'>
        <div class='metric-value'>{len(df)}</div>
        <div class='metric-label'>Total Candidates</div>
    </div>""", unsafe_allow_html=True)
with c2:
    st.markdown(f"""<div class='metric-card'>
        <div class='metric-value'>{df['Score'].max()}</div>
        <div class='metric-label'>Top Score</div>
    </div>""", unsafe_allow_html=True)
with c3:
    st.markdown(f"""<div class='metric-card'>
        <div class='metric-value'>{df['Score'].mean():.1f}</div>
        <div class='metric-label'>Avg Score</div>
    </div>""", unsafe_allow_html=True)
with c4:
    qualified = len(df[df["Score"] >= 60])
    st.markdown(f"""<div class='metric-card'>
        <div class='metric-value'>{qualified}</div>
        <div class='metric-label'>Qualified (≥60)</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Ranking table ─────────────────────────────────────────────────────────────
st.markdown(f"<div class='section-header'>🏆 Top {top_n} Candidates — {selected_role}</div>", unsafe_allow_html=True)

display_df = top_df[["Rank","Candidate","Score","Skills Matched","Missing Skills"]].copy()
st.dataframe(
    display_df,
    use_container_width=True,
    hide_index=True,
    column_config={
        "Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.1f"),
        "Rank":  st.column_config.NumberColumn("Rank", format="%d"),
    }
)

# ── Charts row ────────────────────────────────────────────────────────────────
st.markdown("<div class='section-header'>📊 Score Distribution</div>", unsafe_allow_html=True)
col_a, col_b = st.columns(2)

with col_a:
    fig, ax = plt.subplots(figsize=(7,4), facecolor="#1e1b4b")
    ax.set_facecolor("#1e1b4b")
    colors = ["#7c3aed" if i==0 else "#a78bfa" if i<3 else "#60a5fa" for i in range(len(top_df))]
    bars = ax.barh(top_df["Candidate"][::-1], top_df["Score"][::-1], color=colors[::-1], height=0.6)
    ax.set_xlabel("Score", color="white")
    ax.tick_params(colors="white")
    for spine in ax.spines.values(): spine.set_visible(False)
    ax.grid(axis="x", alpha=0.2, color="white")
    ax.set_title(f"Top {top_n} Candidate Scores", color="white", fontsize=13, fontweight="bold")
    for bar, score in zip(bars, top_df["Score"][::-1]):
        ax.text(bar.get_width()+0.5, bar.get_y()+bar.get_height()/2, f"{score}", va="center", color="white", fontsize=9)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

with col_b:
    fig2, ax2 = plt.subplots(figsize=(7,4), facecolor="#1e1b4b")
    ax2.set_facecolor("#1e1b4b")
    ax2.hist(df["Score"], bins=10, color="#7c3aed", edgecolor="#a78bfa", linewidth=0.8)
    ax2.axvline(60, color="#f59e0b", linestyle="--", linewidth=1.5, label="Threshold (60)")
    ax2.set_xlabel("Score", color="white"); ax2.set_ylabel("Count", color="white")
    ax2.tick_params(colors="white")
    ax2.legend(facecolor="#1e1b4b", labelcolor="white")
    for spine in ax2.spines.values(): spine.set_visible(False)
    ax2.grid(alpha=0.2, color="white")
    ax2.set_title("Score Distribution (All Candidates)", color="white", fontsize=13, fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close()

# ── Skill heatmap ─────────────────────────────────────────────────────────────
st.markdown("<div class='section-header'>🔥 Skill Coverage Heatmap</div>", unsafe_allow_html=True)

req = list(JOB_SKILLS[selected_role])
heat_data = []
for _, row in top_df.iterrows():
    found = row["_found"]
    heat_data.append([1 if s in found else 0 for s in req])

heat_df = pd.DataFrame(heat_data, index=top_df["Candidate"].tolist(), columns=req)

fig3, ax3 = plt.subplots(figsize=(12, max(3, len(top_df)*0.6+1)), facecolor="#1e1b4b")
ax3.set_facecolor("#1e1b4b")
sns.heatmap(heat_df, ax=ax3, cmap="RdPu", linewidths=0.5, linecolor="#0f0c29",
            annot=True, fmt="d", annot_kws={"color":"white","size":9},
            cbar_kws={"shrink":0.6})
ax3.tick_params(colors="white", labelsize=9)
ax3.set_title("Skill Coverage (1=Present, 0=Missing)", color="white", fontsize=13, fontweight="bold")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
st.pyplot(fig3)
plt.close()

# ── Saved charts ──────────────────────────────────────────────────────────────
if show_saved:
    charts = {
        "ranking_chart.png":   "📊 Ranking Chart (from Notebook)",
        "skill_heatmap.png":   "🔥 Skill Heatmap (from Notebook)",
        "score_breakdown.png": "📈 Score Breakdown (from Notebook)",
        "radar_chart.png":     "🕸️ Radar Chart (from Notebook)",
    }
    existing = {k:v for k,v in charts.items() if os.path.exists(os.path.join(BASE, k))}
    if existing:
        st.markdown("<div class='section-header'>🖼️ Saved Notebook Output Charts</div>", unsafe_allow_html=True)
        cols = st.columns(2)
        for i, (fname, title) in enumerate(existing.items()):
            img = Image.open(os.path.join(BASE, fname))
            with cols[i % 2]:
                st.markdown(f"**{title}**")
                st.image(img, use_container_width=True)

# ── Skill gap detail ──────────────────────────────────────────────────────────
st.markdown("<div class='section-header'>🔍 Skill Gap Analysis</div>", unsafe_allow_html=True)
selected_cand = st.selectbox("Select a candidate to inspect", top_df["Candidate"].tolist())

cand_row = top_df[top_df["Candidate"] == selected_cand].iloc[0]
g1, g2 = st.columns(2)
with g1:
    st.markdown("**✅ Skills Found**")
    found_list = sorted(cand_row["_found"] & set(JOB_SKILLS[selected_role]))
    if found_list:
        for s in found_list:
            st.markdown(f"- ✅ `{s}`")
    else:
        st.info("No required skills matched.")

with g2:
    st.markdown("**❌ Missing Skills**")
    miss = cand_row["_missing"]
    if miss:
        for s in sorted(miss):
            st.markdown(f"- ❌ `{s}`")
    else:
        st.success("All required skills present! 🎉")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<p style='text-align:center; color:rgba(255,255,255,0.35); font-size:0.8rem;'>
  ML Task-3 · Resume Screening System · TF-IDF + Cosine Similarity · Built with Streamlit
</p>
""", unsafe_allow_html=True)
