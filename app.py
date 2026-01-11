import streamlit as st
import pdfplumber
import numpy as np
import faiss

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- CONFIG ----------------
st.set_page_config(
    page_title="AI Resume Screening System",
    layout="wide"
)

model = SentenceTransformer("all-MiniLM-L6-v2")

SKILL_VOCAB = [
    "python", "sql", "excel", "power bi", "tableau",
    "machine learning", "deep learning", "genai",
    "data analysis", "statistics", "nlp",
    "pandas", "numpy", "scikit-learn"
]

# ---------------- FUNCTIONS ----------------
def extract_text_from_pdf(file):
    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            if page.extract_text():
                text += page.extract_text() + "\n"
    return text.strip()

def get_embedding(text):
    return model.encode(text)

def extract_skills(text):
    text = text.lower()
    found_skills = set()

    for skill in SKILL_VOCAB:
        if skill in text:
            found_skills.add(skill)

    return found_skills

def explain_match_local(jd_emb, resume_emb, jd_text, resume_text):
    similarity = cosine_similarity(
        [jd_emb],
        [resume_emb]
    )[0][0]

    score = int(similarity * 100)

    jd_skills = extract_skills(jd_text)
    resume_skills = extract_skills(resume_text)

    matching_skills = jd_skills.intersection(resume_skills)
    missing_skills = jd_skills.difference(resume_skills)

    if score >= 75:
        recommendation = "Strong Fit"
    elif score >= 50:
        recommendation = "Moderate Fit"
    else:
        recommendation = "Weak Fit"

    return score, matching_skills, missing_skills, recommendation

# ---------------- UI ----------------
st.title("🤖 AI-Powered Resume Screening System")
st.caption("Fully local • No API dependency • Explainable results")

st.subheader("1️⃣ Job Description")
jd_text = st.text_area(
    "Paste the Job Description here",
    height=200
)

st.subheader("2️⃣ Upload Resume PDFs")
uploaded_files = st.file_uploader(
    "Upload one or more resumes",
    type=["pdf"],
    accept_multiple_files=True
)

if st.button("🔍 Analyze Resumes"):

    if not jd_text or not uploaded_files:
        st.warning("Please provide both Job Description and resumes.")
        st.stop()

    with st.spinner("Analyzing resumes..."):

        resume_texts = []
        resume_names = []

        for file in uploaded_files:
            resume_texts.append(extract_text_from_pdf(file))
            resume_names.append(file.name)

        jd_embedding = get_embedding(jd_text)
        resume_embeddings = [
            get_embedding(text) for text in resume_texts
        ]

        # FAISS ranking
        dim = len(resume_embeddings[0])
        index = faiss.IndexFlatL2(dim)
        index.add(np.array(resume_embeddings).astype("float32"))

        D, I = index.search(
            np.array(jd_embedding).reshape(1, -1).astype("float32"),
            k=len(resume_names)
        )

    st.success("Analysis completed!")

    # -------- Ranking --------
    st.subheader("📊 Resume Ranking")

    for rank, idx in enumerate(I[0]):
        st.write(f"**{rank+1}. {resume_names[idx]}**")

    # -------- Detailed Evaluation --------
    st.subheader("🧠 Top Candidate Evaluation")

    best_idx = I[0][0]

    score, matching, missing, recommendation = explain_match_local(
        jd_embedding,
        resume_embeddings[best_idx],
        jd_text,
        resume_texts[best_idx]
    )

    st.metric("Skill Match Percentage", f"{score}%")
    st.write(f"**Final Recommendation:** {recommendation}")

    col1, col2 = st.columns(2)

    with col1:
        st.write("### ✅ Matching Skills")
        if matching:
            for skill in sorted(matching):
                st.write(f"- {skill}")
        else:
            st.write("None")

    with col2:
        st.write("### ❌ Missing Skills")
        if missing:
            for skill in sorted(missing):
                st.write(f"- {skill}")
        else:
            st.write("None")
