import os
import numpy as np
from extract import extract_text_from_pdf
from embeddings import get_embedding
from vector_store import build_faiss_index
from sklearn.metrics.pairwise import cosine_similarity

SKILL_VOCAB = [
    "python", "sql", "excel", "power bi", "tableau",
    "machine learning", "deep learning", "genai",
    "data analysis", "statistics", "nlp",
    "pandas", "numpy", "scikit-learn"
]
def extract_skills(text):
    text = text.lower()
    found_skills = set()

    for skill in SKILL_VOCAB:
        if skill in text:
            found_skills.add(skill)

    return found_skills

# Load JD
with open("data/jd.txt", "r") as f:
    jd_text = f.read()

jd_embedding = np.array(get_embedding(jd_text)).astype("float32")

# Load resumes
resume_texts = []
resume_files = os.listdir("data/resumes")

for file in resume_files:
    path = f"data/resumes/{file}"
    resume_texts.append(extract_text_from_pdf(path))

resume_embeddings = [
    np.array(get_embedding(text)).astype("float32")
    for text in resume_texts
]

# Build FAISS index
index = build_faiss_index(resume_embeddings)

# Search top resumes
D, I = index.search(jd_embedding.reshape(1, -1), k=3)

print("Top matching resumes:")
for rank, idx in enumerate(I[0]):
    print(f"{rank+1}. {resume_files[idx]}")

# -------- LOCAL EXPLANATION --------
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

    return f"""
Skill Match Percentage: {score}%

Matching Skills:
{", ".join(sorted(matching_skills)) if matching_skills else "None"}

Missing Skills:
{", ".join(sorted(missing_skills)) if missing_skills else "None"}

Final Recommendation:
{recommendation}
"""

analysis = explain_match_local(
    jd_embedding,
    resume_embeddings[best_resume_index],
    jd_text,
    resume_texts[best_resume_index]
)

