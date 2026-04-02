# 📄 Resume / Candidate Screening System

An end-to-end Machine Learning system that **automatically screens, scores, and ranks resumes** based on a given job role using NLP techniques.

---

## 🎯 Objective

| Goal | Implementation |
|------|---------------|
| Read & clean resume text | NLTK preprocessing pipeline |
| Extract skills & keywords | Keyword matching + spaCy NER |
| Parse job description | Required skills dictionary with weights |
| Score each resume | TF-IDF + Cosine Similarity |
| Rank candidates | Weighted composite score (0–100) |
| Identify skill gaps | Set-difference of required vs. found skills |

---

## 📁 Project Structure

```
ML Task-3/
│
├── data/
│   ├── resumes.csv               # Synthetic resume dataset (30 candidates)
│   └── job_descriptions.csv      # 3 job role descriptions
│
├── generate_data.py              # Script to regenerate synthetic dataset
├── Resume_Screening_System.ipynb # Main notebook (run this)
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 2. Generate Dataset
```bash
python generate_data.py
```

### 3. Run the Notebook
```bash
jupyter notebook Resume_Screening_System.ipynb
```
Then: **Kernel → Restart & Run All**

---

## ✨ Key Features

- ✅ **Text Cleaning** — lowercase, remove punctuation, stop-words, lemmatization
- ✅ **Skill Extraction** — curated skills dictionary + spaCy named-entity recognition
- ✅ **TF-IDF Vectorization** — converts resume/job text into numerical feature vectors
- ✅ **Cosine Similarity** — measures how closely a resume matches the job description
- ✅ **Weighted Scoring** — final score = 60% cosine similarity + 40% skill-match ratio
- ✅ **Candidate Ranking** — ranked table from best to worst fit
- ✅ **Skill Gap Analysis** — lists exactly what each candidate is missing
- ✅ **Visualizations** — bar chart, heatmap, radar chart

---

## 📊 Sample Output

```
Job Role: Data Scientist

Rank | Candidate         | Score | Skills Matched | Missing Skills
-----|-------------------|-------|----------------|----------------------------
 1   | Alice Johnson     | 88.4  | 9/11           | Spark, Tableau
 2   | Marcus Chen       | 83.1  | 8/11           | Deep Learning, Spark
 3   | Priya Patel       | 79.6  | 8/11           | NLP, Tableau
...
```

---

## 🛠 Tools & Libraries

| Tool | Purpose |
|------|---------|
| **NLTK** | Text cleaning, tokenization, stop-word removal, lemmatization |
| **spaCy** | Named-entity recognition, additional NLP pipeline |
| **scikit-learn** | TF-IDF vectorizer, cosine similarity computation |
| **pandas / numpy** | Data manipulation and scoring |
| **matplotlib / seaborn** | Visualizations |

---

## 💡 How Scoring Works

1. **TF-IDF Cosine Similarity (60%)**: Converts job description and resume into TF-IDF vectors; cosine similarity measures directional alignment → normalized to 0–100.

2. **Skill Match Ratio (40%)**: `(skills found in resume ∩ required skills) / total required skills` → normalized to 0–100.

3. **Final Score**: `0.6 × cosine_score + 0.4 × skill_match_score`

---

## 🏢 Use Cases

- HR tech startups screening high-volume applications
- Recruitment platforms automating shortlisting
- Career counselors identifying skill gaps for job seekers
- Enterprise HR teams reducing recruiter workload

---

*Built for ML Task-3 — Natural Language Processing for Hiring Automation*
