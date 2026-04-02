"""
generate_data.py
----------------
Generates synthetic resume and job description datasets for the
Resume / Candidate Screening System (ML Task-3).

Run:  python generate_data.py
Output:
    data/resumes.csv
    data/job_descriptions.csv
"""

import os
import pandas as pd
import random

random.seed(42)
os.makedirs("data", exist_ok=True)

# ── Skill pools per domain ────────────────────────────────────────────────────
DATA_SCIENCE_SKILLS = [
    "python", "machine learning", "deep learning", "tensorflow", "pytorch",
    "numpy", "pandas", "scikit-learn", "statistics", "data visualization",
    "sql", "nlp", "computer vision", "spark", "tableau", "r", "keras",
    "feature engineering", "model evaluation", "data cleaning"
]

WEB_DEV_SKILLS = [
    "html", "css", "javascript", "react", "nodejs", "express",
    "mongodb", "sql", "rest api", "git", "typescript", "redux",
    "webpack", "docker", "aws", "graphql", "vue", "angular",
    "responsive design", "unit testing"
]

DATA_ANALYST_SKILLS = [
    "sql", "excel", "python", "tableau", "power bi", "pandas",
    "data cleaning", "statistics", "data visualization", "reporting",
    "numpy", "google analytics", "a/b testing", "pivot tables",
    "data storytelling", "dashboards", "looker", "r", "etl", "business intelligence"
]

ALL_SKILLS = list(set(DATA_SCIENCE_SKILLS + WEB_DEV_SKILLS + DATA_ANALYST_SKILLS))

# ── Resume text templates ─────────────────────────────────────────────────────
EXPERIENCES = [
    "Worked as a software engineer at TechCorp for 2 years, developing Python-based data pipelines.",
    "Interned at DataInsights LLC, performing exploratory data analysis and building dashboards.",
    "3 years of experience as a full-stack developer, building scalable web applications.",
    "Junior data analyst at RetailCo, created weekly reports and maintained SQL databases.",
    "Freelance web developer with expertise in building responsive e-commerce websites.",
    "Research assistant at State University, conducted statistical analysis for psychology studies.",
    "Machine learning engineer at AI Startup, trained and deployed NLP models in production.",
    "Business intelligence analyst at BankCo, built Tableau dashboards for executive stakeholders.",
    "Backend developer at FinTech firm, built REST APIs and integrated third-party payment services.",
    "Data science intern, built a customer churn prediction model using scikit-learn.",
]

EDUCATIONS = [
    "B.Tech in Computer Science from IIT Delhi, 2022.",
    "M.S. in Data Science from Stanford University, 2021.",
    "B.Sc. in Statistics from Delhi University, 2023.",
    "B.E. in Information Technology from VIT, 2022.",
    "M.Tech in Artificial Intelligence from IIT Bombay, 2023.",
    "B.Sc. in Computer Science from BITS Pilani, 2021.",
    "MBA with focus on Business Analytics from IIM Ahmedabad, 2022.",
    "B.Tech in Electronics from NIT Trichy, 2023.",
    "M.S. in Computer Science from Carnegie Mellon University, 2021.",
    "B.Sc. in Mathematics from University of Delhi, 2022.",
]

NAMES = [
    "Alice Johnson", "Marcus Chen", "Priya Patel", "James Okafor",
    "Sofia Martinez", "Arjun Sharma", "Emily Zhang", "David Kimura",
    "Anika Müller", "Rahul Gupta", "Laura Bianchi", "Kevin Osei",
    "Neha Reddy", "Thomas Weber", "Fatima Al-Sayed", "Carlos Rivera",
    "Yuki Tanaka", "Siddharth Nair", "Amara Diallo", "Lucas Ferreira",
    "Hannah Schmidt", "Omar Farouk", "Divya Menon", "Ryan O'Brien",
    "Mei Lin", "Eitan Cohen", "Aisha Nwosu", "Mateo González",
    "Parveen Kaur", "Dmitri Volkov"
]

def generate_resume_text(name, skills_subset, experience, education):
    skills_str = ", ".join(skills_subset)
    return (
        f"{name}\n\n"
        f"SUMMARY\n"
        f"A motivated professional with hands-on experience in {skills_str}.\n\n"
        f"EXPERIENCE\n"
        f"{experience}\n\n"
        f"EDUCATION\n"
        f"{education}\n\n"
        f"SKILLS\n"
        f"{skills_str}\n\n"
        f"CERTIFICATIONS\n"
        f"{'Completed online courses in ' + random.choice(skills_subset) + ' and ' + random.choice(skills_subset) + '.' if len(skills_subset) >= 2 else 'N/A'}"
    )

# ── Generate 30 synthetic candidates ─────────────────────────────────────────
records = []
for i, name in enumerate(NAMES):
    # Each candidate leans towards one domain but may have cross-domain skills
    domain = random.choices(
        ["data_science", "web_dev", "data_analyst"],
        weights=[40, 35, 25]
    )[0]

    if domain == "data_science":
        main_pool = DATA_SCIENCE_SKILLS
    elif domain == "web_dev":
        main_pool = WEB_DEV_SKILLS
    else:
        main_pool = DATA_ANALYST_SKILLS

    num_skills = random.randint(5, 13)
    num_cross = random.randint(0, 3)
    skills = random.sample(main_pool, min(num_skills, len(main_pool)))
    cross_pool = [s for s in ALL_SKILLS if s not in skills]
    if cross_pool and num_cross > 0:
        skills += random.sample(cross_pool, min(num_cross, len(cross_pool)))
    skills = list(set(skills))

    experience = random.choice(EXPERIENCES)
    education = random.choice(EDUCATIONS)
    years_exp = random.randint(0, 8)

    records.append({
        "candidate_id": i + 1,
        "name": name,
        "domain": domain,
        "years_experience": years_exp,
        "skills": ", ".join(skills),
        "resume_text": generate_resume_text(name, skills, experience, education)
    })

resumes_df = pd.DataFrame(records)
resumes_df.to_csv("data/resumes.csv", index=False)
print(f"✅  Saved {len(resumes_df)} resumes → data/resumes.csv")

# ── Job Descriptions ──────────────────────────────────────────────────────────
job_descriptions = [
    {
        "job_id": 1,
        "role": "Data Scientist",
        "required_skills": "python, machine learning, deep learning, statistics, nlp, scikit-learn, tensorflow, numpy, pandas, sql, data visualization",
        "description": (
            "We are looking for an experienced Data Scientist to join our AI team. "
            "The ideal candidate should have strong proficiency in Python, machine learning frameworks "
            "(TensorFlow, scikit-learn), and experience with NLP, deep learning, and statistical modeling. "
            "You will build and deploy predictive models, run experiments, and communicate findings to stakeholders. "
            "Hands-on experience with SQL, pandas, numpy, and data visualization tools is essential."
        )
    },
    {
        "job_id": 2,
        "role": "Web Developer",
        "required_skills": "html, css, javascript, react, nodejs, rest api, git, sql, docker, responsive design",
        "description": (
            "We are hiring a skilled Web Developer to build and maintain our customer-facing applications. "
            "You must be proficient in HTML, CSS, JavaScript, React, and Node.js. "
            "Experience with REST APIs, Git version control, SQL databases, Docker, and responsive design patterns "
            "is required. Familiarity with TypeScript and cloud platforms (AWS) is a plus."
        )
    },
    {
        "job_id": 3,
        "role": "Data Analyst",
        "required_skills": "sql, excel, python, tableau, pandas, data visualization, statistics, reporting, data cleaning, business intelligence",
        "description": (
            "We need a detail-oriented Data Analyst to transform raw data into actionable business insights. "
            "Proficiency in SQL, Excel, Python (pandas), and visualization tools like Tableau or Power BI is required. "
            "You will create dashboards, generate periodic reports, perform data cleaning, and present statistical "
            "findings to non-technical stakeholders. Knowledge of business intelligence tools and A/B testing is a bonus."
        )
    }
]

jd_df = pd.DataFrame(job_descriptions)
jd_df.to_csv("data/job_descriptions.csv", index=False)
print(f"✅  Saved {len(jd_df)} job descriptions → data/job_descriptions.csv")
print("\n🎉  Dataset generation complete! You can now open Resume_Screening_System.ipynb.")
