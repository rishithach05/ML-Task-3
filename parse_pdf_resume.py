import os
import re
import nltk
from pypdf import PdfReader
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Ensure NLTK data is available
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')
    nltk.download('wordnet')

# Common Tech & HR Skills Dictionary (simplified from the main notebook)
SKILLS_DB = {
    'python', 'sql', 'machine learning', 'data analysis', 'deep learning',
    'java', 'c++', 'aws', 'docker', 'kubernetes', 'tensorflow', 'pytorch',
    'nlp', 'natural language processing', 'communication', 'leadership',
    'project management', 'agile', 'scrum', 'html', 'css', 'javascript',
    'react', 'node.js', 'git', 'powerbi', 'tableau', 'excel'
}

def clean_text(text):
    """Basic text cleaning similar to the Resume_Screening_System."""
    # Convert to lowercase
    text = text.lower()
    # Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    # Tokenize and remove stop words
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    
    words = text.split()
    cleaned_words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]
    
    return ' '.join(cleaned_words)

def extract_skills(text):
    """Extract skills from text by matching against SKILLS_DB."""
    found_skills = set()
    for skill in SKILLS_DB:
        # Simplistic matching: check if the exact skill string is in the text
        if f' {skill} ' in f' {text} ':
            found_skills.add(skill)
    return found_skills

def main():
    print("=== PDF Resume Text Extractor ===")
    
    # 1. Look for a PDF file in the current directory
    pdf_files = [f for f in os.listdir('.') if f.endswith('.pdf')]
    
    if not pdf_files:
        print("\n❌ No PDF files found in the current directory.")
        print("💡 Please place a sample resume (e.g., 'resume.pdf') in this folder and run again.")
        return
    
    pdf_path = pdf_files[0]
    print(f"\n📄 Found PDF: {pdf_path}")
    print("⏳ Extracting text...")
    
    try:
        # 2. Extract Text using pypdf
        reader = PdfReader(pdf_path)
        raw_text = ""
        for page in reader.pages:
            raw_text += page.extract_text() + "\n"
            
        print("\n✅ Extraction successful!")
        print("-" * 50)
        print(f"PREVIEW OF EXTRACTED TEXT (First 200 chars):\n'{raw_text[:200].strip()}...'")
        print("-" * 50)
        
        # 3. Clean Text
        cleaned_text = clean_text(raw_text)
        
        # 4. Extract Skills
        skills = extract_skills(cleaned_text)
        
        print(f"\n🧠 Extracted Skills ({len(skills)} found):")
        if skills:
            for skill in sorted(list(skills)):
                print(f"  - {skill.title()}")
        else:
            print("  (No predefined skills matched from the database)")
            
    except Exception as e:
        print(f"\n❌ Error processing {pdf_path}: {e}")

if __name__ == "__main__":
    main()
