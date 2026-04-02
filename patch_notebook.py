"""
patch_notebook.py
Removes spaCy dependency from Resume_Screening_System.ipynb to fix:
  PydanticUserError: ConfigSchemaNlp is not fully defined
Replaces spaCy NER skill extraction with enhanced keyword-only extraction.
"""

import json, re, copy

NOTEBOOK = "Resume_Screening_System.ipynb"

with open(NOTEBOOK, "r", encoding="utf-8") as f:
    nb = json.load(f)

patched = 0

for cell in nb["cells"]:
    if cell["cell_type"] != "code":
        continue

    src = "".join(cell["source"])

    # ── Patch 1: Setup & Imports cell ─────────────────────────────────────────
    # Remove: import spacy + spacy.load block
    if "import spacy" in src and "spacy.load" in src:
        new_lines = []
        skip_block = False
        for line in cell["source"]:
            stripped = line.strip()
            # Drop the spacy import line
            if stripped == "import spacy":
                continue
            # Start of spacy load block
            if "# ── Load spaCy model" in line:
                skip_block = True
                continue
            # End of spacy load block (next blank line after the except block closes)
            if skip_block:
                # If we see the plot style line, we've passed the spacy block
                if "plt.style.use" in line:
                    skip_block = False
                    new_lines.append(line)
                continue
            new_lines.append(line)

        # Append a friendly note
        found_nltk_block = False
        final_lines = []
        for line in new_lines:
            final_lines.append(line)
            if "nltk.download(pkg, quiet=True)" in line and not found_nltk_block:
                found_nltk_block = True
                final_lines.append(
                    "\nprint(\"\\n✅ spaCy removed — using enhanced keyword extraction (no compatibility issues!)\")\n"
                )

        cell["source"] = final_lines
        patched += 1
        print("✅ Patch 1 applied: removed spaCy import + load block")

    # ── Patch 2: Skill Extraction cell ────────────────────────────────────────
    # Remove extract_skills_spacy and simplify extract_all_skills
    if "extract_skills_spacy" in src and "nlp(text" in src:
        new_lines = []
        skip_spacy_func = False
        skip_all_skills = False

        i = 0
        lines = cell["source"]
        while i < len(lines):
            line = lines[i]

            # Skip the extract_skills_spacy function entirely
            if "def extract_skills_spacy" in line:
                skip_spacy_func = True

            if skip_spacy_func:
                # End of function = blank line after the return statement
                stripped = line.strip()
                if stripped == "" and i > 0:
                    skip_spacy_func = False
                    i += 1
                    continue
                else:
                    i += 1
                    continue

            # Replace extract_all_skills body
            if "def extract_all_skills" in line:
                new_lines.append(line)
                new_lines.append(
                    "    \"    \\\"\\\"\\\"Extract skills via keyword matching against master dictionary.\\\"\\\"\\\"\\n\",\n"
                )
                new_lines.append("    \"    return extract_skills_keyword(text)\\n\",\n")
                new_lines.append("    \"\\n\",\n")
                # Skip original body lines until next blank / next function
                i += 1
                while i < len(lines):
                    l = lines[i]
                    stripped_l = l.strip()
                    # Stop skipping when we hit the apply line or a top-level comment
                    if ("resumes_df['extracted_skills']" in l or
                            "# ──" in l and "apply" in l.lower()):
                        break
                    i += 1
                continue

            new_lines.append(line)
            i += 1

        cell["source"] = new_lines
        patched += 1
        print("✅ Patch 2 applied: removed extract_skills_spacy, simplified extract_all_skills")

    # ── Patch 3: Section 4 markdown — update description ─────────────────────
    if cell["cell_type"] == "markdown":
        pass  # handled below

for cell in nb["cells"]:
    if cell["cell_type"] != "markdown":
        continue
    src = "".join(cell["source"])
    if "spaCy NER" in src and "Skill Extraction" in src:
        new_src = src.replace(
            "- **spaCy NER**: Named-entity recognition picks up organization/product names (e.g., TensorFlow, AWS, Google Analytics) that may not be in our keyword list.\n\nTogether they give robust coverage even for unusual phrasing.",
            "- **Extended keyword list**: 50+ technical skills covering ML, web dev, data, cloud, and more — sorted longest-first so multi-word phrases (e.g., 'machine learning') are matched before sub-words."
        )
        cell["source"] = [new_src]
        patched += 1
        print("✅ Patch 3 applied: updated Section 4 markdown")

# ── Save patched notebook ──────────────────────────────────────────────────────
with open(NOTEBOOK, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print(f"\n🎉 Done! {patched} patches applied. Re-open the notebook and run Kernel → Restart & Run All.")
