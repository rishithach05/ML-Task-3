import json

NOTEBOOK = "Resume_Screening_System.ipynb"

with open(NOTEBOOK, "r", encoding="utf-8") as f:
    nb = json.load(f)

patched = False
for cell in nb.get("cells", []):
    if cell["cell_type"] == "code":
        # Clear outputs so stale errors don't confuse the user
        cell["outputs"] = []
        cell["execution_count"] = None
        
        # Reconstruct the source to fix the bad patch
        source_str = "".join(cell["source"])
        
        bad_function_part = (
            "def extract_all_skills(text: str) -> list:\n"
            "    \"    \\\"\\\"\\\"Extract skills via keyword matching against master dictionary.\\\"\\\"\\\"\\n\",\n"
            "    \"    return extract_skills_keyword(text)\\n\",\n"
            "    \"\\n\",\n"
        )
        
        good_function_part = (
            "def extract_all_skills(text: str) -> list:\n"
            "    \"\"\"Extract skills via keyword matching against master dictionary.\"\"\"\n"
            "    return extract_skills_keyword(text)\n"
            "\n"
        )
        
        if bad_function_part in source_str:
            source_str = source_str.replace(bad_function_part, good_function_part)
            cell["source"] = source_str.splitlines(True)
            patched = True

with open(NOTEBOOK, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

if patched:
    print("✅ Notebook syntax fixed and cached outputs cleared!")
else:
    print("⚠️ Notebook was already fixed or format didn't match. Cached outputs cleared anyway.")
