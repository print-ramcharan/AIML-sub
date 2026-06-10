from pypdf import PdfReader
import os

pdf_files = [
    "Giuseppe Bonaccorso, “Machine Learning Algorithms”, 2nd Edition, Packt, 2018 S.pdf",
    "Russell, Norvig, “Artificial Intelligence- A Modern Approach”, Pearson Education, 2nd Ed., 2015..pdf"
]

keywords = ["PCA", "Whitening", "Normalization", "Feature Selection", "Categorical"]

def search_pdf(file_path, keywords):
    if not os.path.exists(file_path):
        print(f"File {file_path} not found.")
        return
    
    print(f"\n--- Searching in: {file_path} ---")
    reader = PdfReader(file_path)
    found_count = 0
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if not text:
            continue
        
        for kw in keywords:
            if kw.lower() in text.lower():
                print(f"Found '{kw}' on page {i+1}:")
                # Print a snippet
                idx = text.lower().find(kw.lower())
                start = max(0, idx - 200)
                end = min(len(text), idx + 400)
                print(f"...{text[start:end]}...")
                print("-" * 20)
                found_count += 1
                break # Move to next page or next kw? Let's just find a few examples.
        
        if found_count > 10: # Limit output
            break

for pdf in pdf_files:
    search_pdf(pdf, keywords)
