from pypdf import PdfReader

file_path = "Giuseppe Bonaccorso, “Machine Learning Algorithms”, 2nd Edition, Packt, 2018 S.pdf"
reader = PdfReader(file_path)

# Extracting specific pages based on TOC findings (adjusting for offset if necessary)
# Usually, PDF page numbers match TOC but let's check a range.
target_pages = range(44, 71) # Chapter 3 range

print(f"--- Extracting Chapter 3 from {file_path} ---")
for p_num in target_pages:
    page = reader.pages[p_num-1] # 0-indexed
    text = page.extract_text()
    print(f"\n[Page {p_num}]\n{text}\n")
    print("="*50)
