from pypdf import PdfReader

file_path = "Giuseppe Bonaccorso, “Machine Learning Algorithms”, 2nd Edition, Packt, 2018 S.pdf"
reader = PdfReader(file_path)
print(f"Total pages: {len(reader.pages)}")

# Let's try to extract page 44-50 and see what happens
for i in range(43, 51):
    try:
        text = reader.pages[i].extract_text()
        print(f"--- Page {i+1} ---")
        print(text)
    except Exception as e:
        print(f"Error on page {i+1}: {e}")
