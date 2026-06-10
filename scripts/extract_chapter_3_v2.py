from pypdf import PdfReader

file_path = "Giuseppe Bonaccorso, “Machine Learning Algorithms”, 2nd Edition, Packt, 2018 S.pdf"
reader = PdfReader(file_path)

# Let's try to extract absolute pages 58 to 80
for i in range(58, 81):
    try:
        text = reader.pages[i].extract_text()
        print(f"--- Absolute Page {i+1} ---")
        print(text)
    except Exception as e:
        print(f"Error on page {i+1}: {e}")
