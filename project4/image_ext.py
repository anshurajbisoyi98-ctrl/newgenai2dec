from pypdf import PdfReader
from PIL import Image
from pytesseract import pytesseract
from pathlib import Path

path = Path("Sample pdf/scanned.pdf")
output_folder = Path("output/images")
output_folder.mkdir(parents=True, exist_ok=True)

reader = PdfReader(path)
print(f" Number of pages in the PDF: {len(reader.pages)}")
print(f"Extracting images from{path} and saving them to {output_folder}")

with open (path, "w", encoding="ytf-8") as file:
    for page in reader.pages:
        for images in page.images:
            text= pytesseract.image_to_string(images)
            print(text)
            file.write(text)
print("Images extracted and saved to{output_folder}")