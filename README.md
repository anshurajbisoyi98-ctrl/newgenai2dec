# PDF text extractor

Extract text from a PDF and print it with page headings:

```sh
python3 -m pip install -r requirements.txt
python3 pdf_text_extractor.py /path/to/document.pdf
```

The output starts with the page count, followed by the extracted text for each
page. This utility extracts embedded PDF text; it does not perform OCR.
