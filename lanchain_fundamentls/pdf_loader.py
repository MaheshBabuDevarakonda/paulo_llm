# pyrefly: ignore [missing-import]
from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    CSVLoader,
    JSONLoader
)
pdf_loader = PyPDFLoader("./doc/h1.pdf")
pdf_documents = pdf_loader.load()
print(pdf_documents)