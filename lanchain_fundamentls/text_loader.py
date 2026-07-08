# pyrefly: ignore [missing-import]
from langchain_community.document_loaders import TextLoader
# pyrefly: ignore [missing-import]
from langchain_community.vectorstores import FAISS
# pyrefly: ignore [missing-import]
from langchain_openai import OpenAIEmbeddings
# pyrefly: ignore [missing-import]
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
import pprint
import re

load_dotenv()
#CLEAN THE DOCUMENT
def clean_text(document):
    text=re.sub(r"\n", " ", document)
    #normalize the white spaces
    text=re.sub(r"\s+", " ",text).strip()
    #convert into lower case
    text=text.lower()

    return text
document= TextLoader("./doc/dream.txt").load() 

cleaned_documents=[clean_text(doc.page_content) for doc in document]
#split the text into characters
text_splitter=RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)
#texts=text_splitter.split_text(cleaned_documents[0])
texts=text_splitter.split_documents(document)

# clean the text
texts=[clean_text(text.page_content) for text in texts]


# print(texts)

#load the openai embeddings to vertorize the texts
embeddings=OpenAIEmbeddings(model="text-embedding-3-small")

#create the retriver from the loaded embeddings the documents
retriver=FAISS.from_texts(texts,embeddings).as_retriever(
    search_kwargs={"k":2}
)
#query the retriver
query="who is i am?"
doc=retriver.invoke(query)

pprint.pprint(f"=> DOCS: {doc}")







