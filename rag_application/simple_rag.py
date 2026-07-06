import streamlit as st
import os
import csv
import pandas as pd
# pyrefly: ignore [missing-import]
import chromadb
# pyrefly: ignore [missing-import]
from chromadb.utils import embedding_functions
# pyrefly: ignore [missing-import]
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
model_name = "text-embedding-3-small"

class EmbeddingModel:
    def __init__(self, model_type="openai"):
        self.model_type = model_type
        if model_type == "openai":
            self.client = OpenAI(api_key=api_key)
            self.embedding_fn = embedding_functions.OpenAIEmbeddingFunction(
                api_key, model_name=model_name)
        elif model_type == "chroma":
            self.embedding_fn = embedding_functions.DefaultEmbeddingFunction(
                model_name)
        elif model_type == "nomic" or model_type == "ollama":
            self.embedding_fn = embedding_functions.OpenAIEmbeddingFunction(
                api_key="ollama",
                api_base_url="http://localhost:11434/v1",
                model_name="nomic-embed-text")

class LLMModel:
    def __init__(self, model_type="openai"):
        self.model_type = model_type
        if model_type == "openai":
            self.client = OpenAI(api_key=api_key)
            self.model_name = "gpt-4o"
        else:
            self.client = OpenAI(api_key="ollama",
                api_base_url="http://localhost:11434/v1")
            self.model_name = "llama3.1"
    
    def generate_completion(self, messages):
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=0.0,
            )
            return response.choices[0].message.content
        except Exception as e:
            st.error(f"Error calling LLM: {e}")
            return "Sorry, I'm having trouble accessing the model."

def genarate_csv():
    facts = [
        {"id": 1, "fact": "Mount everest is the highest mountain in the world."},
        {"id": 2, "fact": "Mount everest is the highest mountain in the world."},
        {"id": 3, "fact": "my name is mahesh , i am talented one in this room."},
        {"id": 4, "fact": "i am very confident in myself."},
        {"id": 5, "fact": "i can do it anyhow."}
    ]
    with open("space_facts.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["id", "fact"])
        writer.writeheader()
        writer.writerows(facts)

@st.cache_data
def load_csv():
    df = pd.read_csv("space_facts.csv")
    return df["fact"].tolist()

@st.cache_resource
def get_chroma_client():
    return chromadb.Client()

def setup_chromadb(documents, _embedding_model):
    client = get_chroma_client()
    collection_name = f"space_facts_{_embedding_model.model_type}"
    
    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=_embedding_model.embedding_fn
    )
    
    if collection.count() == 0:
        collection.add(documents=documents, ids=["doc" + str(i) for i in range(len(documents))])
        
    return collection

def find_related_chunks(query, collection, top_k=2):
    results = collection.query(query_texts=[query], n_results=top_k)
    docs = results["documents"][0] if results["documents"] else []
    metadatas = results["metadatas"][0] if (results.get("metadatas") and results["metadatas"]) else None
    if not metadatas:
        metadatas = [{}] * len(docs)
    else:
        metadatas = [m if m is not None else {} for m in metadatas]
    return list(zip(docs, metadatas))

def augment_prompt(query, context):
    context_str = "\n\n".join([f"id: {meta.get('id','')}  \n {doc}" for doc, meta in context])
    return f"""Context:\n{context_str}\n\nQuestion: {query}\nAnswer: """

def retrieve_context(query, collection):
    return find_related_chunks(query, collection)

def generate_response(query, context, llm):
    prompt = augment_prompt(query, context)
    messages = [{"role": "user", "content": prompt}]
    return llm.generate_completion(messages)

def main():
    st.set_page_config(page_title="RAG Application", layout="wide")
    st.title("🚀 RAG Application: Space Facts QA")
    
    # Generate and load facts
    genarate_csv()
    documents = load_csv()
    
    with st.expander("📄 View Available Space Facts (CSV Source)", expanded=False):
        for doc in documents:
            st.markdown(f"- {doc}")
            
    # Sidebar selection
    st.sidebar.header("Configuration")
    
    emb_choice = st.sidebar.selectbox(
        "Select Embedding Model",
        ["OpenAI (text-embedding-3-small)", "Ollama (nomic-embed-text)"]
    )
    
    llm_choice = st.sidebar.selectbox(
        "Select LLM Model",
        ["OpenAI (gpt-4o)", "Ollama (llama3.1)"]
    )
    
    # Initialize models based on selections
    emb_type = "openai" if "OpenAI" in emb_choice else "ollama"
    llm_type = "openai" if "OpenAI" in llm_choice else "ollama"
    
    # Setup embedding and setup Chroma collection
    embedding_model = EmbeddingModel(emb_type)
    
    # We rebuild/get the collection
    collection = setup_chromadb(documents, embedding_model)
    
    # LLM initialization
    llm = LLMModel(llm_type)
    
    # Main QA Interface
    st.markdown("### Ask a Question")
    query = st.text_input("Enter your question based on the facts:", placeholder="e.g. what is my name?")
    
    if st.button("Submit Question", type="primary"):
        if query.strip() == "":
            st.warning("Please enter a question first!")
        else:
            with st.spinner("Retrieving relevant context & generating response..."):
                # Retrieve context
                context = retrieve_context(query, collection)
                
                # Show retrieved chunks
                st.markdown("#### 📚 Retrieved Context Chunks:")
                for i, (doc, meta) in enumerate(context):
                    st.info(f"**Chunk {i+1}:** {doc}")
                
                # Generate response
                response = generate_response(query, context, llm)
                st.markdown("#### 💬 Model Response:")
                st.success(response)

if __name__ == "__main__":
    main()