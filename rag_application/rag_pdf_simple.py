import streamlit as st
import chromadb
from chromadb.utils import embedding_functions
from openai import OpenAI
import os
from dotenv import load_dotenv
import PyPDF2
import uuid

# Load environment variables
load_dotenv()

# Constants
CHUNKS_SIZE = 1000
CHUNK_OVERLAP = 200

class simpleModelSelector:
    """simple class to handle model selection"""
    def __init__(self):
        self.llm_models = {"openai": "gpt-4", "ollama": "llama3.1"}

        self.embeddings_models = {
            "openai": {
                "name": "OpenAI Embeddings",
                "dimensions": 1536,
                "model_name": "text-embedding-3-small",
            },
            "chroma": {
                "name": "Chroma Default",
                "dimensions": 384,
                "model_name": "None"
            },
            "nomic": {
                "name": "Nomic Embeddings",
                "dimensions": 768,
                "model_name": "nomic-embed-text",
            },
        }

    def select_models(self):
        """let user select models through streamlit UI"""
        st.sidebar.title("Model Selection")
        
        # select llm model
        llm = st.sidebar.radio(
            "Choose LLM Model:",
            options=list(self.llm_models.keys()),
            format_func=lambda x: self.llm_models[x]
        )
        
        # select embedding model
        embedding = st.sidebar.radio(
            "Choose Embedding Model:",
            options=list(self.embeddings_models.keys()),
            format_func=lambda x: self.embeddings_models[x]["name"],
        )
        return llm, embedding

class SimplePDFProcessor:
    """handle PDF processing and chunking"""
    def __init__(self, chunk_size=CHUNKS_SIZE, chunk_overlap=CHUNK_OVERLAP):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def extract_text_from_pdf(self, pdf_file):
        reader = PyPDF2.PdfReader(pdf_file)
        text = ""
        for page in reader.pages:
            text += page.extract_text() or "\n"
        return text

    def create_chunks(self, text, pdf_file):
        """create chunks for RAG"""
        chunks = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]
            chunks.append(chunk)
            start += self.chunk_size - self.chunk_overlap
        return chunks

class SimpleRAGSystem:
    def __init__(self, embedding_model="openai", llm_model="openai"):
        self.embedding_model = embedding_model
        self.llm_model = llm_model
        self.db = chromadb.PersistentClient(path="./chroma_db")
        self.setup_embedding_function()

        if llm_model == "openai":
            self.llm = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        else:
            self.llm = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
            
        self.collection = self.setup_collection()

    def setup_embedding_function(self):
        try:
            if self.embedding_model == "openai":
                self.embedding_fn = embedding_functions.OpenAIEmbeddingFunction(
                    api_key=os.getenv("OPENAI_API_KEY"),
                    model_name="text-embedding-3-small"
                )
            elif self.embedding_model == "nomic":
                self.embedding_fn = embedding_functions.OpenAIEmbeddingFunction(
                    api_key="ollama",
                    api_base_url="http://localhost:11434/v1",
                    model_name="nomic-embed-text"
                )
            else:
                self.embedding_fn = embedding_functions.DefaultEmbeddingFunction()
        except Exception as e:
            st.error(f"Error loading embedding model: {e}")

    def setup_collection(self):
        collection_name = f"rag_pdf_{self.embedding_model}_{self.llm_model}"
        try:
            collection = self.db.get_or_create_collection(
                name=collection_name,
                embedding_function=self.embedding_fn
            )
            return collection
        except Exception as e:
            st.error(f"Error loading collection: {e}")
            return None

    def add_documents(self, chunks):
        """Add document chunks to the collection"""
        if not self.collection:
            st.error("Chroma collection is not initialized.")
            return
        # Generate unique ids for each chunk
        ids = [f"chunk_{uuid.uuid4()}" for _ in chunks]
        self.collection.add(
            documents=chunks,
            ids=ids
        )

    def query(self, query_text, top_k=3):
        """Retrieve most relevant chunks from the collection"""
        if not self.collection:
            st.error("Chroma collection is not initialized.")
            return []
        results = self.collection.query(
            query_texts=[query_text],
            n_results=top_k
        )
        return results["documents"][0] if results["documents"] else []

    def generate_answer(self, query_text, context_chunks):
        """Generate response using the selected LLM and the retrieved context"""
        context_str = "\n\n".join(context_chunks)
        prompt = f"Context:\n{context_str}\n\nQuestion: {query_text}\nAnswer:"
        
        model_name = "gpt-4" if self.llm_model == "openai" else "llama3.1"
        
        try:
            response = self.llm.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that answers questions based on the provided PDF context."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Error generating answer: {e}"

def main():
    st.set_page_config(page_title="Simple PDF RAG", layout="wide")
    st.title("📚 Simple PDF RAG System")
    
    # 1. Model selection
    selector = simpleModelSelector()
    llm_model, embedding_model = selector.select_models()
    
    # 2. File uploader
    uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])
    
    if uploaded_file is not None:
        # Initialize processor and RAG system
        processor = SimplePDFProcessor()
        
        # Initialize and store RAG system in session state to cache across interactions
        session_key = f"rag_{embedding_model}_{llm_model}"
        if "rag_system" not in st.session_state or st.session_state.get("rag_key") != session_key:
            st.session_state.rag_system = SimpleRAGSystem(
                embedding_model=embedding_model,
                llm_model=llm_model
            )
            st.session_state.rag_key = session_key
            # Reset processed file status when models change
            if "processed_file_id" in st.session_state:
                del st.session_state.processed_file_id
            
        rag_system = st.session_state.rag_system
        
        # Process and index file if not done yet
        file_id = f"{uploaded_file.name}_{uploaded_file.size}"
        if st.session_state.get("processed_file_id") != file_id:
            with st.spinner("Extracting text and chunking PDF..."):
                text = processor.extract_text_from_pdf(uploaded_file)
                chunks = processor.create_chunks(text, uploaded_file)
                
                if chunks:
                    with st.spinner("Indexing chunks in vector database..."):
                        # Clear old data if collection exists
                        try:
                            # Re-create/clear collection by deleting it first
                            rag_system.db.delete_collection(rag_system.collection.name)
                            rag_system.collection = rag_system.setup_collection()
                        except Exception:
                            pass
                        
                        rag_system.add_documents(chunks)
                    st.session_state.processed_file_id = file_id
                    st.success(f"Successfully processed PDF! Created and indexed {len(chunks)} chunks.")
                else:
                    st.warning("No text could be extracted from this PDF.")
        
        # 3. Query Interface
        st.markdown("### Ask a Question about the PDF")
        query_text = st.text_input("Enter your question:", placeholder="e.g. What is the summary of this document?")
        
        if st.button("Get Answer", type="primary"):
            if query_text.strip() == "":
                st.warning("Please enter a question.")
            else:
                with st.spinner("Retrieving context & generating answer..."):
                    context_chunks = rag_system.query(query_text)
                    
                    if not context_chunks:
                        st.warning("No relevant context found in the database.")
                    else:
                        # Display answer
                        answer = rag_system.generate_answer(query_text, context_chunks)
                        st.markdown("#### 💬 Answer:")
                        st.success(answer)
                        
                        # Display retrieved context chunks
                        with st.expander("🔍 Show Retrieved Context Chunks", expanded=False):
                            for idx, chunk in enumerate(context_chunks):
                                st.info(f"**Chunk {idx+1}:** {chunk}")

if __name__ == "__main__":
    main()
