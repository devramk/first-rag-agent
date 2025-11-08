from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
import os
import torch

class Ingestion:
    def __init__(self, model_name: str, device: str, source_folder: str, vector_folder: str):
        self.model_name = model_name
        self.device = device
        self.source_folder = source_folder
        self.vector_folder = vector_folder
        self.documents = []
        self.chunks = []
        self.embedding_model = None

    def load_sources(self):
        for filename in os.listdir(self.source_folder):
            if filename.endswith(".pdf"):
                loader = PyPDFLoader(os.path.join(self.source_folder, filename))
                self.documents.extend(loader.load())
        print(f"Loaded {len(self.documents)} documents from {self.source_folder}")

    def split_documents(self):
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
        self.chunks = splitter.split_documents(self.documents)
        print(f"Split into {len(self.chunks)} chunks")

    def set_embedding_model(self):
        self.embedding_model = HuggingFaceEmbeddings(
            model_name=self.model_name,
            model_kwargs={"device": self.device},
        )

    def save_embeddings(self):
        vectordb = Chroma.from_documents(
            documents=self.chunks,
            embedding=self.embedding_model,
            persist_directory=self.vector_folder
        )
        vectordb.persist()
        print(f"Ingested {len(self.chunks)} documents. Embeddings saved to {self.vector_folder}")

    def ingest(self):
        self.load_sources()
        self.split_documents()
        self.set_embedding_model()
        self.save_embeddings()

if __name__ == "__main__":
    print("CUDA available:", torch.cuda.is_available())
    PDF_FOLDER = './pdfs'
    DB_FOLDER = './db'
    device_available = "cuda" if torch.cuda.is_available() else "cpu"
    model_to_use = "intfloat/e5-large-v2"
    ingestion = Ingestion(model_to_use, device_available, PDF_FOLDER, DB_FOLDER)
    ingestion.ingest()