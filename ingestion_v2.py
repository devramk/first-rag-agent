from sentence_transformers import SentenceTransformer
import chromadb
from pypdf import PdfReader
import os
import torch
import torch.nn.functional as F
import numpy as np
import nltk
import uuid
from tqdm import tqdm

class IngestionV2:

    def text_extraction(pdf_path):
        try: 
            reader = PdfReader(pdf_path)
            pdf_text = ""
            for i, page in enumerate(reader.pages):
                content = page.extract_text()
                pdf_text += f"\n--- Page {i + 1} ---\n{content}"
            return pdf_text
        except Exception as e:
            print(f"Error extracting text from {pdf_path}: {e}")
            return None
        
    def encode_embeddings(model, texts):
        return model.encode(texts, convert_to_tensor=True)

    def chunk_texts(sentences, embeddings, similarity_threshold=0.6):
        if len(embeddings) < 2:
            return [[i for i in range(len(sentences))]] if sentences else []
        
        cos_similarities = F.cosine_similarity(embeddings[:-1], embeddings[1:])
        similarities = cos_similarities.detach().cpu().tolist()
        chunks = []
        current_chunk = [0]
        for i in range(len(similarities)):
            if similarities[i] >= similarity_threshold:
                current_chunk.append(i + 1)
            else:
                chunks.append(current_chunk)
                current_chunk = [i + 1]

        if current_chunk:
            chunks.append(current_chunk)

        return chunks
    
    def process_resources(directory_path, model, similarity_threshold=0.6):

        if os.path.exists(directory_path) is False:
            print(f"Directory {directory_path} does not exist.")
            return []
        
        chunk_texts = []
        embeddings = []
        metadata = []

        files = [f for f in os.listdir(directory_path) if f.endswith('.pdf')]
        for file in tqdm(files, desc="Processing PDFs"):
            file_path = os.path.join(directory_path, file)
            text = IngestionV2.text_extraction(file_path)
            if not text:
                continue    
            sentences = nltk.tokenize.sent_tokenize(text)
            sentence_embeddings = IngestionV2.encode_embeddings(model, [f"passage: {s}" for s in sentences])
            chunks_indices = IngestionV2.chunk_texts(sentences, sentence_embeddings, similarity_threshold)

            for idx in chunks_indices:
                chunk = " ".join([sentences[i] for i in idx])
                chunk_texts.append(chunk)
                embeddings.append(sentence_embeddings[idx].mean(dim=0).cpu().numpy())
                metadata.append({
                    "source": file,
                    "chunk_id": str(uuid.uuid4()),
                    "chunk": chunk
                })

        return chunk_texts, embeddings, metadata

    def save_embeddings(chunk_texts, embeddings, metadata):
        db = "./db"
        collection_name = "aws_docs_collection"

        chromaDb = chromadb.PersistentClient(path=db)
        if collection_name in chromaDb.list_collections():
            chromaDb.delete_collection(name=collection_name)
        
        collection = chromaDb.create_collection(name=collection_name)
        collection.add(
            documents=chunk_texts,
            embeddings=[emb.tolist() for emb in embeddings],
            metadatas=metadata,
            ids=[meta["chunk_id"] for meta in metadata]
        )
    
    def main(self):
        src_folder = "./awsdocs"

        if os.path.exists(src_folder) is False:
            print(f"Source folder {src_folder} does not exist.")
            return

        print(f"MPS Available: {'Available. Name: ' + torch.backends.mps.get_name() if torch.backends.mps.is_available() else 'Not Available'}")
        model = SentenceTransformer('intfloat/e5-large-v2', device='mps' if torch.backends.mps.is_available() else 'cpu')
        print(f"Model running on device: {model.device}")
        similarity_threshold = 0.7

        chunk_texts, embeddings, metadata = IngestionV2.process_resources(src_folder, model, similarity_threshold)
        IngestionV2.save_embeddings(chunk_texts, embeddings, metadata)
    
if __name__ == "__main__":
    # Download NLTK data before running
    # import ssl
    # try:
    #     _create_unverified_https_context = ssl._create_unverified_context
    # except AttributeError:
    #     pass
    # else:
    #     ssl._create_default_https_context = _create_unverified_https_context
    
    # try: 
    #     nltk.data.find('tokenizers/punkt')
    # except LookupError: 
    #     nltk.download('punkt')
    
    # try:
    #     nltk.data.find('tokenizers/punkt_tab')
    # except LookupError:
    #     nltk.download('punkt_tab')

    ingestion = IngestionV2()
    ingestion.main()