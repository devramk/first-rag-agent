from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from optimum.onnxruntime import ORTModelForCausalLM
from transformers import AutoTokenizer, pipeline
from langchain_community.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_community.llms import _import_huggingface_pipeline
import torch
from datetime import datetime

HuggingFacePipline = _import_huggingface_pipeline()

DB_FOLDER = './e5db'
ONNX_MODEL_PATH = './onnx_llama_1b'

device = "cuda" if torch.cuda.is_available() else "cpu"
embedding_model = HuggingFaceEmbeddings(
    model_name="intfloat/e5-large-v2",
    model_kwargs={"device": device}
)

vectorDb = Chroma(
    persist_directory=DB_FOLDER,
    embedding_function=embedding_model
)

retriever = vectorDb.as_retriever(search_kwargs={"k": 10}, search_type="similarity")

tokenizer = AutoTokenizer.from_pretrained(ONNX_MODEL_PATH, use_fast=False)
onnx_model = ORTModelForCausalLM.from_pretrained(
    ONNX_MODEL_PATH,
    provider="CUDAExecutionProvider",
    local_files_only=True,
    use_cache=False
)

text_gen_pipeline = pipeline(
    "text-generation",
    model=onnx_model,
    tokenizer=tokenizer,
    device="cuda:0",
    use_fast=False,
    max_length=1024,
)

llm = HuggingFacePipline(pipeline=text_gen_pipeline)

RAG_TEMPLATE = """You are a domain expert assistant. Using ONLY the context below, answer the user's question in a detailed, well-structured way.

Requirements:
- Minimum 4 paragraphs (unless context is truly insufficient).
- Use bullet lists for key points.
- Add a short final 'Summary' section.
- If context is insufficient, say so and list what is missing instead of guessing."\n\n
Context:\n{context}\n\nQuestion: {question}\n\nAnswer in a concise paragraph:"""

rag_prompt = PromptTemplate(
    input_variables=["context", "question"],
    template=RAG_TEMPLATE,
)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    return_source_documents=True,
    chain_type="stuff",
    chain_type_kwargs={"prompt": rag_prompt}
)

def run_query(query: str, k: int = 5, prompt_override: str | None = None):
    
    q_vec = embedding_model.embed_query(query)
    print(f"Query embedding dim: {len(q_vec)}")

    retriever.search_kwargs["k"] = k

    result = qa_chain({"query": query})
    print("Complete Response: ", result)
    print("\nLLM Answer:", result['result'])


if __name__ == "__main__":
    print(f"Start time: {datetime.now()}")
    sample_query = "How to create a cluster in EKS using AWS CLI and how to use image from ECR in EKS?"
    run_query(sample_query, k=10)
    print(f"End Time: {datetime.now()}")