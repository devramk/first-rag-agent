from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
import torch
from langchain.chains import RetrievalQA, ConversationalRetrievalChain
from langchain.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
import chromadb

DB_FOLDER = './e5db'

client = chromadb.PersistentClient(path="./e5db")
print("Collections in e5db:", [c.name for c in client.list_collections()])

class E5QueryWrapper(HuggingFaceEmbeddings):
    def embed_query(self, text: str):
        return super().embed_query(f"query: {text}")
    

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}. device name: {torch.cuda.get_device_name(0) if device=='cuda' else 'cpu'}")  # Debug line
embedding_model = E5QueryWrapper(
    model_name="intfloat/e5-large-v2",
    model_kwargs={"device": device},
    encode_kwargs={"normalize_embeddings": False}
)

vectorDb = Chroma(
    persist_directory=DB_FOLDER,
    embedding_function=embedding_model,
    collection_name="aws_docs_collection" 
)

print(f"Collection name: {vectorDb._collection.name}")
print(f"Total documents: {vectorDb._collection.count()}")
# print(f"Sample peek: {vectorDb._collection.peek(1)}")

retriever = vectorDb.as_retriever(search_kwargs={"k": 100}, search_type="similarity")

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

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-pro",
    temperature=1.0,
    google_api_key="AIzaSyCa5mGVOROZZWVEOxNU4uDIcs8JuBz1vjw",
    max_tokens=None
)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    return_source_documents=True,
    chain_type="stuff", 
    chain_type_kwargs={"prompt": rag_prompt}
)

conv_chain = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=retriever,
    combine_docs_chain_kwargs={"prompt": rag_prompt},
    return_source_documents=True
)

def run_query(query: str, k: int = 3):

    q_vec = embedding_model.embed_query(query)
    print(f"Query embedding dim: {len(q_vec)}")

    # top_docs = vectorDb.similarity_search(query, k=k)
    # print("\nTop documents (similarity_search):")
    # for i, d in enumerate(top_docs, 1):
    #     print(f"--- Doc {i} ---\n{d.page_content[:500]}\n")

    retriever.search_kwargs["k"] = k

    result = qa_chain({"query": query})
    # print("Complete result object: ", result)
    print("\nLLM Answer:", result['result'])
    # print("\nSource Documents from chain:")
    # for doc in result['source_documents']:
    #     print("---\n", doc.page_content[:500])

def chat(k: int = 10):
    print("RAG Assistant started. Type 'bye' to exit.\n")
    chat_history = []
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"bye", "exit", "quit"}:
            print("Assistant: Goodbye.")
            break
        if not user_input:
            continue
        retriever.search_kwargs["k"] = k
        result = conv_chain({"question": user_input, "chat_history": chat_history})
        print("Complete result object: ", result)
        answer = result.get("answer", "")
        print(f"Assistant: {answer}")
        chat_history.append((user_input, answer))

if __name__ == "__main__":
    sample_query = "How to setup load balancer in AWS Elastic Beanstalk? List out the steps"
    # run_query(sample_query, k=100)
    chat(k=100)