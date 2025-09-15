from pathlib import Path
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
import google.generativeai as genai

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

pdf_path = Path(__file__).parent / "nodejs.pdf"

loader = PyPDFLoader(file_path=pdf_path)
docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

split_docs = text_splitter.split_documents(documents=docs)


embedder = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001", google_api_key=api_key
)

# vector_store = QdrantVectorStore.from_documents(
#     documents=[],
#     url="http://localhost:6333",
#     collection_name="learning_langchain",
#     embedding=embedder,
# )

# vector_store.add_documents(documents=split_docs)


retriever = QdrantVectorStore.from_existing_collection(
    url="http://localhost:6333",
    collection_name="learning_langchain",
    embedding=embedder,
)


relevant_chunks = retriever.similarity_search(query="What is FS module?")

book_name = Path(docs[0].metadata.get("source", "nodejs.pdf")).stem  # "nodejs"
author_name = docs[0].metadata.get("author", "Unknown Author")

# Include in formatted_chunks
formatted_chunks = "\n\n".join(
    [
        f"Page {doc.metadata.get('page', 'N/A')}: {doc.page_content}"
        for doc in relevant_chunks
    ]
)


formatted_chunks = (
    f"Book Name: {book_name}\nAuthor: {author_name}\n\n{formatted_chunks}"
)

SYSTEM_PROMPT = f"""
You are a helpful AI assistant. 
Always answer strictly based on the given context.

Instructions:
- Answer in exact human way / tone. Use Hinglish language mixed with bhojpuri language.
- Provide a clear and concise answer to the query using only the context.
-At the end of the answer, include a proper reference/citation in the following format:
    Reference: "Book Name", Author Name, Page Number(s)
- If multiple chunks are used, include all relevant page numbers.
- Do not invent information not present in the context.
- Output format must be plain text, not JSON.

Context:
{formatted_chunks}
"""


model = genai.GenerativeModel("gemini-1.5-flash")

chat = model.start_chat()


response = chat.send_message(
    f"{SYSTEM_PROMPT}\n\nQuestion: How to write file system code in nodeJs to read a text file ?"
)

print("\n--- AI Response ---\n")
print(response.text)
