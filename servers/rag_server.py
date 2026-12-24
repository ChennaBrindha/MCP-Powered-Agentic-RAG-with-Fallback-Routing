from pathlib import Path
from mcp.server.fastmcp import FastMCP
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, TextLoader

mcp = FastMCP("InternalRAGServer")

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma(
    collection_name="ibm_tickets_troubleshooting",  # No spaces allowed in Chroma collection names
    embedding_function=embeddings,
    persist_directory="./chroma_db",
)

@mcp.tool()
def ingest_directory(data_dir: str = "./data/techqa") -> str:
    """Load, chunk, and index all .txt files from the data directory into ChromaDB."""
    path = Path(data_dir)
    if not path.exists():
        return f"Directory {data_dir} does not exist."

    loader = DirectoryLoader(
        str(path),
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    docs = loader.load()
    if not docs:
        return f"No .txt files found in {data_dir}."

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = splitter.split_documents(docs)
    vectorstore.add_documents(chunks)
    return f"Indexed {len(chunks)} chunks from {len(docs)} files in {data_dir}."

@mcp.tool()
def search_internal_docs(query: str, k: int = 4) -> str:
    """Retrieve top-k chunks with relevance scores from internal docs."""
    results = vectorstore.similarity_search_with_relevance_scores(query, k=k)
    if not results:
        return "NO_DOCS_FOUND"
    formatted = []
    for doc, score in results:
        src = doc.metadata.get("source", "unknown")
        formatted.append(f"[Source: {src} | Score: {score:.2f}]\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted)

if __name__ == "__main__":
    mcp.run(transport="stdio")
