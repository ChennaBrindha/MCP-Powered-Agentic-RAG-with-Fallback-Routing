import asyncio
import json
import sys
import urllib.parse
import urllib.request
from datasets import load_dataset
from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient

from .graph import build_rag_graph

load_dotenv()

async def main():
    client = MultiServerMCPClient(
        {
            "rag": {
                "transport": "stdio",
                "command": sys.executable,
                "args": ["servers/rag_server.py"],
            },
            "search": {
                "transport": "streamable-http",
                "url": "http://localhost:8000/mcp",
            },
        }
    )

    tools = await client.get_tools()
    tools_by_name = {t.name: t for t in tools}

    ingest_status = await tools_by_name["ingest_directory"].ainvoke(
        {"data_dir": "./data/techqa"}
    )
    print(f"Ingestion: {ingest_status}")

    app = build_rag_graph(tools_by_name)

    # Pull 2 real questions from TechQA (routes -> internal_only) + 1 web fallback
    techqa_samples = load_dataset("rungalileo/ragbench", "techqa", split="test[:2]")
    test_queries = [row["question"] for row in techqa_samples] + [
        "What is the latest stable release of LangGraph?"
    ]

    for q in test_queries:
        print(f"\n=== QUERY: {q} ===")
        result = await app.ainvoke({"question": q})
        print(f"Returned keys: {list(result.keys())}")
        print(f"Route Taken: {result.get('route_taken')}")
        print(f"Answer:\n{result.get('answer', result)}")

if __name__ == "__main__":
    asyncio.run(main())
#uv run python -m app.main ,uv run python servers/search_server.py- torun