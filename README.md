MCP-Powered Agentic RAG with Fallback Routing: Connect a vector store and live web search through MCP servers so the agent checks internal docs first, grades relevance, and falls back to search when coverage is weak. -lest's bud this

uv run python -c "
import urllib.request, zipfile, io, shutil, pathlib

url = 'https://github.com'
print('Downloading FastMCP archive...')
data = urllib.request.urlopen(url).read()

with zipfile.ZipFile(io.BytesIO(data)) as z:
    for member in z.namelist():
        if member.startswith('fastmcp-main/docs/') and not member.endswith('/'):
            rel_path = pathlib.Path(member).relative_to('fastmcp-main/docs')
            dest = pathlib.Path('data/fastmcp_docs') / rel_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(z.read(member))

print('Done! Saved FastMCP docs to data/fastmcp_docs')
"
