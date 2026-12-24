import os
from dotenv import load_dotenv
load_dotenv() 
from mcp.server.fastmcp import FastMCP
from tavily import TavilyClient

mcp=FastMCP("WebSearchServer", stateless_http=True)
tavily=TavilyClient(api_key=os.environ['TAVILY_API_KEY'])

@mcp.tool()
def web_search(query:str,max_results:int=3)->str:
    """search the live web when internal documentation is insuffiecient"""
    response=tavily.search(query=query,max_results=max_results)
    results=response.get("results",[])
    if not results:
        return "NO WEB_RESULTS"
    return "\n\n --- \n\n".join(
        f"[Web:{r['title']} ({r['url']})]\n{r['content']}" for r in results
    )

if __name__=="__main__":
    mcp.run(transport="streamable-http")

   