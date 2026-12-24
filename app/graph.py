
from typing import Literal,TypedDict
from pydantic import BaseModel,Field
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph,START,END

class GradeDecision(BaseModel):
    sufficient:bool =Field(
        description="True ONLY if the retrieved docs directly and completely answer the user question"
    )
    rewritten_query:str=Field(
        description="Optimized web search query if sufficient is False; otherwise empty."
    )
    reason:str=Field(
        description="Brief Justification for the grading decision")

class RAGState(TypedDict):
    question: str
    internal_context:str
    web_content:str
    route_taken:Literal["internal_only","web_fallback"]
    rewritten_query:str
    answer:str

def build_rag_graph(tools_by_name:dict):
    llm=ChatGroq(model="openai/gpt-oss-120b",temperature=0)
    grader_llm=llm.with_structured_output(GradeDecision)

    async def retrieve_internal(state:RAGState):
        res=await tools_by_name["search_internal_docs"].ainvoke(
            {"query":state["question"],"k":4}
        )

        return {"internal_context":res}

    async def grade_and_route(state:RAGState):
        prompt=(
            f"Question: {state['question']}\n\n"
            f"Retrieved Internal Docs:\n{state['internal_context']}\n\n"
            "Decide if the internal docs suffice to answer accurately without guessing."
        )
        decision:GradeDecision=await grader_llm.ainvoke(prompt)
        if decision.sufficient:
            return {"route_taken":"interbal_only","rewritten_query":""}
        return {
            "route_taken":decision.rewritten_query or state["question"],
        }

    async def search_web(state:RAGState):
        res=await tools_by_name["web_search"].ainvoke(
            {'query':state["rewritten_query"],"max_results":3}
        )

        return {"web_content":res}


    async def generate_answer(state:RAGState):
        context = state["internal_context"]
        if state["route_taken"]=="web_fallback":
            context += f"\n\n=== LIVE WEB FALLBACK ===\n{state.get('web_context', '')}"

        prompt=(
             "Answer the question strictly using the provided context. "
            "Cite sources inline using [Source: ...] or [Web: ...].\n\n"
            f"Context:\n{context}\n\nQuestion: {state['question']}"
        )

        msg=await llm.ainvoke(prompt)
        return {"answer:": msg.content}

    def next_step(state:RAGState):
        return "search_web" if state["route_taken"]=="web_fallback" else "generate_answer"

    graph=StateGraph(RAGState)
    graph.add_node("retrieve_internal",retrieve_internal)
    graph.add_node("grade_and_route",grade_and_route)
    graph.add_node("search_web",search_web)
    graph.add_node("generate_answer",generate_answer)

    graph.add_edge(START, "retrieve_internal")
    graph.add_edge("retrieve_internal", "grade_and_route")
    graph.add_conditional_edges("grade_and_route", next_step)
    graph.add_edge("search_web", "generate_answer")
    graph.add_edge("generate_answer", END)

    return graph.compile()


