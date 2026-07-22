# Generamos la query/generation del sistema RAG
from typing import List, TypedDict, Annotated
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from src.config import settings
from src.vectorstore import get_vector_store

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions using ONLY the "
    "provided context. If the answer isn't contained in the context, say "
    "you don't have enough information — do not make anything up.\n\n"
    "Context:\n{context}"
)

_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("placeholder", "{chat_history}"),
        ("human", "{question}"),
    ]
)


class RAGState(TypedDict):
    question: str
    chat_history: Annotated[List[BaseMessage], add_messages]
    context: List[Document]
    answer: str


def _format_context(docs: List[Document]) -> str:
    if not docs:
        return "(no relevant context found)"
    blocks = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        blocks.append(f"[{i}] (source: {source})\n{doc.page_content}")
    return "\n\n".join(blocks)

# Simplemente construccion del grafo
def build_graph():
    store = get_vector_store()
    llm = ChatOpenAI(model=settings.CHAT_MODEL, api_key=settings.OPENAI_API_KEY, temperature=0)

    def retrieve(state: RAGState) -> dict:
        docs = store.similarity_search(state["question"], k=settings.TOP_K)
        return {"context": docs}

    def generate(state: RAGState) -> dict:
        context_text = _format_context(state["context"])
        chain = _prompt | llm
        response = chain.invoke(
            {
                "context": context_text,
                "chat_history": state["chat_history"],
                "question": state["question"],
            }
        )
        return {
            "answer": response.content,
            "chat_history": [
                HumanMessage(content=state["question"]),
                AIMessage(content=response.content),
            ],
        }

    workflow = StateGraph(RAGState)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("generate", generate)
    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", END)

    checkpointer = MemorySaver()
    return workflow.compile(checkpointer=checkpointer)


def ask(graph, question: str, thread_id: str) -> dict:
    # Corremos la actual RAG del workflow
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke({"question": question}, config=config)
    return result
