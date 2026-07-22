# Se lee el docmento dentro de data/sample.txt
# python -m src.main ingest data/sample.txt

import argparse
import uuid
from src.ingestion import ingest
from src.graph import build_graph, ask


def cmd_ingest(args: argparse.Namespace) -> None:
    ingest(args.path)


def cmd_query(args: argparse.Namespace) -> None:
    graph = build_graph()
    thread_id = args.user or str(uuid.uuid4())
    result = ask(graph, args.question, thread_id=thread_id)
    _print_result(result)


def cmd_chat(args: argparse.Namespace) -> None:
    graph = build_graph()
    thread_id = args.user or str(uuid.uuid4())
    print(f"[chat] Session/user id: {thread_id} (type 'exit' to quit)\n")
    while True:
        question = input("You: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        result = ask(graph, question, thread_id=thread_id)
        print(f"Assistant: {result['answer']}\n")


def _print_result(result: dict) -> None:
    print("\n--- Answer ---")
    print(result["answer"])
    print("\n--- Sources used ---")
    for i, doc in enumerate(result["context"], start=1):
        source = doc.metadata.get("source", "unknown")
        snippet = doc.page_content[:120].replace("\n", " ")
        print(f"[{i}] {source} :: {snippet}...")


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG system (LangChain + LangGraph + PGVector)")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_ingest = subparsers.add_parser("ingest", help="Ingest a file or directory into the vector store")
    p_ingest.add_argument("path", help="Path to a file or directory to ingest")
    p_ingest.set_defaults(func=cmd_ingest)

    p_query = subparsers.add_parser("query", help="Ask a single question")
    p_query.add_argument("question", help="The question to ask")
    p_query.add_argument("--user", help="Optional user/session id to attach chat history to", default=None)
    p_query.set_defaults(func=cmd_query)

    p_chat = subparsers.add_parser("chat", help="Interactive multi-turn chat session")
    p_chat.add_argument("--user", help="Optional user/session id", default=None)
    p_chat.set_defaults(func=cmd_chat)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
