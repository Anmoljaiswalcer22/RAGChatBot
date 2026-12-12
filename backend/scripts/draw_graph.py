"""Print or save the Self-RAG graph diagram (no API keys needed).

    python -m scripts.draw_graph            # prints Mermaid text (paste into https://mermaid.live)
    python -m scripts.draw_graph --png      # saves graph.png (uses the mermaid.ink web service)
"""
import argparse

from app.graph.builder import build_graph
from app.graph.edges import Router
from app.graph.nodes import GraphDeps


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--png", action="store_true")
    a = p.parse_args()

    # Dummy dependencies: drawing the graph never calls them.
    deps = GraphDeps(llm=None, grader_llm=None, retrieve=lambda q: [], web_search=lambda q: [],
                     knowledge_sources=lambda: [])
    graph = build_graph(deps, Router(web_available=lambda: True)).get_graph()

    if a.png:
        with open("graph.png", "wb") as f:
            f.write(graph.draw_mermaid_png())
        print("Saved graph.png")
    else:
        print(graph.draw_mermaid())


if __name__ == "__main__":
    main()
