# corrective-rag: RAG that checks its search results first

[![CI](https://github.com/NHTanvir/corrective-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/NHTanvir/corrective-rag/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**corrective-rag** adds a check between search and answer. Claude grades every passage, throws out the irrelevant ones, and searches again with better words when something is missing. If nothing useful turns up, you get "no answer" instead of a guess.

## What is corrective RAG?

Search always returns something, even when nothing fits. Normal RAG passes that to the model, which may then answer from the wrong text. Corrective RAG (CRAG) grades the results first and acts on the grade. The idea comes from [Yan et al., 2024](https://arxiv.org/abs/2401.15884). The paper trains a small grading model and falls back to web search. This project uses Claude as the grader and lets you choose the fallback.

```mermaid
flowchart LR
    Q[Question] --> S[Search]
    S --> G[Claude grades each passage]
    G -->|something is missing| R[Better query]
    R --> S
    G -->|enough| A[Answer from the good passages]
    G -->|nothing useful| N[No answer]
```

## Install

```bash
pip install git+https://github.com/NHTanvir/corrective-rag
```

## Add it to your own search

Bring any search function: a vector database, Elasticsearch or your own code. It gets a query and a limit, and returns passages.

```python
from corrective_rag import CorrectiveRAG, Passage

def search(query: str, limit: int) -> list[Passage]:
    rows = my_vector_db.query(query, top_k=limit)
    return [Passage(row.id, row.text) for row in rows]

result = CorrectiveRAG(search).ask("How long is the warranty?")

print(result.status)     # "answered", "partial" or "no_answer"
print(result.text)
print(result.missing)    # what the passages did not cover
for grade in result.grades:
    print(grade.passage.id, grade.verdict, grade.reason)
```

`CorrectiveRAG` also takes `fallback=`, a second search function such as a web search. It is used once, only when your own search found nothing useful. Its results are graded too.

## License

MIT
