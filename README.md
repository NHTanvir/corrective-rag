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

## Try it on a folder

From a clone of this repository:

```bash
export ANTHROPIC_API_KEY=...
corrective-rag examples/docs "How long is the battery warranty?" --grades
corrective-rag examples/docs "Can I ride in heavy rain?"    # not in the documents
```

`--grades` shows every query and why each passage was kept or dropped. The folder can hold `.md`, `.rst` and `.txt` files. The search runs on your computer with BM25, so you need no vector database.

Exit codes: `0` answered, `1` no answer found, `2` error.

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

## How it decides

| Grades | What happens |
|---|---|
| Good passages cover the question | Answer from them |
| Something is missing | Search again with a new query, up to `max_searches` (3) |
| Still missing after that | Answer, with status `partial` and the gap in `missing` |
| Nothing useful | Try `fallback` if there is one, else `no_answer` |

A question costs one Claude call per search, plus one for the answer. With `no_answer`, that last call is never made.

## Limits

- The grader is a model too, so it can drop a good passage or keep a bad one. Look at `grades` when an answer surprises you.
- It is slower and costs more than plain RAG.
- The tests use a stand-in for the Claude API. Answer quality has not been measured.

## Related

[agentic-rag](https://github.com/NHTanvir/agentic-rag) lets Claude run the search itself, [contextual-retrieval-rag](https://github.com/NHTanvir/contextual-retrieval-rag) improves the chunks, [rag-evaluation](https://github.com/NHTanvir/rag-evaluation) scores answers.

## License

MIT
