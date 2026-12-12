"""Ask questions about a folder of text files, with graded search results."""

import argparse
import sys

from . import __version__
from .claude import MODEL, Claude, ModelError
from .folder import FolderSearch
from .pipeline import CorrectiveRAG, Result


def ask(args: argparse.Namespace) -> Result:
    import anthropic

    search = FolderSearch(args.folder)
    try:
        rag = CorrectiveRAG(search, Claude(args.model), limit=args.limit, max_searches=args.max_searches)
        return rag.ask(args.question)
    except anthropic.AnthropicError as error:
        raise ModelError(str(error)) from error
    except TypeError as error:  # how the SDK reports missing credentials
        if "authentication" not in str(error):
            raise
        raise ModelError("no credentials, set ANTHROPIC_API_KEY") from error


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="corrective-rag", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("folder")
    parser.add_argument("question")
    parser.add_argument("--limit", type=int, default=6, help="passages per search")
    parser.add_argument("--max-searches", type=int, default=3)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--grades", action="store_true", help="show every query and grade")
    args = parser.parse_args(argv)
    try:
        result = ask(args)
    except (OSError, ValueError, ModelError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.grades:
        for query in result.queries:
            print(f"searched    {query}", file=sys.stderr)
        for grade in result.grades:
            print(f"{grade.verdict:11} {grade.passage.id}  {grade.reason}", file=sys.stderr)
    print(result.text)
    for number, passage in enumerate(result.cited, 1):
        print(f"{'Sources: ' if number == 1 else '         '}{passage.id}")
    if result.status == "partial":
        print(f"warning: not covered: {result.missing}", file=sys.stderr)
    if result.bad_citations:
        print(f"warning: these citations match no passage: {result.bad_citations}", file=sys.stderr)
    return 1 if result.status == "no_answer" else 0


if __name__ == "__main__":
    sys.exit(main())
