import contextlib
import io
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

from corrective_rag import FolderSearch
from corrective_rag.cli import main
from corrective_rag.folder import chunks

DOCS = Path(__file__).parent.parent / "examples/docs"


class Folder(unittest.TestCase):
    def test_chunks_keep_every_line(self):
        text = "intro\n\n# A\nx\n\n" + "\n\n".join("word " * 60 for _ in range(12)) + "\n# B\nend"
        found = chunks(text)
        self.assertEqual([found[0], found[-1][1]], [(1, "intro"), "# B\nend"])
        lines = text.splitlines()
        for start, chunk in found:
            self.assertEqual(chunk.splitlines()[0], lines[start - 1])
        self.assertEqual(" ".join(" ".join(c for _, c in found).split()), " ".join(text.split()))
        self.assertEqual(chunks(" \n\n"), [])

    def test_search(self):
        search = FolderSearch(DOCS)
        self.assertEqual(search("battery warranty", 1)[0].id, "warranty.md:5")
        self.assertEqual(search("zebra", 5), [])

    def test_folder_mistakes(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "a.py").write_text("x")
            for path in (folder, folder + "/missing"):
                with self.assertRaises(ValueError):
                    FolderSearch(path)


class FakeApi(BaseHTTPRequestHandler):
    """Stands in for the Claude API, so the real SDK is used in the tests."""

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["content-length"])))
        self.server.requests.append(request)
        if "format" in request["output_config"]:
            grades = [{"number": 1, "reason": "gives the period", "verdict": self.server.verdict}]
            text = json.dumps({"grades": grades, "missing": "", "query": ""})
        else:
            text = "Batteries have 6 months [1]."
        body = json.dumps({
            "id": "m", "type": "message", "role": "assistant", "model": "x",
            "content": [{"type": "text", "text": text}], "stop_reason": self.server.stop, "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }).encode()  # fmt: skip
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass


class Cli(unittest.TestCase):
    def setUp(self):
        self.server = HTTPServer(("127.0.0.1", 0), FakeApi)
        self.server.requests, self.server.stop, self.server.verdict = [], "end_turn", "relevant"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        url = f"http://127.0.0.1:{self.server.server_port}"
        patch = mock.patch.dict(os.environ, {"ANTHROPIC_BASE_URL": url, "ANTHROPIC_API_KEY": "test"})
        patch.start()
        self.addCleanup(patch.stop)

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            return main([str(DOCS), "How long is the battery warranty?", *argv]), out.getvalue(), err.getvalue()

    def test_answer(self):
        code, out, err = self.run_cli("--grades")
        self.assertEqual((code, out), (0, "Batteries have 6 months [1].\nSources: warranty.md:5\n"), err)
        self.assertIn("gives the period", err)
        self.assertEqual([r["fallbacks"] for r in self.server.requests], ["default", "default"])

    def test_no_answer(self):
        self.server.verdict = "irrelevant"
        code, out, _ = self.run_cli()
        self.assertEqual((code, "found nothing" in out), (1, True))
        self.assertTrue(all("format" in r["output_config"] for r in self.server.requests))

    def test_refusal(self):
        self.server.stop = "refusal"
        code, _, err = self.run_cli()
        self.assertEqual((code, "declined" in err), (2, True))


if __name__ == "__main__":
    unittest.main()
