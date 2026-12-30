"""A small HTTP server that answers like the Responses API, for tests only. The real OpenAI SDK talks to it, so requests,
retries, timeouts and error classes are the SDK's own. The application has no such stand-in."""
import json, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

KEY = "sk-test-SECRETSECRET1234"


def text(t, phase="final_answer"):
    return {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed", "phase": phase, "content": [{"type": "output_text", "text": t, "annotations": []}]}
def refusal(t="I cannot help."):
    return {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed", "content": [{"type": "refusal", "refusal": t}]}
def think(i="rs_1"):
    return {"type": "reasoning", "id": i, "summary": [], "encrypted_content": "sealed-" + i}
def call(i, name, args=None, raw=None):
    return {"type": "function_call", "id": "fc_" + i, "call_id": "call_" + i, "name": name, "arguments": raw if raw is not None else json.dumps(args or {}), "status": "completed"}
def resp(*out, status="completed", why=None, error=None):
    return 200, {"id": "resp_1", "object": "response", "created_at": 1, "model": "stub-model-1", "status": status, "error": error, "incomplete_details": {"reason": why} if why else None, "output": list(out),
                 "parallel_tool_calls": True, "tool_choice": "auto", "tools": [], "metadata": {},
                 "usage": {"input_tokens": 100, "input_tokens_details": {"cached_tokens": 40}, "output_tokens": 20, "output_tokens_details": {"reasoning_tokens": 8}, "total_tokens": 120}}
def fail(status, code=None, message="Something about " + KEY, param=None):
    return status, {"error": {"message": message, "type": "error", "code": code, "param": param}}


class Stub:
    def __init__(self):
        self.answers, self.requests, self.lookups, self.lookup = [], [], 0, (200, {"id": "m", "object": "model", "created": 1, "owned_by": "x"})
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def reply(self, code, body):
                b = json.dumps(body).encode()
                try:
                    self.send_response(code); self.send_header("content-type", "application/json"); self.send_header("content-length", str(len(b))); self.send_header("retry-after-ms", "5"); self.end_headers(); self.wfile.write(b)
                except OSError:
                    pass                                    # the client gave up: that is the timeout test
            def do_GET(self):
                outer.lookups += 1; self.reply(*outer.lookup)
            def do_POST(self):
                q = json.loads(self.rfile.read(int(self.headers["content-length"])))
                outer.requests.append({"path": self.path, "auth": self.headers["authorization"], **q})
                a = outer.answers.pop(0) if len(outer.answers) > 1 else outer.answers[0]      # the last answer repeats
                if callable(a):
                    a = a(q)
                self.reply(*a)
        self.http = ThreadingHTTPServer(("127.0.0.1", 0), H); self.http.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.http.server_port}/v1"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def close(self): self.http.shutdown(); self.http.server_close()


def slow(_):
    time.sleep(1.5); return resp(text("late"))
