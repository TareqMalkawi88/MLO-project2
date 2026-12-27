
"""HTTP entry point for the agent, used by the Kubernetes deployment.

agent.agent is an interactive CLI, which cannot serve requests in a pod.

GET  /healthz                    -> liveness/readiness and active config
POST /chat {"message": "..."}    -> {"answer": "..."}
"""

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from guardrails.security import inspect_input
from opentelemetry.trace import Status, StatusCode

from agent.agent import MODEL, TOOL_SCHEMA_MODE, run_agent
from observability.telemetry import start_metrics_server, tracer

PORT = int(os.getenv("AGENT_PORT", "8080"))
MAX_BODY_BYTES = 16 * 1024

FAILURE_PREFIXES = (
    "Prediction error:",
    "LLM error:",
    "The LLM did not call",
    "Invalid tool call.",
)


class AgentHandler(BaseHTTPRequestHandler):
    timeout = 30

    def _reply(self, status: int, body: dict):
        payload = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path != "/healthz":
            self._reply(404, {"error": "Not found"})
            return

        self._reply(200, {
            "status": "ok",
            "model": MODEL,
            "tool_schema_mode": TOOL_SCHEMA_MODE,
        })

    def do_POST(self):
        if self.path != "/chat":
            self._reply(404, {"error": "Not found"})
            return

        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            length = -1

        if length < 0:
            self._reply(
                411,
                {"error": "A valid Content-Length is required"}
            )
            return

        if length > MAX_BODY_BYTES:
            self.close_connection = True
            self._reply(413, {"error": "Request is too large"})
            return

        try:
            body = json.loads(self.rfile.read(length))
            message = body["message"]

            if not isinstance(message, str) or not message.strip():
                raise ValueError

        except (ValueError, KeyError, TypeError):
            self._reply(
                400,
                {"error": 'Expected {"message": "text"}'}
            )
            return

        # Apply security guardrails before calling the LLM.
        guardrail_result = inspect_input(message)

        if guardrail_result.action == "reject":
            self._reply(400, {
                "error": guardrail_result.reason
            })
            return

        if guardrail_result.action == "block":
            self._reply(403, {
                "error": guardrail_result.reason
            })
            return

        # Use sanitized input.
        # Original personal information is never sent to the LLM.
        message = guardrail_result.message

        # The parent span joins the LLM and tool spans into one trace.
        with tracer.start_as_current_span("agent.request") as span:
            answer = run_agent(message)

            if answer.startswith(FAILURE_PREFIXES):
                span.set_status(Status(StatusCode.ERROR))

        self._reply(200, {"answer": answer})

    def log_message(self, format, *args):
        # Log only the request line and status, never the message body.
        if self.path != "/healthz":
            super().log_message(format, *args)


def main():
    start_metrics_server()

    print(
        f"[AGENT] Listening on :{PORT} "
        f"({MODEL}, {TOOL_SCHEMA_MODE})",
        flush=True
    )

    ThreadingHTTPServer(
        ("0.0.0.0", PORT),
        AgentHandler
    ).serve_forever()


if __name__ == "__main__":
    main()
