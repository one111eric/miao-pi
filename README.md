# miao-pi

A simple coding agent.

## Setup

Install Python 3.13.7 and synchronize the project environment:

```bash
uv python install 3.13.7
uv sync
```

## Run

Start the FastAPI development server:

```bash
uv run uvicorn app.service.server:app --reload --port 9091
```

The health endpoint is available at <http://127.0.0.1:9091/health>, and the
OpenAPI documentation is at <http://127.0.0.1:9091/api/v1/docs>.

> **Local development only.** The service has no authentication and can read
> and modify workspace files and run commands. Do not deploy it in production
> or expose it to other machines until authentication and thread ownership
> are implemented. Keep it bound to `127.0.0.1` (uvicorn's default); don't pass
> `--host 0.0.0.0`.

Invoke the agent:

```bash
curl -X POST http://127.0.0.1:9091/invoke \
  -H 'Content-Type: application/json' \
  -d '{"message":"Explain recursion in one sentence."}'
```

The response includes a `thread_id`. Send it back to continue the same
conversation:

```bash
curl -X POST http://127.0.0.1:9091/invoke \
  -H 'Content-Type: application/json' \
  -d '{"message":"Now give an example.","thread_id":"<thread_id from the first response>"}'
```

A thread handles one request at a time: sending another message to a thread
whose previous request is still running returns `409 Conflict`.

Conversations are kept in memory only: they're lost on restart, and threads
unused for `THREAD_TTL` seconds (or beyond `MAX_THREADS`) are deleted.

## Workspace context

The agent is restricted to one workspace and reads `AGENTS.md`, falling back
to `README.md`, before each model call:

```env
WORKSPACE_ROOT=/path/to/project
WORKSPACE_DENIED_PATHS=["*.pem", "config/private"]
WORKSPACE_CONTEXT_MAX_CHARS=20000
```

Paths outside the workspace and symlink escapes are rejected. The patterns
`.env*`, `.git`, and `.claude` (local coding-agent settings) are always denied
at any depth; `WORKSPACE_DENIED_PATHS` adds to them. Secrets must be covered
by these patterns: `.gitignore` only keeps noise out of `find` and `grep`, and
the agent doesn't read your global git ignore file. Patterns are case-insensitive globs. One without a `/`, such as
`*.pem`, matches a name at any depth. One with a `/`, such as
`config/private`, is relative to the workspace root and also denies
everything beneath it. `.env*` intentionally includes `.env.example`, so the
agent can't read environment templates either.

`WORKSPACE_ROOT` defaults to the server's current directory. Set it explicitly
in deployment so future file tools cannot modify the service itself by
accident.

## Tools

The agent inspects the workspace with four read-only tools, modeled on
[pi's coding agent](https://github.com/earendil-works/pi/tree/main/packages/coding-agent):

| Tool | Does | Caps |
| --- | --- | --- |
| `read` | Reads a text file, with `offset`/`limit` for large ones | 2000 lines or 50KB |
| `ls` | Lists a directory, including dotfiles | 500 entries |
| `find` | Finds files by glob pattern | 1000 results |
| `grep` | Searches file contents (Python regex or literal) | 100 matches, 500 chars per line |

Every output also stops at 50KB, and a cut output ends with a notice telling
the model how to get the rest. Paths are relative to the workspace root.
Denied paths are rejected by `read` and never appear in `ls`, `find`, or
`grep`. `find` and `grep` skip files matched by `.gitignore`, and binary
files are never shown.

It can also propose write and command tools. All pause for human approval
before they run; a denied or outside-workspace path is rejected without
requesting approval. `run_command` is offered only when the operating-system
sandbox passes its startup self-test.

| Tool | Does |
| --- | --- |
| `write_file` | Atomically replaces one UTF-8 text file; parent directories must exist; NUL text and leaf symlinks are rejected; input is capped at 1,000,000 characters. |
| `apply_patch` | Applies a text-only unified diff after verifying its context still matches; renames, NUL-containing sources, and leaf symlinks are rejected; input is capped at 1,000,000 characters. Multi-file I/O failures roll back earlier changes. |
| `run_command` | Runs an argv array from the workspace root in the OS sandbox. No shell is invoked automatically; an explicitly requested shell can interpret shell syntax. It has no network; output is capped and includes its exit or timeout status. |

The model can call tools repeatedly within one request, bounded by:

```env
AGENT_MAX_STEPS=25
AGENT_RUN_TIMEOUT=300
AGENT_RUN_BACKSTOP_TIMEOUT=60
```

`AGENT_MAX_STEPS` counts graph steps; each tool round takes two. When it runs
out, the agent stops and says so, and asking it to continue resumes with a
fresh budget. `AGENT_RUN_TIMEOUT` is a per-request deadline checked between
graph steps, so an approved write is allowed to finish and save its result; a
final model answer that completes just after the deadline is preserved.
`AGENT_RUN_BACKSTOP_TIMEOUT` is the additional last-resort cancellation window
for a genuinely stuck run.

## Approvals

Tools that change things pause the run until you approve or reject them.
None of the four read tools above do; the write and command tools do. When the agent asks
for one, `/invoke` returns:

```json
{
  "status": "awaiting_approval",
  "response": null,
  "thread_id": "...",
  "actions": [{"tool_call_id": "...", "tool": "...", "args": {}}]
}
```

Decide with one call, which covers every listed action and continues the
run:

```bash
curl -X POST http://127.0.0.1:9091/threads/<thread_id>/resume \
  -H 'Content-Type: application/json' \
  -d '{"approved": false, "note": "Use a smaller change."}'
```

A rejection reaches the model as the tool's result, note included, so it can
change its plan. The response has the same shape as `/invoke`: `completed`
with the reply, or `awaiting_approval` again. While a thread waits, a new
message to it returns `409`; a resume for a thread with nothing pending also
returns `409`. A waiting thread still expires after `THREAD_TTL`. The test
page shows pending actions with Approve and Reject buttons.

## Streaming

Use `POST /stream` with the same JSON body as `/invoke` to receive tokens and
tool activity as server-sent events:

```bash
curl -N http://127.0.0.1:9091/stream \
  -H 'Content-Type: application/json' \
  -d '{"message":"Read the README and summarize it."}'
```

Events are `token`, `tool_call`, `tool_result`, and one terminal event:
`done`, `awaiting_approval`, or `error`. Every payload includes `thread_id`;
it is also returned in the `X-Thread-ID` header. The `done` event contains
the saved final response, which replaces any provisional streamed text.

Continue an approval using `POST /threads/{thread_id}/resume/stream` with
the same decision body as `/threads/{thread_id}/resume`. The existing JSON
endpoints remain available. Disconnecting cancels the active run; reload
saved history before retrying an action whose result was interrupted.
Event payloads and error behavior are described in [docs/streaming.md](docs/streaming.md).

## Command sandbox

The commands the agent runs execute in the operating system's own sandbox:
Seatbelt on macOS, built in, or bubblewrap
on Linux (install the `bubblewrap` package). A sandboxed command:

- has no network access, not even to `localhost`;
- can write only inside the workspace;
- can read only the workspace, system directories, and paths you list;
- can't read or write files matched by `.env*`, `.git`, `.claude`, or your
  configured deny patterns. The rules protect files where they are, not
  names: a symlink named `.env.link` that points to `notes.txt` still
  reaches `notes.txt`, which is readable under its own name anyway;
- gets a clean environment, none of the service's variables;
- is killed, with everything it started, when it runs past its timeout
  (on macOS, processes that leave the command's process group are found by
  their sandbox and killed after it; see `docs/sandbox.md`). If any can't
  be ended, they may keep running, still sandboxed: the command fails,
  commands already running are stopped, and no further command runs until
  you restart the service.

```env
SANDBOX_BACKEND=auto            # or seatbelt, bubblewrap, off
SANDBOX_COMMAND_TIMEOUT=120
SANDBOX_READ_PATHS=["~/.local/share/uv/python", "~/.local/bin"]
```

`SANDBOX_READ_PATHS` is for toolchains installed under your home directory,
which is otherwise unreadable; the example covers uv. Dependency installs
can't work without network, so run those outside the sandbox. At startup
the service self-tests the sandbox and logs the result as `sandbox` in
`Startup complete`. If no sandbox works, command tools are simply not
offered; nothing ever runs unsandboxed.

The sandbox has opt-in tests that run real commands:

```bash
RUN_SANDBOX_TESTS=1 uv run pytest -m sandbox
```

Design, decisions, and known limits are in `docs/sandbox.md`.

## Test UI

A developer page for trying the agent in a browser. It streams reply text,
tool calls and results as they arrive, and shows each turn's status, request
id, and duration. Saved history is loaded when reopening the page and after
each stream, so expired or evicted conversations do not leave stale messages
displayed. It's off by default; turn it on in `.env`:

```env
DEV_UI_ENABLED=true
```

Then start the server as above and open <http://127.0.0.1:9091/ui/>. The
page also enables `GET /threads/{thread_id}/messages`, which returns a
conversation's saved messages, tool calls included.

There's no authentication yet, and the page shows file contents the tools
read, so keep the server bound to `127.0.0.1` (the default) while it's on.

## LLM client

`LLM` is a `langchain_openai.ChatOpenAI` subclass, so it can be passed directly
to LangChain chains and LangGraph nodes. It supports the OpenAI API and local
servers implementing the OpenAI-compatible chat-completions interface:

```python
from common.llm import LLM

# OpenAI (uses OPENAI_API_KEY when api_key is omitted)
openai_llm = LLM("gpt-4o-mini", temperature=0)

# OpenAI-compatible local server
local_llm = LLM("qwen2.5", base_url="http://localhost:11434/v1")

print(local_llm.invoke("Explain recursion in one sentence.").text)
```

Set the provider at application startup with environment variables. `LLM()`
then reads these values from `SvcSettings`; its explicit arguments still take
precedence when needed.

For local development, put them in `.env`; it is ignored by Git. Start from
`.env.example` and add the real `OPENAI_API_KEY` only to `.env`.

```bash
# Hosted OpenAI (the OpenAI SDK reads OPENAI_API_KEY)
LLM_PROVIDER=openai
LLM_MODEL=gpt-4o-mini

# OpenAI-compatible local server
LLM_PROVIDER=local
LLM_MODEL=qwen2.5
LLM_BASE_URL=http://localhost:11434/v1
```

After setting `OPENAI_API_KEY` in `.env`, run the opt-in live smoke test:

```bash
RUN_OPENAI_LIVE_TESTS=1 uv run pytest tests/integration/test_openai_llm.py
```

To test a local server, set `LLM_PROVIDER=local` and `LLM_BASE_URL` in `.env`,
then run:

```bash
RUN_LOCAL_LLM_LIVE_TESTS=1 uv run pytest tests/integration/test_openai_llm.py
```

## Quality checks

```bash
uv run black --check .
uv run isort --check-only .
uv run mypy
uv run pytest
```

To apply import and code formatting:

```bash
uv run isort .
uv run black .
```
