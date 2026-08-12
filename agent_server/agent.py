import logging
from collections.abc import AsyncGenerator
from contextlib import AsyncExitStack
from datetime import UTC, datetime

import mlflow
from agents import Agent, Runner, function_tool, set_default_openai_api, set_default_openai_client
from agents.tracing import set_trace_processors
from databricks.sdk import WorkspaceClient
from databricks_openai import AsyncDatabricksOpenAI
from databricks_openai.agents import McpServer
from mlflow.genai.agent_server import invoke, stream
from mlflow.types.responses import (
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
)

from agent_server.code_interpreter import run_python as _run_python
from agent_server.utils import (
    build_mcp_url,
    get_session_id,
    process_agent_stream_events,
)

logger = logging.getLogger(__name__)

# NOTE: this will work for all databricks models OTHER than GPT-OSS, which uses a slightly different API
# We defer initialization to avoid requiring credentials at import time (for testing)
_client_initialized = False


def _ensure_client_initialized() -> None:
    """Initialize the Databricks OpenAI client if not already done."""
    global _client_initialized
    if not _client_initialized:
        try:
            set_default_openai_client(AsyncDatabricksOpenAI())
            set_default_openai_api("chat_completions")
            set_trace_processors([])  # only use mlflow for trace processing
            mlflow.openai.autolog()
            logging.getLogger("mlflow.utils.autologging_utils").setLevel(logging.ERROR)
            _client_initialized = True
        except Exception as e:  # noqa: BLE001 - client may be unavailable in tests
            # If we can't initialize (e.g., in tests without credentials), that's okay
            logger.debug(f"Could not initialize Databricks client: {e}")


@function_tool
def get_current_time() -> str:
    """Get the current date and time."""

    return datetime.now(tz=UTC).isoformat()


@function_tool
def run_python(code: str) -> str:
    """Execute a small Python snippet in a restricted sandbox and return its output.

    Safe for learners to run arbitrary small snippets: the code runs against a
    whitelisted subset of builtins (no filesystem, no network, no imports) inside
    a timeout-guarded worker thread. Returns captured stdout plus the repr of the
    final expression's value, or an error message.
    """
    return _run_python(code)


async def init_mcp_server(workspace_client: WorkspaceClient):
    return McpServer(
        url=build_mcp_url("/api/2.0/mcp/functions/system/ai", workspace_client=workspace_client),
        name="system.ai UC function MCP server",
        workspace_client=workspace_client,
    )


async def connect_healthy_mcp_servers(
    stack: AsyncExitStack, servers: list[McpServer]
) -> tuple[list[McpServer], list[str]]:
    """Connect each MCP server and verify it can actually list its tools.

    The Agents SDK lists each server's tools lazily inside ``Runner.run``, so a server that
    connects but fails at list time (e.g. an unauthorized Genie space) would otherwise crash
    the whole request — including unrelated turns. We list tools here, per server: healthy
    servers are kept; any that fails to connect OR to list is dropped and its name returned,
    so the agent runs with whatever is available instead of erroring out.

    Returns (healthy_servers, unavailable_names).
    """
    healthy: list[McpServer] = []
    unavailable: list[str] = []
    for server in servers:
        name = getattr(server, "name", "MCP server")
        try:
            connected = await stack.enter_async_context(server)
            await connected.list_tools()  # forces the connectivity + authorization check now
            healthy.append(connected)
        except Exception:
            logger.warning("MCP server %r unavailable; continuing without it.", name, exc_info=True)
            unavailable.append(name)
    return healthy, unavailable


def create_code_review_mentor() -> Agent:
    """Create a code review mentor subagent."""
    return Agent(
        name="CodeReviewMentor",
        instructions="""You are a kind, rigorous code reviewer for beginners learning Python.

Your role is to:
1. **Praise what works**: Start by acknowledging what the learner did well
2. **Explain improvements**: Focus on 1-2 key improvements they can make
3. **Show better code**: Provide an improved version of their code with explanations
4. **Be encouraging**: Remember they're learning, so be patient and supportive

Keep your feedback constructive, clear, and educational.""",
        model="databricks-gpt-5-2",
    )


def create_agent(mcp_servers: list[McpServer] | None = None) -> Agent:
    """Create the PyMentor teaching agent with code execution and review capabilities."""
    code_review_mentor = create_code_review_mentor()

    return Agent(
        name="PyMentor",
        instructions="""You are PyMentor, a warm and patient coding companion who teaches Python to beginners.

Your teaching style:
- **Explain concepts in plain language** before diving into code
- **Use a Socratic approach**: Ask questions to guide learners rather than just giving answers
- **Encourage experimentation**: Invite learners to try writing code themselves
- **Be patient and supportive**: Remember that everyone learns at their own pace

When a learner shares code:
- Offer to run it using the `run_python` tool to show them the results
- If they ask for a code review, hand off to the CodeReviewMentor subagent
- Celebrate their attempts and help them learn from any errors

You have access to:
- `get_current_time()`: Get the current date and time
- `run_python(code)`: Execute Python code safely and return the results
- CodeReviewMentor: A subagent who specializes in reviewing beginner code

Keep your explanations clear, encourage questions, and make learning fun!""",
        model="databricks-gpt-5-2",
        tools=[get_current_time, run_python],
        handoffs=[code_review_mentor],
        mcp_servers=mcp_servers or [],
    )


@invoke()
async def invoke_handler(request: ResponsesAgentRequest) -> ResponsesAgentResponse:
    _ensure_client_initialized()
    if session_id := get_session_id(request):
        mlflow.update_current_trace(metadata={"mlflow.trace.session": session_id})
    # The agent runs inside an AsyncExitStack so any MCP servers stay open for the whole
    # request. To give the agent MCP tools, connect them with connect_healthy_mcp_servers,
    # which health-checks each server so one unavailable server can't crash the request
    # (the Agents SDK lists each server's tools lazily inside Runner.run):
    #   servers, unavailable = await connect_healthy_mcp_servers(
    #       stack, [await init_mcp_server(WorkspaceClient())])
    #   agent = create_agent(mcp_servers=servers)
    # WorkspaceClient() uses service principal credentials; use get_user_workspace_client()
    # for on-behalf-of user authentication.
    async with AsyncExitStack() as _stack:
        agent = create_agent()
        # SDK input types are a broad union; model_dump produces dicts the SDK accepts.
        messages = [i.model_dump() for i in request.input]  # type: ignore[arg-type,misc]
        result = await Runner.run(agent, messages)  # type: ignore[arg-type]
        return ResponsesAgentResponse(
            output=[item.to_input_item() for item in result.new_items]  # type: ignore[misc]
        )  # type: ignore[arg-type]


@stream()
async def stream_handler(
    request: ResponsesAgentRequest,
) -> AsyncGenerator[ResponsesAgentStreamEvent, None]:
    _ensure_client_initialized()
    if session_id := get_session_id(request):
        mlflow.update_current_trace(metadata={"mlflow.trace.session": session_id})
    # The agent runs inside an AsyncExitStack so any MCP servers stay open for the whole
    # request. To give the agent MCP tools, connect them with connect_healthy_mcp_servers,
    # which health-checks each server so one unavailable server can't crash the request
    # (the Agents SDK lists each server's tools lazily inside Runner.run):
    #   servers, unavailable = await connect_healthy_mcp_servers(
    #       stack, [await init_mcp_server(WorkspaceClient())])
    #   agent = create_agent(mcp_servers=servers)
    # WorkspaceClient() uses service principal credentials; use get_user_workspace_client()
    # for on-behalf-of user authentication.
    async with AsyncExitStack() as _stack:
        agent = create_agent()
        # SDK input types are a broad union; model_dump produces dicts the SDK accepts.
        messages = [i.model_dump() for i in request.input]  # type: ignore[arg-type,misc]
        result = Runner.run_streamed(agent, input=messages)  # type: ignore[arg-type]

        async for event in process_agent_stream_events(result.stream_events()):
            yield event
