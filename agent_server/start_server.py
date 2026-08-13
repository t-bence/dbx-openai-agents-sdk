from pathlib import Path

from dotenv import load_dotenv
from fastapi.responses import HTMLResponse
from mlflow.genai.agent_server import AgentServer, setup_mlflow_git_based_version_tracking

# Load env vars from .env before importing the agent for proper auth
load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env", override=True)

# Need to import the agent to register the functions with the server
import agent_server.agent  # noqa: F401 - side-effectful import that registers @invoke/@stream handlers

agent_server_app = AgentServer("ResponsesAgent", enable_chat_proxy=True)
# Define the app as a module level variable to enable multiple workers
app = agent_server_app.app
setup_mlflow_git_based_version_tracking()

# Serve the minimal single-page chat UI at "/". This route is registered on the
# FastAPI app itself, so it takes precedence over the chat proxy and needs no
# separate frontend server.
_FRONTEND_INDEX = Path(__file__).parent.parent / "frontend" / "index.html"


@app.get("/", include_in_schema=False)
async def index() -> HTMLResponse:
    return HTMLResponse(_FRONTEND_INDEX.read_text())


def main():
    agent_server_app.run(app_import_string="agent_server.start_server:app")
