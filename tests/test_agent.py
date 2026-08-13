"""Test suite for the PyMentor agent.

These tests exercise agent construction and the (pure) helper functions. They
run with NO live Databricks connection — the UC-function MCP server (system.ai
python_exec) is connected only at request time, not at import/construction.
"""

import asyncio

from agent_server.agent import create_agent, create_code_review_mentor, init_mcp_server


def test_create_agent_returns_agent_with_correct_name():
    """create_agent returns an agent named PyMentor."""
    agent = create_agent()
    assert agent.name == "PyMentor"


def test_create_agent_has_get_current_time_tool():
    """create_agent includes the get_current_time tool."""
    agent = create_agent()
    tool_names = [getattr(tool, "name", "") for tool in agent.tools]
    assert "get_current_time" in tool_names


def test_create_agent_accepts_mcp_servers():
    """create_agent forwards MCP servers into the agent."""
    agent = create_agent(mcp_servers=[])
    assert agent.mcp_servers is not None


def test_create_agent_has_code_review_handoff():
    """create_agent includes the CodeReviewMentor handoff."""
    agent = create_agent()
    assert agent.handoffs is not None
    assert len(agent.handoffs) > 0
    handoff_names = [handoff.name for handoff in agent.handoffs]
    assert "CodeReviewMentor" in handoff_names


def test_create_code_review_mentor_returns_agent():
    """create_code_review_mentor returns an agent."""
    mentor = create_code_review_mentor()
    assert mentor.name == "CodeReviewMentor"


def test_create_code_review_mentor_has_instructions():
    """CodeReviewMentor has review/feedback-oriented instructions."""
    mentor = create_code_review_mentor()
    assert mentor.instructions and len(mentor.instructions) > 0
    instructions_lower = mentor.instructions.lower()
    assert "review" in instructions_lower or "feedback" in instructions_lower


def test_create_agent_uses_correct_model():
    """PyMentor uses the databricks-gpt-5-2 model."""
    agent = create_agent()
    assert agent.model == "databricks-gpt-5-2"


def test_create_code_review_mentor_uses_correct_model():
    """CodeReviewMentor uses the databricks-gpt-5-2 model."""
    mentor = create_code_review_mentor()
    assert mentor.model == "databricks-gpt-5-2"


def test_create_agent_has_instructions():
    """PyMentor has teaching-oriented instructions."""
    agent = create_agent()
    assert agent.instructions and len(agent.instructions) > 0
    instructions_lower = agent.instructions.lower()
    assert "pymentor" in instructions_lower or "python" in instructions_lower


def test_init_mcp_server_targets_system_ai_uc_functions():
    """The default MCP server targets the system.ai UC functions (incl. python_exec)."""
    server = asyncio.run(init_mcp_server(_fake_workspace_client()))
    assert server is not None
    # Sanity: the server is named for the system.ai UC-function MCP surface.
    assert "system.ai" in server.name.lower()


def _fake_workspace_client():
    class _Fake:
        config = type("C", (), {"host": "https://wc.cloud.databricks.com"})()

    return _Fake()
