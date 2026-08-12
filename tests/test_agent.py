"""Test suite for the PyMentor agent."""

from agent_server.agent import create_agent, create_code_review_mentor
from agent_server.code_interpreter import run_python


def test_create_agent_returns_agent_with_correct_name():
    """Test that create_agent returns an agent named PyMentor."""
    agent = create_agent()
    assert agent.name == "PyMentor"


def test_create_agent_has_tools():
    """Test that create_agent returns an agent with tools."""
    agent = create_agent()
    assert agent.tools is not None
    assert len(agent.tools) > 0


def test_create_agent_has_run_python_tool():
    """Test that create_agent includes the run_python tool."""
    agent = create_agent()
    tool_names = [getattr(tool, "name", "") for tool in agent.tools]
    assert "run_python" in tool_names


def test_create_agent_has_get_current_time_tool():
    """Test that create_agent includes the get_current_time tool."""
    agent = create_agent()
    tool_names = [getattr(tool, "name", "") for tool in agent.tools]
    assert "get_current_time" in tool_names


def test_create_agent_has_code_review_handoff():
    """Test that create_agent includes the CodeReviewMentor handoff."""
    agent = create_agent()
    assert agent.handoffs is not None
    assert len(agent.handoffs) > 0
    handoff_names = [handoff.name for handoff in agent.handoffs]
    assert "CodeReviewMentor" in handoff_names


def test_create_code_review_mentor_returns_agent():
    """Test that create_code_review_mentor returns an agent."""
    mentor = create_code_review_mentor()
    assert mentor.name == "CodeReviewMentor"


def test_create_code_review_mentor_has_instructions():
    """Test that CodeReviewMentor has appropriate instructions."""
    mentor = create_code_review_mentor()
    assert mentor.instructions is not None
    assert len(mentor.instructions) > 0
    # Check for key phrases in instructions
    instructions_lower = mentor.instructions.lower()
    assert "review" in instructions_lower or "feedback" in instructions_lower


def test_run_python_returns_string():
    """Test that run_python returns a string result."""
    result = run_python("print('Hello')")
    assert isinstance(result, str)


def test_run_python_executes_simple_code():
    """Test that run_python can execute simple code."""
    result = run_python("2 + 2")
    assert "4" in result


def test_create_agent_uses_correct_model():
    """Test that create_agent uses the databricks-gpt-5-2 model."""
    agent = create_agent()
    assert agent.model == "databricks-gpt-5-2"


def test_create_code_review_mentor_uses_correct_model():
    """Test that create_code_review_mentor uses the databricks-gpt-5-2 model."""
    mentor = create_code_review_mentor()
    assert mentor.model == "databricks-gpt-5-2"


def test_create_agent_has_instructions():
    """Test that create_agent returns an agent with instructions."""
    agent = create_agent()
    assert agent.instructions is not None
    assert len(agent.instructions) > 0
    # Check for PyMentor-specific content
    instructions_lower = agent.instructions.lower()
    assert "pymentor" in instructions_lower or "python" in instructions_lower
