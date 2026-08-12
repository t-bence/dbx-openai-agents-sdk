"""Test suite for utility functions."""

from mlflow.types.responses import ChatContext, ResponsesAgentRequest

from agent_server.utils import build_mcp_url, get_session_id


def test_get_session_id_from_conversation_id():
    """Test that get_session_id extracts session ID from conversation_id."""
    context = ChatContext(conversation_id="test-conversation-123")
    request = ResponsesAgentRequest(input=[], context=context)
    session_id = get_session_id(request)
    assert session_id == "test-conversation-123"


def test_get_session_id_from_custom_inputs():
    """Test that get_session_id extracts session ID from custom_inputs."""
    request = ResponsesAgentRequest(input=[], custom_inputs={"session_id": "custom-session-456"})
    session_id = get_session_id(request)
    assert session_id == "custom-session-456"


def test_get_session_id_returns_none_when_missing():
    """Test that get_session_id returns None when no session ID is present."""
    request = ResponsesAgentRequest(input=[])
    session_id = get_session_id(request)
    assert session_id is None


def test_get_session_id_prefers_conversation_id():
    """Test that conversation_id takes precedence over custom_inputs."""
    context = ChatContext(conversation_id="conversation-id")
    request = ResponsesAgentRequest(
        input=[], context=context, custom_inputs={"session_id": "custom-id"}
    )
    session_id = get_session_id(request)
    assert session_id == "conversation-id"


def test_build_mcp_url_with_path():
    """Test that build_mcp_url correctly joins host and path."""
    # We'll use a mock workspace client for testing
    from unittest.mock import Mock

    mock_client = Mock()
    mock_client.config.host = "https://example.databricks.com"

    url = build_mcp_url("/api/2.0/mcp/test", workspace_client=mock_client)
    assert url == "https://example.databricks.com/api/2.0/mcp/test"


def test_build_mcp_url_without_leading_slash():
    """Test that build_mcp_url returns path as-is if it doesn't start with /."""
    url = build_mcp_url("https://external.com/api", workspace_client=None)
    assert url == "https://external.com/api"


def test_build_mcp_url_with_empty_path():
    """Test that build_mcp_url handles empty path gracefully."""
    from unittest.mock import Mock

    mock_client = Mock()
    mock_client.config.host = "https://example.databricks.com"

    # Empty string doesn't start with /, so it should return as-is
    url = build_mcp_url("", workspace_client=mock_client)
    assert url == ""
