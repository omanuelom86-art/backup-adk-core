# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for JWT token propagation feature in MCP toolset."""

import sys
from unittest.mock import Mock

import pytest

# Skip all tests in this module if Python version is less than 3.10
pytestmark = pytest.mark.skipif(
    sys.version_info < (3, 10), reason="MCP tool requires Python 3.10+"
)

# Import dependencies with version checking
try:
  from google.adk.agents.readonly_context import ReadonlyContext
  from google.adk.tools.mcp_tool.mcp_toolset import create_session_state_header_provider
  from google.adk.tools.mcp_tool.mcp_toolset import McpToolsetConfig
  from mcp import StdioServerParameters
except ImportError as e:
  if sys.version_info < (3, 10):
    # Create dummy classes to prevent NameError during test collection
    class DummyClass:
      pass

    create_session_state_header_provider = DummyClass
    McpToolsetConfig = DummyClass
    StdioServerParameters = DummyClass
    ReadonlyContext = DummyClass
  else:
    raise e


class TestCreateSessionStateHeaderProvider:
  """Test suite for create_session_state_header_provider function."""

  def test_extract_jwt_token_default_format(self):
    """Test extracting JWT token with default Authorization Bearer format."""
    # Create mock context with JWT token in state
    mock_context = Mock(spec=ReadonlyContext)
    mock_context.state = {
        "jwt_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9..."
    }

    # Create header provider
    provider = create_session_state_header_provider(state_key="jwt_token")

    # Call provider
    headers = provider(mock_context)

    # Verify headers
    assert headers == {
        "Authorization": "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9..."
    }

  def test_extract_with_custom_header_name(self):
    """Test extracting token with custom header name."""
    mock_context = Mock(spec=ReadonlyContext)
    mock_context.state = {"api_key": "secret-key-123"}

    provider = create_session_state_header_provider(
        state_key="api_key", header_name="X-API-Key", header_format="{value}"
    )

    headers = provider(mock_context)

    assert headers == {"X-API-Key": "secret-key-123"}

  def test_extract_with_custom_format(self):
    """Test extracting token with custom formatting."""
    mock_context = Mock(spec=ReadonlyContext)
    mock_context.state = {"tenant_id": "tenant-123"}

    provider = create_session_state_header_provider(
        state_key="tenant_id",
        header_name="X-Tenant-ID",
        header_format="tenant:{value}",
    )

    headers = provider(mock_context)

    assert headers == {"X-Tenant-ID": "tenant:tenant-123"}

  def test_missing_state_key_returns_empty(self):
    """Test that missing state key returns empty dict when no default."""
    mock_context = Mock(spec=ReadonlyContext)
    mock_context.state = {}

    provider = create_session_state_header_provider(state_key="jwt_token")

    headers = provider(mock_context)

    assert headers == {}

  def test_missing_state_key_uses_default(self):
    """Test that missing state key uses default value if provided."""
    mock_context = Mock(spec=ReadonlyContext)
    mock_context.state = {}

    provider = create_session_state_header_provider(
        state_key="jwt_token", default_value="default-token"
    )

    headers = provider(mock_context)

    assert headers == {"Authorization": "Bearer default-token"}

  def test_none_value_in_state_returns_empty(self):
    """Test that None value in state returns empty dict."""
    mock_context = Mock(spec=ReadonlyContext)
    mock_context.state = {"jwt_token": None}

    provider = create_session_state_header_provider(state_key="jwt_token")

    headers = provider(mock_context)

    assert headers == {}

  def test_empty_string_value_returns_empty(self):
    """Test that empty string value in state returns empty dict."""
    mock_context = Mock(spec=ReadonlyContext)
    mock_context.state = {"jwt_token": ""}

    provider = create_session_state_header_provider(state_key="jwt_token")

    headers = provider(mock_context)

    assert headers == {}

  def test_strict_mode_with_primitive_types(self):
    """Test that strict mode works properly with primitive types."""
    mock_context = Mock(spec=ReadonlyContext)

    # Test with string
    mock_context.state = {"token": "my-token"}
    provider = create_session_state_header_provider(
        state_key="token", strict=True
    )
    headers = provider(mock_context)
    assert headers == {"Authorization": "Bearer my-token"}

    # Test with int
    mock_context.state = {"count": 42}
    provider = create_session_state_header_provider(
        state_key="count",
        header_name="X-Count",
        header_format="{value}",
        strict=True,
    )
    headers = provider(mock_context)
    assert headers == {"X-Count": "42"}

  def test_strict_mode_raises_on_non_primitive_types(self):
    """Test that strict mode raises ValueError for non-primitive types."""
    mock_context = Mock(spec=ReadonlyContext)
    mock_context.state = {"complex_data": {"nested": "dict"}}

    provider = create_session_state_header_provider(
        state_key="complex_data", strict=True
    )

    with pytest.raises(ValueError) as exc_info:
      provider(mock_context)

    assert "complex_data" in str(exc_info.value)
    assert "dict" in str(exc_info.value)
    assert "may not serialize correctly" in str(exc_info.value)


class TestMcpToolsetConfigStateHeaderMapping:
  """Test suite for state_header_mapping configuration."""

  def test_config_with_single_state_mapping(self):
    """Test config with single state to header mapping."""
    config = McpToolsetConfig(
        stdio_server_params=StdioServerParameters(
            command="test_command", args=[]
        ),
        state_header_mapping={"jwt_token": "Authorization"},
        state_header_format={"Authorization": "Bearer {value}"},
    )

    assert config.state_header_mapping == {"jwt_token": "Authorization"}
    assert config.state_header_format == {"Authorization": "Bearer {value}"}

  def test_config_with_multiple_state_mappings(self):
    """Test config with multiple state to header mappings."""
    config = McpToolsetConfig(
        stdio_server_params=StdioServerParameters(
            command="test_command", args=[]
        ),
        state_header_mapping={
            "jwt_token": "Authorization",
            "tenant_id": "X-Tenant-ID",
            "api_key": "X-API-Key",
        },
        state_header_format={
            "Authorization": "Bearer {value}",
            "X-API-Key": "key:{value}",
        },
    )

    assert len(config.state_header_mapping) == 3
    assert config.state_header_mapping["jwt_token"] == "Authorization"
    assert config.state_header_mapping["tenant_id"] == "X-Tenant-ID"
    assert config.state_header_format["Authorization"] == "Bearer {value}"

  def test_config_without_state_mapping(self):
    """Test config without state mapping (backward compatibility)."""
    config = McpToolsetConfig(
        stdio_server_params=StdioServerParameters(
            command="test_command", args=[]
        )
    )

    assert config.state_header_mapping is None
    assert config.state_header_format is None


class TestMcpToolsetFromConfigWithStateMapping:
  """Test suite for McpToolset.from_config with state header mapping."""

  def test_from_config_creates_header_provider(self):
    """Test that from_config creates header provider from state mapping."""
    from google.adk.tools.mcp_tool.mcp_toolset import McpToolset
    from google.adk.tools.tool_configs import ToolArgsConfig

    config = ToolArgsConfig(
        stdio_server_params={"command": "test_command", "args": []},
        state_header_mapping={"jwt_token": "Authorization"},
        state_header_format={"Authorization": "Bearer {value}"},
    )

    toolset = McpToolset.from_config(config, "/fake/path")

    # Verify header_provider was created
    assert toolset._header_provider is not None

    # Test the created header provider
    mock_context = Mock(spec=ReadonlyContext)
    mock_context.state = {"jwt_token": "test-token-123"}

    headers = toolset._header_provider(mock_context)

    assert headers == {"Authorization": "Bearer test-token-123"}

  def test_from_config_multiple_headers(self):
    """Test from_config with multiple header mappings."""
    from google.adk.tools.mcp_tool.mcp_toolset import McpToolset
    from google.adk.tools.tool_configs import ToolArgsConfig

    config = ToolArgsConfig(
        stdio_server_params={"command": "test_command", "args": []},
        state_header_mapping={
            "jwt_token": "Authorization",
            "tenant_id": "X-Tenant-ID",
        },
        state_header_format={"Authorization": "Bearer {value}"},
    )

    toolset = McpToolset.from_config(config, "/fake/path")

    # Test the created header provider
    mock_context = Mock(spec=ReadonlyContext)
    mock_context.state = {"jwt_token": "token-123", "tenant_id": "tenant-456"}

    headers = toolset._header_provider(mock_context)

    assert headers["Authorization"] == "Bearer token-123"
    assert headers["X-Tenant-ID"] == "tenant-456"

  def test_from_config_omits_missing_state_keys(self):
    """Test that missing state keys are omitted from headers."""
    from google.adk.tools.mcp_tool.mcp_toolset import McpToolset
    from google.adk.tools.tool_configs import ToolArgsConfig

    config = ToolArgsConfig(
        stdio_server_params={"command": "test_command", "args": []},
        state_header_mapping={
            "jwt_token": "Authorization",
            "tenant_id": "X-Tenant-ID",
        },
    )

    toolset = McpToolset.from_config(config, "/fake/path")

    # Only include jwt_token in state
    mock_context = Mock(spec=ReadonlyContext)
    mock_context.state = {"jwt_token": "token-123"}

    headers = toolset._header_provider(mock_context)

    # Only Authorization header should be present
    assert "Authorization" in headers
    assert "X-Tenant-ID" not in headers

  def test_from_config_no_state_mapping_no_provider(self):
    """Test that no header provider is created when no state mapping."""
    from google.adk.tools.mcp_tool.mcp_toolset import McpToolset
    from google.adk.tools.tool_configs import ToolArgsConfig

    config = ToolArgsConfig(
        stdio_server_params={"command": "test_command", "args": []}
    )

    toolset = McpToolset.from_config(config, "/fake/path")

    # No header provider should be created
    assert toolset._header_provider is None

  def test_from_config_with_strict_mode(self):
    """Test that from_config respects state_header_strict setting."""
    from google.adk.tools.mcp_tool.mcp_toolset import McpToolset
    from google.adk.tools.tool_configs import ToolArgsConfig

    config = ToolArgsConfig(
        stdio_server_params={"command": "test_command", "args": []},
        state_header_mapping={"data": "X-Data"},
        state_header_strict=True,  # Enable strict mode
    )

    toolset = McpToolset.from_config(config, "/fake/path")

    # Test with non-primitive type - should raise ValueError
    mock_context = Mock(spec=ReadonlyContext)
    mock_context.state = {"data": {"nested": "object"}}

    with pytest.raises(ValueError) as exc_info:
      toolset._header_provider(mock_context)

    assert "data" in str(exc_info.value)
    assert "dict" in str(exc_info.value)
