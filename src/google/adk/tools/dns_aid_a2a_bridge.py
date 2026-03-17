"""Bridge between DNS-AID discovered agents and Google ADK A2A.

When DNS-AID discovers an agent published with protocol='a2a', the agent's
endpoint serves an A2A Agent Card at /.well-known/agent-card.json.
This module provides utilities to convert those records to ADK-compatible refs.
"""

from __future__ import annotations

from typing import Any

from dns_aid.core.models import AgentRecord, Protocol

# Well-known path for A2A agent cards per the A2A specification.
A2A_AGENT_CARD_PATH = "/.well-known/agent-card.json"


async def a2a_agent_from_record(agent_record: AgentRecord) -> dict[str, Any]:
    """Convert a DNS-AID AgentRecord with A2A protocol to an ADK-compatible reference.

    Args:
        agent_record: An AgentRecord from dns_aid.discover() with protocol=a2a.

    Returns:
        Dictionary with agent metadata suitable for ADK RemoteAgent construction.

    Raises:
        ValueError: If the agent record is not using A2A protocol.
    """
    if agent_record.protocol != Protocol.A2A:
        raise ValueError(
            f"Agent {agent_record.name} uses protocol {agent_record.protocol}, not A2A"
        )

    base_url = agent_record.endpoint_url.rstrip("/")
    return {
        "name": agent_record.name,
        "url": agent_record.endpoint_url,
        "capabilities": agent_record.capabilities or [],
        "description": agent_record.description,
        "protocol": "a2a",
        "a2a_card_url": f"{base_url}{A2A_AGENT_CARD_PATH}",
    }
