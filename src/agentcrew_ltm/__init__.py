# Vendored from AgentCrew (Apache-2.0) https://github.com/saigontechnology/AgentCrew
# Upstream commit ab70078ea1cf9fd3c65122dd60b11815e283bc40 (2026-12-07).
# Copyright 2025 Saigon Technology. See LICENSE and NOTICE.
"""SQLite long-term memory copied from AgentCrew.

The memory engine under ``agentcrew_ltm.modules.memory`` is AgentCrew source,
kept behaviorally intact. ChromaDB and the rest of the agent runtime are not
included. See NOTICE for license attribution.
"""

UPSTREAM_REPOSITORY = "https://github.com/saigontechnology/AgentCrew"
UPSTREAM_PYPI = "agentcrew-ai"
UPSTREAM_COMMIT = "ab70078ea1cf9fd3c65122dd60b11815e283bc40"
UPSTREAM_PORTED_COMMITS = ("847e19a695bd48c3b0fdaa74dfb35003e245cd2b",)
UPSTREAM_COMMIT_DATE = "2026-12-07"
UPSTREAM_COMMIT_SUBJECT = "fix: register MCP tools on the activating agent instance"
UPSTREAM_MEMORY_COMMIT = "afd1b9c7991499265cec71db1da9ac6c41c405f9"
UPSTREAM_MEMORY_COMMIT_SUBJECT = (
    "fix(memory): isolate project agent extraction and task sessions"
)
UPSTREAM_COPYRIGHT = "Copyright 2025 Saigon Technology"
UPSTREAM_LICENSE = "Apache-2.0"
