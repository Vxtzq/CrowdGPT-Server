"""CrowdGPT coordinator: matchmaking, verification, aggregation and publishing.

Kept empty on purpose: importing a submodule (e.g. ``crowdgpt_server.orchestrator``) must not pull in
``crowdgpt_server.server``, which loads torch and FastAPI and opens the server's state.
"""
