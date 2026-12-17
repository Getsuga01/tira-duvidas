"""Tests for health endpoint."""

import pytest
from httpx import ASGITransport, AsyncClient

from tira_duvidas.main import app


@pytest.mark.asyncio
async def test_health_endpoint():
    """Test that /health returns 200 with status ok."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
