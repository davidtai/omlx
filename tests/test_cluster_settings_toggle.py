# SPDX-License-Identifier: Apache-2.0
"""Persistence contract for the distributed-inference exposure toggle."""

from __future__ import annotations

import asyncio

from omlx.admin import routes
from omlx.settings import GlobalSettings


def test_distributed_opt_in_is_saved_for_the_next_restart(tmp_path, monkeypatch):
    settings = GlobalSettings(base_path=tmp_path)
    monkeypatch.setattr(routes, "_get_global_settings", lambda: settings)
    result = asyncio.run(
        routes.update_global_settings(
            request=routes.GlobalSettingsRequest(distributed_inference_enabled=True),
            is_admin=True,
        )
    )

    assert result["success"] is True
    assert "distributed_inference_enabled" not in result["runtime_applied"]
    assert settings.server.distributed_inference_enabled is True
    loaded = GlobalSettings.load(base_path=tmp_path)
    assert loaded.server.distributed_inference_enabled is True
