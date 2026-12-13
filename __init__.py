"""ComfyUI custom node entrypoint for XCN Every Prompt."""

from __future__ import annotations

import logging

if __package__:
    from .xcn_every_prompt.lifecycle import get_lifecycle_manager
    from .xcn_every_prompt.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
    from .xcn_every_prompt.paths import bootstrap_plugin_layout
    from .xcn_every_prompt.routes import register_routes
else:
    from xcn_every_prompt.lifecycle import get_lifecycle_manager
    from xcn_every_prompt.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
    from xcn_every_prompt.paths import bootstrap_plugin_layout
    from xcn_every_prompt.routes import register_routes

logger = logging.getLogger("xcn_every_prompt")

WEB_DIRECTORY = "./web"

try:
    bootstrap_plugin_layout()
    get_lifecycle_manager()
    register_routes()
except Exception as exc:
    logger.warning("[XCN Every Prompt] Startup hook warning: %s", exc)

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
