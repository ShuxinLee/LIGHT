# -*- coding: utf-8 -*-
"""EMVroute package

This package hosts emergency-vehicle routing guidance modules.

Exports:
  - build_router(world, cfg): factory used by world_sumo.py EMVRouteGuidance loader.
"""

from .ppo_route import build_router, build_route_guidance, build_emv_router  # noqa: F401
