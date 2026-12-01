"""WanderAgent: an agent with no LLM that only wanders around.

Used to learn the agent interface and to run games without API cost.
It never speaks or votes in meetings.
"""
from __future__ import annotations

from typing import Optional

from ..sim.data.action import Action
from .env_adapter import AmongUsEnvAdapter

import os, time


class _WanderConfig:
    """Minimal stand-in for AriaConfig (the runner calls config.summary())."""

    def __init__(self, bot_name: str, role: str):
        self.bot_name = bot_name
        self.role = role

    def summary(self) -> str:
        return f"Wander[{self.role}] bot={self.bot_name} (no LLM)"


class WanderAgent:
    def __init__(self, bot_name: str, role: str = "crewmate"):
        self.bot_name = bot_name
        self.role = role
        self.config = _WanderConfig(bot_name, role)
        self.env_adapter = AmongUsEnvAdapter(bot_name)

    def run(self, obs, code_info=None, done=None, task_info=None,
            verbose: bool = False) -> Optional[Action]:
        delay = float(os.environ.get("WANDER_DELAY", "0"))
        if done:
            return time.sleep(delay)

        state = self.env_adapter.parse_obs(obs)

        # During meetings: do nothing (no talking, no voting).
        if state.phase == 1:
            return None

        # Let the previous walk finish before choosing a new spot.
        running = (code_info.get("is_running", False) if isinstance(code_info, dict)
                   else getattr(code_info, "is_running", False)) if code_info else False
        if running or state.own_position is None:
            return None

        if verbose:
            print(f"[Wander:{self.bot_name}] tick={state.tick} pos={state.own_position} "
                  f"visible={[p.name for p in state.visible_players]}")

        code = AmongUsEnvAdapter.build_wander_js(state.own_position)
        return Action(type=Action.NEW, code=code)
