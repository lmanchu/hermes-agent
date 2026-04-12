"""Mnemosyne memory plugin for Hermes Agent.

Connects to the local Mnemosyne context engine (localhost:5700) and injects:
  - User persona (identity, work style, interests)
  - Recent activity context (what the user was just doing)
  - System prompt fragment from Mnemosyne

Config via ~/.hermes/mnemosyne.json or environment variables:
  MNEMOSYNE_URL   — Mnemosyne API base URL (default: http://localhost:5700)
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional

from agent.memory_provider import MemoryProvider

logger = logging.getLogger(__name__)

_DEFAULT_URL = "http://localhost:5700"


def _load_config() -> dict:
    try:
        from hermes_constants import get_hermes_home
        config_path = get_hermes_home() / "mnemosyne.json"
        if config_path.exists():
            file_cfg = json.loads(config_path.read_text(encoding="utf-8"))
            return {"url": file_cfg.get("url", os.environ.get("MNEMOSYNE_URL", _DEFAULT_URL))}
    except Exception:
        pass
    return {"url": os.environ.get("MNEMOSYNE_URL", _DEFAULT_URL)}


class MnemosyneProvider(MemoryProvider):
    """Memory provider backed by the local Mnemosyne context engine."""

    @property
    def name(self) -> str:
        return "mnemosyne"

    def __init__(self):
        self._config = _load_config()
        self._base_url = self._config["url"].rstrip("/")
        self._persona: Optional[dict] = None
        self._prefetch_cache: str = ""
        self._prefetch_lock = threading.Lock()
        self._session_id: str = ""

    # -----------------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------------

    def _get(self, path: str, timeout: float = 3.0) -> Optional[dict]:
        """GET request to Mnemosyne API, returns parsed JSON or None."""
        try:
            import urllib.request
            url = f"{self._base_url}{path}"
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            logger.debug("Mnemosyne GET %s failed: %s", path, e)
            return None

    def _post(self, path: str, data: dict, timeout: float = 5.0) -> Optional[dict]:
        """POST request to Mnemosyne API."""
        try:
            import urllib.request
            url = f"{self._base_url}{path}"
            body = json.dumps(data).encode("utf-8")
            req = urllib.request.Request(url, data=body,
                                         headers={"Content-Type": "application/json"},
                                         method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            logger.debug("Mnemosyne POST %s failed: %s", path, e)
            return None

    # -----------------------------------------------------------------------
    # Core lifecycle
    # -----------------------------------------------------------------------

    def is_available(self) -> bool:
        """Check if Mnemosyne is running at the configured URL."""
        data = self._get("/api/v1/persona", timeout=2.0)
        return data is not None

    def initialize(self, session_id: str, **kwargs) -> None:
        self._session_id = session_id
        # Fetch persona eagerly on init
        self._persona = self._get("/api/v1/persona")
        if self._persona:
            logger.info("Mnemosyne: persona loaded (%s cards analyzed)",
                        self._persona.get("card_count", "?"))
        # Prime prefetch cache in background
        threading.Thread(target=self._do_prefetch, args=("",), daemon=True).start()

    def _build_persona_block(self) -> str:
        """Format persona data as a concise system prompt injection."""
        if not self._persona:
            return ""
        p = self._persona
        lines = ["[Mnemosyne — User Context]"]

        identity = p.get("identity", {})
        if identity:
            if identity.get("name"):
                lines.append(f"User: {identity['name']}")
            if identity.get("role"):
                lines.append(f"Role: {identity['role']}")
            if identity.get("mbti"):
                lines.append(f"MBTI: {identity['mbti']}")

        summary = p.get("summary", "")
        if summary:
            lines.append(f"Profile: {summary[:300]}")

        work_style = p.get("work_style", {})
        if work_style:
            style_parts = []
            if work_style.get("schedule"):
                style_parts.append(work_style["schedule"])
            if work_style.get("focus"):
                style_parts.append(f"focus: {work_style['focus']}")
            if style_parts:
                lines.append(f"Work style: {', '.join(style_parts)}")

        interests = p.get("interests", [])
        if interests and isinstance(interests, list):
            lines.append(f"Interests: {', '.join(interests[:5])}")

        return "\n".join(lines)

    def system_prompt_block(self) -> str:
        return self._build_persona_block()

    def _do_prefetch(self, query: str) -> None:
        """Background thread: fetch current context from Mnemosyne."""
        try:
            ctx = self._get("/api/v1/context/now", timeout=4.0)
            if not ctx:
                return
            parts = []

            # Current activity
            current = ctx.get("current", {})
            if current:
                cat = current.get("category", "")
                title = current.get("title", "")
                summary = current.get("summary", "")
                if title:
                    parts.append(f"Current activity: {cat} — {title}")
                if summary:
                    parts.append(f"  {summary[:200]}")

            # Mnemosyne's own system prompt fragment (if any)
            fragment = ctx.get("system_prompt_fragment", "")
            if fragment and fragment.strip():
                parts.append(fragment.strip()[:400])

            with self._prefetch_lock:
                self._prefetch_cache = "\n".join(parts) if parts else ""
        except Exception as e:
            logger.debug("Mnemosyne prefetch failed: %s", e)

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        with self._prefetch_lock:
            return self._prefetch_cache

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        threading.Thread(target=self._do_prefetch, args=(query,), daemon=True).start()

    def sync_turn(self, user_content: str, assistant_content: str, *, session_id: str = "") -> None:
        """No-op: Mnemosyne learns from screen capture, not conversation text."""

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "mnemosyne_context",
                "description": (
                    "Retrieve the user's current activity context and recent work history "
                    "from Mnemosyne. Use when asked about what the user was doing, "
                    "their recent work, or to provide context-aware responses."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "days": {
                            "type": "integer",
                            "description": "Number of days of history to include (default: 1)",
                            "default": 1,
                        }
                    },
                    "required": [],
                },
            },
            {
                "name": "mnemosyne_persona",
                "description": (
                    "Retrieve the full user persona from Mnemosyne — identity, work style, "
                    "interests, patterns. Use at conversation start or when personalizing responses."
                ),
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        ]

    def handle_tool_call(self, tool_name: str, args: Dict[str, Any], **kwargs) -> str:
        if tool_name == "mnemosyne_context":
            days = args.get("days", 1)
            ctx = self._get("/api/v1/context/now")
            cards = self._get(f"/api/v1/cards?limit={days * 20}")
            result = {}
            if ctx:
                result["current"] = ctx.get("current", {})
                result["recent_cards_count"] = ctx.get("recent_cards_count", 0)
            if cards and isinstance(cards, list):
                result["recent_activities"] = [
                    {
                        "time": c.get("start_time", ""),
                        "category": c.get("category", ""),
                        "title": c.get("title", ""),
                        "summary": c.get("summary", "")[:150],
                    }
                    for c in cards[:10]
                ]
            return json.dumps(result, ensure_ascii=False)

        if tool_name == "mnemosyne_persona":
            persona = self._get("/api/v1/persona")
            if not persona:
                return json.dumps({"error": "Mnemosyne not available"})
            return json.dumps({
                "identity": persona.get("identity", {}),
                "summary": persona.get("summary", ""),
                "work_style": persona.get("work_style", {}),
                "interests": persona.get("interests", []),
                "patterns": persona.get("patterns", {}),
                "card_count": persona.get("card_count", 0),
            }, ensure_ascii=False)

        from tools.registry import tool_error
        return tool_error(f"Unknown tool: {tool_name}")

    def shutdown(self) -> None:
        pass

    def get_config_schema(self) -> List[Dict[str, Any]]:
        return [
            {
                "key": "url",
                "description": "Mnemosyne API base URL",
                "required": False,
                "default": _DEFAULT_URL,
            }
        ]


def register(ctx):
    ctx.register_memory_provider(MnemosyneProvider())
