"""Track ReAct loop steps and persist research sessions."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class ReActStep:
    """A single step in the Thought → Action → Observation loop."""

    step_number: int
    step_type: str  # "tool_call" | "tool_result" | "final_brief" | "reasoning"
    timestamp: str
    tool_name: str | None = None
    tool_args: dict | None = None
    content_preview: str | None = None
    full_content: str | None = None


@dataclass
class ResearchSession:
    """Complete research session with tracked ReAct steps."""

    session_id: str
    ticker: str
    started_at: str
    completed_at: str | None = None
    status: str = "running"  # running | completed | failed
    steps: list[ReActStep] = field(default_factory=list)
    investment_brief: str = ""
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ResearchSession:
        steps = [ReActStep(**s) for s in data.get("steps", [])]
        return cls(
            session_id=data["session_id"],
            ticker=data["ticker"],
            started_at=data["started_at"],
            completed_at=data.get("completed_at"),
            status=data.get("status", "completed"),
            steps=steps,
            investment_brief=data.get("investment_brief", ""),
            error=data.get("error"),
        )


class SessionTracker:
    """Records and persists agent activity for audit and UI display."""

    def __init__(self, storage_dir: Path | str | None = None):
        if storage_dir is None:
            storage_dir = Path(__file__).resolve().parents[3] / "data" / "sessions"
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self._step_counter = 0
        self.session: ResearchSession | None = None

    def start_session(self, ticker: str) -> ResearchSession:
        self._step_counter = 0
        self.session = ResearchSession(
            session_id=str(uuid.uuid4())[:8],
            ticker=ticker,
            started_at=datetime.now(timezone.utc).isoformat(),
        )
        return self.session

    def record_tool_call(self, tool_name: str, tool_args: dict) -> ReActStep:
        self._step_counter += 1
        step = ReActStep(
            step_number=self._step_counter,
            step_type="tool_call",
            timestamp=datetime.now(timezone.utc).isoformat(),
            tool_name=tool_name,
            tool_args=tool_args,
        )
        if self.session:
            self.session.steps.append(step)
        return step

    def record_tool_result(self, tool_name: str, content: str) -> ReActStep:
        self._step_counter += 1
        preview = content[:300].replace("\n", " ")
        step = ReActStep(
            step_number=self._step_counter,
            step_type="tool_result",
            timestamp=datetime.now(timezone.utc).isoformat(),
            tool_name=tool_name,
            content_preview=preview,
            full_content=content,
        )
        if self.session:
            self.session.steps.append(step)
        return step

    def record_final_brief(self, content: str) -> ReActStep:
        self._step_counter += 1
        step = ReActStep(
            step_number=self._step_counter,
            step_type="final_brief",
            timestamp=datetime.now(timezone.utc).isoformat(),
            content_preview=content[:300],
            full_content=content,
        )
        if self.session:
            self.session.steps.append(step)
            self.session.investment_brief = content
        return step

    def complete_session(self) -> ResearchSession | None:
        if self.session:
            self.session.completed_at = datetime.now(timezone.utc).isoformat()
            self.session.status = "completed"
            self.save_session()
        return self.session

    def fail_session(self, error: str) -> ResearchSession | None:
        if self.session:
            self.session.completed_at = datetime.now(timezone.utc).isoformat()
            self.session.status = "failed"
            self.session.error = error
            self.save_session()
        return self.session

    def save_session(self) -> Path | None:
        if not self.session:
            return None
        path = self.storage_dir / f"{self.session.session_id}_{self.session.ticker}.json"
        path.write_text(json.dumps(self.session.to_dict(), indent=2), encoding="utf-8")
        return path

    def list_sessions(self, limit: int = 20) -> list[ResearchSession]:
        sessions = []
        for path in sorted(self.storage_dir.glob("*.json"), reverse=True)[:limit]:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                sessions.append(ResearchSession.from_dict(data))
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
        return sessions
