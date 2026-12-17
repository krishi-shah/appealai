"""Every retrieved item gets an id the letter must cite: P policy criterion or text, E medical evidence,
R a fact from the case summary, W a similar appeal that was won."""

from typing import Any, Literal

from pydantic import BaseModel

Kind = Literal["P", "E", "R", "W"]


class Evidence(BaseModel):
    id: str
    kind: Kind
    text: str
    source: dict[str, Any] = {}
    criterion_id: str | None = None


class EvidenceStore(BaseModel):
    items: dict[str, Evidence] = {}

    def add(
        self, kind: Kind, text: str, source: dict[str, Any] | None = None, criterion_id: str | None = None
    ) -> str:
        for ev in self.items.values():
            if ev.kind == kind and ev.text == text:
                return ev.id
        ev_id = f"{kind}{sum(e.kind == kind for e in self.items.values()) + 1}"
        self.items[ev_id] = Evidence(
            id=ev_id, kind=kind, text=text, source=source or {}, criterion_id=criterion_id
        )
        return ev_id

    def get(self, ev_id: str) -> Evidence | None:
        return self.items.get(ev_id)

    def __contains__(self, ev_id: object) -> bool:
        return ev_id in self.items

    def criterion_evidence(self) -> dict[str, list[str]]:
        """criterion id -> evidence ids that hold its text."""
        out: dict[str, list[str]] = {}
        for ev in self.items.values():
            if ev.criterion_id:
                out.setdefault(ev.criterion_id, []).append(ev.id)
        return out
