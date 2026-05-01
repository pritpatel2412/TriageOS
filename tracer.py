"""
TriageOS — Audit Trail / Trace Logger
Logs the full decision chain for every ticket as structured JSONL.
"""
import os
import json
import datetime
from models import TicketTrace
from config import settings


def save_trace(trace: TicketTrace):
    """Append a single ticket trace to the JSONL log."""
    if not settings.trace_enabled:
        return

    os.makedirs(settings.trace_dir, exist_ok=True)
    trace.timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()

    path = os.path.join(settings.trace_dir, "audit_log.jsonl")
    with open(path, "a", encoding="utf-8") as f:
        f.write(trace.model_dump_json() + "\n")


def load_traces(path: str = None) -> list[TicketTrace]:
    """Load all traces from the JSONL log."""
    path = path or os.path.join(settings.trace_dir, "audit_log.jsonl")
    if not os.path.exists(path):
        return []
    traces = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                traces.append(TicketTrace.model_validate_json(line))
    return traces


def clear_traces():
    """Clear the audit log (start fresh for a new run)."""
    path = os.path.join(settings.trace_dir, "audit_log.jsonl")
    if os.path.exists(path):
        os.remove(path)
