"""
TriageOS — Automated Evaluation Suite
Compares pipeline output against gold-standard sample data.
Computes classification accuracy, F1, and response quality metrics.
"""
import csv
import re
from typing import List, Dict
from collections import Counter
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

console = Console()


def _normalize(val: str) -> str:
    """Lowercase, strip, collapse whitespace."""
    return re.sub(r"\s+", " ", str(val).strip().lower())


def _f1_for_class(preds: List[str], golds: List[str], cls: str) -> dict:
    """Compute precision, recall, F1 for a single class."""
    tp = sum(1 for p, g in zip(preds, golds) if p == cls and g == cls)
    fp = sum(1 for p, g in zip(preds, golds) if p == cls and g != cls)
    fn = sum(1 for p, g in zip(preds, golds) if p != cls and g == cls)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn}


def _token_overlap(pred: str, gold: str) -> float:
    """Simple token-level F1 between predicted and gold response text."""
    pred_tokens = set(_normalize(pred).split())
    gold_tokens = set(_normalize(gold).split())
    if not gold_tokens:
        return 1.0 if not pred_tokens else 0.0
    if not pred_tokens:
        return 0.0
    common = pred_tokens & gold_tokens
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(gold_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def evaluate(predictions: List[dict], gold_path: str):
    """
    Run full evaluation against gold-standard CSV.
    Prints a rich dashboard with all metrics.
    """
    # Load gold data
    gold_rows = []
    with open(gold_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            gold_rows.append(row)

    n = min(len(predictions), len(gold_rows))
    if n == 0:
        console.print("[red]No data to evaluate.[/red]")
        return

    predictions = predictions[:n]
    gold_rows = gold_rows[:n]

    # ── Normalize gold column names ─────────────────────────────────────
    normalized_gold = []
    for row in gold_rows:
        norm = {}
        for k, v in row.items():
            norm[k.strip().lower().replace(" ", "_")] = str(v).strip()
        normalized_gold.append(norm)

    # ── Extract parallel lists ──────────────────────────────────────────
    pred_status = [_normalize(p.get("status", "")) for p in predictions]
    gold_status = [_normalize(g.get("status", "")) for g in normalized_gold]

    pred_type = [_normalize(p.get("request_type", "")) for p in predictions]
    gold_type = [_normalize(g.get("request_type", "")) for g in normalized_gold]

    pred_area = [_normalize(p.get("product_area", "")) for p in predictions]
    gold_area = [_normalize(g.get("product_area", "")) for g in normalized_gold]

    pred_resp = [p.get("response", "") for p in predictions]
    gold_resp = [g.get("response", "") for g in normalized_gold]

    # ── 1. Classification Accuracy ──────────────────────────────────────
    status_correct = sum(1 for p, g in zip(pred_status, gold_status) if p == g)
    type_correct = sum(1 for p, g in zip(pred_type, gold_type) if p == g)
    area_correct = sum(1 for p, g in zip(pred_area, gold_area) if p == g)

    status_acc = status_correct / n
    type_acc = type_correct / n
    area_acc = area_correct / n

    # ── 2. Per-class F1 for status ──────────────────────────────────────
    status_classes = list(set(gold_status))
    status_f1s = {}
    for cls in status_classes:
        status_f1s[cls] = _f1_for_class(pred_status, gold_status, cls)

    # ── 3. Per-class F1 for request_type ────────────────────────────────
    type_classes = list(set(gold_type))
    type_f1s = {}
    for cls in type_classes:
        type_f1s[cls] = _f1_for_class(pred_type, gold_type, cls)

    # ── 4. Response Quality (Token F1) ──────────────────────────────────
    resp_scores = []
    for pr, gr in zip(pred_resp, gold_resp):
        if gr and gr.lower() not in ("", "nan", "none"):
            resp_scores.append(_token_overlap(pr, gr))
    avg_resp_f1 = sum(resp_scores) / len(resp_scores) if resp_scores else 0.0

    # ── 5. Escalation Analysis ──────────────────────────────────────────
    esc_pred = sum(1 for s in pred_status if s == "escalated")
    esc_gold = sum(1 for s in gold_status if s == "escalated")

    # ══════════════════════════════════════════════════════════════════════
    # DISPLAY
    # ══════════════════════════════════════════════════════════════════════

    console.print()
    console.print(Panel.fit(
        "[bold cyan]📊 TriageOS Evaluation Report[/bold cyan]",
        border_style="cyan",
    ))

    # Overall accuracy table
    acc_table = Table(title="Classification Accuracy", border_style="green")
    acc_table.add_column("Metric", style="bold")
    acc_table.add_column("Correct", justify="right")
    acc_table.add_column("Total", justify="right")
    acc_table.add_column("Accuracy", justify="right", style="cyan")

    acc_table.add_row("Status", str(status_correct), str(n), f"{status_acc:.1%}")
    acc_table.add_row("Request Type", str(type_correct), str(n), f"{type_acc:.1%}")
    acc_table.add_row("Product Area", str(area_correct), str(n), f"{area_acc:.1%}")
    console.print(acc_table)

    # Status F1 table
    sf1_table = Table(title="Status — Per-Class F1", border_style="yellow")
    sf1_table.add_column("Class", style="bold")
    sf1_table.add_column("Precision", justify="right")
    sf1_table.add_column("Recall", justify="right")
    sf1_table.add_column("F1", justify="right", style="cyan")
    sf1_table.add_column("Support", justify="right")
    for cls, metrics in sorted(status_f1s.items()):
        sf1_table.add_row(
            cls,
            f"{metrics['precision']:.2f}",
            f"{metrics['recall']:.2f}",
            f"{metrics['f1']:.2f}",
            str(metrics['support']),
        )
    console.print(sf1_table)

    # Request type F1 table
    tf1_table = Table(title="Request Type — Per-Class F1", border_style="yellow")
    tf1_table.add_column("Class", style="bold")
    tf1_table.add_column("Precision", justify="right")
    tf1_table.add_column("Recall", justify="right")
    tf1_table.add_column("F1", justify="right", style="cyan")
    tf1_table.add_column("Support", justify="right")
    for cls, metrics in sorted(type_f1s.items()):
        tf1_table.add_row(
            cls,
            f"{metrics['precision']:.2f}",
            f"{metrics['recall']:.2f}",
            f"{metrics['f1']:.2f}",
            str(metrics['support']),
        )
    console.print(tf1_table)

    # Response quality
    resp_table = Table(title="Response Quality", border_style="magenta")
    resp_table.add_column("Metric", style="bold")
    resp_table.add_column("Value", justify="right", style="cyan")
    resp_table.add_row("Avg Token F1", f"{avg_resp_f1:.3f}")
    resp_table.add_row("Responses Evaluated", str(len(resp_scores)))
    console.print(resp_table)

    # Escalation summary
    esc_table = Table(title="Escalation Analysis", border_style="red")
    esc_table.add_column("Metric", style="bold")
    esc_table.add_column("Predicted", justify="right")
    esc_table.add_column("Gold", justify="right")
    esc_table.add_row("Escalated", str(esc_pred), str(esc_gold))
    esc_table.add_row("Replied", str(n - esc_pred), str(n - esc_gold))
    console.print(esc_table)

    # Overall score (weighted average)
    overall = 0.35 * status_acc + 0.25 * type_acc + 0.20 * area_acc + 0.20 * avg_resp_f1
    color = "green" if overall >= 0.7 else "yellow" if overall >= 0.5 else "red"
    console.print(f"\n[bold {color}]🏆 Overall Score: {overall:.1%}[/bold {color}]")
    console.print()

    return {
        "status_accuracy": status_acc,
        "type_accuracy": type_acc,
        "area_accuracy": area_acc,
        "response_f1": avg_resp_f1,
        "overall_score": overall,
    }
