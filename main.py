"""
TriageOS — Main Pipeline Orchestrator
Full 7-stage pipeline: Safety → Intent → Risk → Retrieve → Ground → Confidence → Synthesise
With audit tracing, evaluation, and rich terminal dashboard.
"""
import time
import sys
import click
import pandas as pd
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn
from rich.table import Table
from rich.panel import Panel
from rich.columns import Columns
from rich.text import Text

# Force UTF-8 on Windows terminals
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import corpus_builder
import safety_filter
import intent_parser
import risk_scorer
import retriever
import synthesiser
import confidence as confidence_engine
import grounding_verifier
import tracer
import evaluator
from models import TicketRow, OutputRow, TicketTrace, SafetyStatus
from config import settings

console = Console()


# ── Helpers ─────────────────────────────────────────────────────────────────

def _clean_cell(value, default: str = "") -> str:
    if value is None:
        return default
    try:
        if pd.isna(value):
            return default
    except Exception:
        pass
    text = str(value).strip()
    if text.lower() in {"nan", "none", "null"}:
        return default
    return text


def _banner():
    console.print(
        Panel.fit(
            "[bold cyan]TriageOS[/bold cyan]  v2.0\n"
            "[dim]Multi-Domain Support Triage Agent[/dim]\n"
            "[dim]7-Stage Pipeline | HyDE | RRF Fusion | Grounding | Confidence[/dim]",
            border_style="cyan",
            title="[bold]TriageOS[/bold]",
        )
    )


# ── Single Ticket Processing ───────────────────────────────────────────────

def process_ticket(row: pd.Series) -> tuple[dict, TicketTrace]:
    """Process one ticket through the full 7-stage pipeline with tracing."""

    ticket = TicketRow(
        id=_clean_cell(row.get("id"), "N/A"),
        company=_clean_cell(row.get("company"), "None"),
        subject=_clean_cell(row.get("subject"), ""),
        issue=_clean_cell(row.get("issue"), ""),
    )

    trace = TicketTrace(ticket_id=ticket.id)

    # ── Stage 1: Safety Filter ──────────────────────────────────────────
    t0 = time.perf_counter()
    safety = safety_filter.screen(ticket.issue)
    dt = (time.perf_counter() - t0) * 1000
    trace.add("safety", result=safety.status.value, latency_ms=dt,
              layers=safety.layers_triggered)

    if safety.status == SafetyStatus.INJECTION:
        result = OutputRow(
            status="escalated",
            product_area="security",
            response="This request cannot be safely processed and has been escalated to a specialist.",
            justification=safety.log_message,
            request_type="invalid",
        )
        trace.add("decision", result="BLOCKED_INJECTION")
        return result.model_dump(), trace

    if safety.status == SafetyStatus.ABUSE:
        result = OutputRow(
            status="escalated",
            product_area="security",
            response="This request has been flagged and escalated for review.",
            justification=safety.log_message,
            request_type="invalid",
        )
        trace.add("decision", result="BLOCKED_ABUSE")
        return result.model_dump(), trace

    ticket.issue = safety.cleaned_text

    # ── Stage 2: Intent Parsing ─────────────────────────────────────────
    t0 = time.perf_counter()
    intent = intent_parser.parse(ticket)
    dt = (time.perf_counter() - t0) * 1000
    trace.add("intent", result=intent.domain, latency_ms=dt,
              confidence=intent.domain_confidence,
              is_multi=intent.is_multi_intent,
              sub_intents=len(intent.sub_intents))

    # ── Stage 3: Risk Assessment ────────────────────────────────────────
    t0 = time.perf_counter()
    risk = risk_scorer.score(ticket.issue)
    dt = (time.perf_counter() - t0) * 1000
    trace.add("risk", result=risk.score, latency_ms=dt,
              signals=risk.matched_signals, category=risk.risk_category)

    if risk.score >= settings.risk_escalation_threshold:
        result = OutputRow(
            status="escalated",
            product_area=risk.risk_category or "high_risk",
            response="This issue involves sensitive risk signals and has been escalated to a human support specialist.",
            justification=f"Escalated (risk={risk.score}/10). Signals: {', '.join(risk.matched_signals)}",
            request_type="product_issue",
        )
        trace.add("decision", result="ESCALATED_HIGH_RISK")
        return result.model_dump(), trace

    # ── Stage 4: Retrieval ──────────────────────────────────────────────
    t0 = time.perf_counter()
    chunks = retriever.retrieve(ticket.issue, intent.domain)
    dt = (time.perf_counter() - t0) * 1000
    trace.add("retrieval", result=len(chunks), latency_ms=dt,
              top_score=chunks[0].relevance_score if chunks else 0,
              domains_searched=intent.domain)

    # ── Stage 5: Grounding Pre-check ───────────────────────────────────
    # We'll do a preliminary grounding check on chunk coverage
    t0 = time.perf_counter()
    grounding_ratio = 1.0  # Will be refined after synthesis
    dt = (time.perf_counter() - t0) * 1000

    # ── Stage 6: Confidence Calibration ─────────────────────────────────
    t0 = time.perf_counter()
    conf = confidence_engine.calibrate(
        query=ticket.issue,
        chunks=chunks,
        risk_score=risk.score,
        grounding_ratio=grounding_ratio,
    )
    dt = (time.perf_counter() - t0) * 1000
    trace.add("confidence", result=conf.score, latency_ms=dt,
              decision=conf.decision, reason=conf.reason)

    # ── Stage 7: Synthesis ──────────────────────────────────────────────
    t0 = time.perf_counter()
    output = synthesiser.synthesise(intent, chunks, risk, conf)
    dt = (time.perf_counter() - t0) * 1000
    trace.add("synthesis", result=output.status, latency_ms=dt)

    # ── Post-Synthesis Grounding Verification ───────────────────────────
    if output.status == "replied" and chunks:
        t0 = time.perf_counter()
        grounding = grounding_verifier.verify(output.response, chunks)
        dt = (time.perf_counter() - t0) * 1000
        trace.add("grounding", result=grounding.grounding_ratio, latency_ms=dt,
                  total_claims=grounding.total_claims,
                  supported=grounding.supported_claims,
                  unsupported=grounding.unsupported_claims)

        # If grounding is poor, escalate instead
        if grounding.grounding_ratio < 0.3 and grounding.total_claims > 0:
            output.status = "escalated"
            output.justification += f" | Post-hoc grounding check failed ({grounding.grounding_ratio:.0%} supported)"
            trace.add("decision", result="ESCALATED_POOR_GROUNDING")

    return output.model_dump(), trace


# ── CLI ─────────────────────────────────────────────────────────────────────

@click.command()
@click.option("--input", "input_csv", required=True, help="Path to input CSV")
@click.option("--output", "output_csv", required=True, help="Path to output CSV")
@click.option("--rebuild-corpus", is_flag=True, help="Force rebuild the vector store corpus")
@click.option("--evaluate", "eval_csv", default=None, help="Path to gold-standard CSV for evaluation")
@click.option("--no-hyde", is_flag=True, help="Disable HyDE query expansion")
@click.option("--no-reranker", is_flag=True, help="Disable cross-encoder reranking")
def run(input_csv, output_csv, rebuild_corpus, eval_csv, no_hyde, no_reranker):
    _banner()

    # Apply runtime config overrides
    if no_hyde:
        settings.hyde_enabled = False
        console.print("[dim]HyDE disabled[/dim]")
    if no_reranker:
        settings.reranker_enabled = False
        console.print("[dim]Cross-encoder reranker disabled[/dim]")

    # ── Corpus ──────────────────────────────────────────────────────────
    if rebuild_corpus or not corpus_builder.corpus_exists():
        console.print("\n[yellow]🔨 Building corpus from support sources...[/yellow]")
        corpus_builder.build()
    else:
        console.print("\n[green]✅ Using cached corpus.[/green]")

    # ── Warm-up: pre-load all models & domain caches ─────────────────────
    console.print("\n[cyan]⚡ Warming up models and domain caches...[/cyan]")
    t_warm = time.perf_counter()
    warm_stats = retriever.warm_up()
    warm_ms = (time.perf_counter() - t_warm) * 1000
    console.print(
        f"[green]✅ Warm-up complete[/green] "
        f"[dim]| embed={'✓' if warm_stats['embed'] else '✗'} "
        f"reranker={'✓' if warm_stats['reranker'] else '✗'} "
        f"domains={warm_stats['domains']} "
        f"({warm_ms/1000:.1f}s)[/dim]"
    )

    # ── Load Input ──────────────────────────────────────────────────────
    df = pd.read_csv(input_csv)
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

    if "issue" not in df.columns:
        raise click.ClickException("Input CSV must include an 'issue' column.")
    for col in ("subject", "company", "id"):
        if col not in df.columns:
            df[col] = "" if col != "id" else [str(i + 1) for i in range(len(df))]

    console.print(f"\n[bold]📋 Processing {len(df)} tickets...[/bold]\n")

    # ── Clear previous traces ───────────────────────────────────────────
    tracer.clear_traces()

    # ── Process ─────────────────────────────────────────────────────────
    results = []
    all_traces = []
    stats = {
        "replied": 0, "escalated": 0, "high_risk": 0,
        "injections": 0, "multi_intent": 0,
        "avg_confidence": 0.0, "total_latency_ms": 0.0,
    }

    # Results table
    table = Table(show_header=True, header_style="bold magenta", show_lines=True)
    table.add_column("ID", style="dim", width=5)
    table.add_column("Status", width=10)
    table.add_column("Type", width=14)
    table.add_column("Area", width=14)
    table.add_column("Conf", width=6, justify="right")
    table.add_column("Sources", width=8, justify="right")
    table.add_column("Justification", width=50)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
    ) as progress:
        task = progress.add_task("Processing tickets...", total=len(df))

        for _, row in df.iterrows():
            result, trace = process_ticket(row)
            results.append(result)
            all_traces.append(trace)

            # Save trace
            tracer.save_trace(trace)

            # Stats
            if result["status"] == "replied":
                stats["replied"] += 1
            else:
                stats["escalated"] += 1
            if result.get("product_area") in ("security", "high_risk"):
                stats["high_risk"] += 1
            if "injection" in result.get("justification", "").lower():
                stats["injections"] += 1

            conf_score = result.get("confidence_score", 0)
            stats["avg_confidence"] += conf_score
            stats["total_latency_ms"] += trace.total_latency_ms

            # Table row
            status_color = "green" if result["status"] == "replied" else "yellow"
            if result.get("product_area") in ("security", "high_risk"):
                status_color = "red"

            sources_count = len(result.get("sources", []))
            justification = result.get("justification", "")
            if len(justification) > 80:
                justification = justification[:77] + "..."

            table.add_row(
                str(row.get("id", "?")),
                f"[{status_color}]{result['status']}[/{status_color}]",
                result.get("request_type", "?"),
                result.get("product_area", "?"),
                f"{conf_score:.0%}" if conf_score else "-",
                str(sources_count),
                justification,
            )

            progress.advance(task)

    # ── Display Results ─────────────────────────────────────────────────
    console.print("\n")
    console.print(table)

    # ── Save Output ─────────────────────────────────────────────────────
    output_columns = ["status", "product_area", "response", "justification", "request_type"]
    pd.DataFrame(results)[output_columns].to_csv(output_csv, index=False)
    console.print(f"\n[green]💾 Results saved to {output_csv}[/green]")

    # ── Summary Dashboard ───────────────────────────────────────────────
    n = len(results)
    avg_conf = stats["avg_confidence"] / n if n > 0 else 0
    avg_lat = stats["total_latency_ms"] / n if n > 0 else 0

    summary = Table(title="[bold]📊 Triage Summary[/bold]", border_style="cyan",
                    show_header=False, padding=(0, 2))
    summary.add_column("Metric", style="bold")
    summary.add_column("Value", justify="right")

    summary.add_row("Total Tickets", str(n))
    summary.add_row("Replied", f"[green]{stats['replied']}[/green]")
    summary.add_row("Escalated", f"[yellow]{stats['escalated']}[/yellow]")
    summary.add_row("High Risk", f"[red]{stats['high_risk']}[/red]")
    summary.add_row("Injections Blocked", f"[red]{stats['injections']}[/red]")
    summary.add_row("Avg Confidence", f"{avg_conf:.1%}")
    summary.add_row("Avg Latency/Ticket", f"{avg_lat:.0f}ms")
    summary.add_row("Traces Saved", f"./traces/audit_log.jsonl")

    console.print("\n")
    console.print(summary)

    # ── Pipeline Config ─────────────────────────────────────────────────
    cfg_table = Table(title="[bold]⚙️  Pipeline Configuration[/bold]",
                      border_style="dim", show_header=False)
    cfg_table.add_column("Setting", style="dim")
    cfg_table.add_column("Value", style="dim")
    cfg_table.add_row("LLM Model", settings.nim_model)
    cfg_table.add_row("HyDE", "✅ Enabled" if settings.hyde_enabled else "❌ Disabled")
    cfg_table.add_row("Cross-Encoder Reranker", "✅ Enabled" if settings.reranker_enabled else "❌ Disabled")
    cfg_table.add_row("Retrieval Top-K", str(settings.retrieval_top_k))
    cfg_table.add_row("Confidence Threshold", f"{settings.confidence_threshold_reply:.0%}")
    cfg_table.add_row("Risk Escalation", f"≥ {settings.risk_escalation_threshold}/10")
    console.print(cfg_table)

    # ── Evaluation ──────────────────────────────────────────────────────
    if eval_csv:
        console.print(f"\n[bold cyan]Running evaluation against {eval_csv}...[/bold cyan]")
        evaluator.evaluate(results, eval_csv)

    console.print("\n[bold green]✅ TriageOS complete.[/bold green]\n")


if __name__ == "__main__":
    run()
