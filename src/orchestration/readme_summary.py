"""
Generated sections of the root README.md: the table of the current buy candidates and
the validation of the Step 1 model (lift chart per score group, AUC and model gate). Both are rendered from the published batch
report and written between marker comments, so the nightly consolidation keeps them
current (scripts/04_consolidate.py).
"""
import logging
import os
import re
from datetime import date
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

BUY_CANDIDATES_BLOCK = 'buy-candidates'
MODEL_METRICS_BLOCK = 'model-metrics'
NOT_AVAILABLE = 'n/a'
# Colors of the lift chart (bars, line of all ranked stocks); legible on light and dark pages
LIFT_CHART_COLORS = ('#4c78a8', '#f58518')


def block_markers(name: str) -> tuple[str, str]:
    """Returns the begin and end marker comments of a generated README block."""
    return f"<!-- BEGIN GENERATED: {name} -->", f"<!-- END GENERATED: {name} -->"


def replace_block(text: str, name: str, body: str) -> str:
    """
    Replaces the content between the markers of a generated block.

    Args:
        text (str): The README text.
        name (str): Block name used in the marker comments.
        body (str): New content of the block (without the markers).

    Returns:
        str: The text with the block replaced.

    Raises:
        ValueError: If the text does not contain exactly one begin and one end marker
            of the block, in this order.
    """
    begin, end = block_markers(name)
    if text.count(begin) != 1 or text.count(end) != 1 or text.index(begin) > text.index(end):
        raise ValueError(f"README block '{name}' needs exactly one begin and one end marker")
    head = text[:text.index(begin) + len(begin)]
    tail = text[text.index(end):]
    return f"{head}\n{body.strip()}\n{tail}"


def _percent(value: Optional[float], digits: int = 1) -> str:
    """Formats a share (0.401) as a percentage (40.1%), or 'n/a' if it is missing."""
    return NOT_AVAILABLE if value is None else f"{100 * value:.{digits}f}%"


def _cell(value: Any) -> str:
    """Makes a value safe for a markdown table cell (single spaces, escaped pipes)."""
    return re.sub(r'\s+', ' ', str(value)).strip().replace('|', '\\|')


def _run_date(report: Dict[str, Any]) -> str:
    """Returns the date part of the report's execution time."""
    return str(report.get('execution_date', ''))[:10] or NOT_AVAILABLE


def _rules_met(payload: Dict[str, Any]) -> str:
    """Returns the Step 2 result of a payload as '<met> of <applicable>'."""
    diagnostics = (payload.get('step2_model') or {}).get('feature_diagnostics') or {}
    met, applicable = diagnostics.get('Total Score'), diagnostics.get('Applicable Rules')
    if met is None or applicable is None:
        return NOT_AVAILABLE
    return f"{met} of {applicable}"


def render_buy_candidates(report: Dict[str, Any], min_price_eur: float,
                          fundamentals_updated: Optional[date] = None) -> str:
    """
    Renders the buy candidates (`UP_FINAL_BUY`) of a batch report as a markdown table.

    Stocks priced at or below `min_price_eur` are left out, as on the dashboard. The
    rows are ordered by the Step 1 rank.

    Args:
        report (Dict[str, Any]): The published batch report.
        min_price_eur (float): Price limit of the dashboard (`min_price_eur`).
        fundamentals_updated (Optional[date]): Last refresh of the fundamentals cache.

    Returns:
        str: Markdown of the block.
    """
    model = report.get('step1_model') or {}
    buys = [p for p in report.get('predictions', []) if p.get('final_prediction') == 'UP_FINAL_BUY']
    shown = [p for p in buys if (p.get('latest_price') or 0) > min_price_eur]
    shown.sort(key=lambda p: ((p.get('step1_model') or {}).get('rank') or float('inf'), p.get('stock_name', '')))

    run_date = _run_date(report)
    scoring_date = model.get('scoring_date')
    run = f"the run of {run_date}" + (f" on the closing prices of {scoring_date}" if scoring_date else "")
    n_ranked = (model.get('cross_section') or {}).get('n_ranked')
    gate = model.get('gate') or {}

    lines: List[str] = []
    if gate.get('passed') is False:
        lines.append(f"No buy candidates in {run}: the model gate failed, so no stock was marked UP.")
    elif not shown:
        lines.append(f"No stock priced above EUR {min_price_eur:g} passed both steps in {run}.")
    else:
        of_ranked = f" out of {n_ranked} ranked" if n_ranked else ""
        noun = "stock" if len(shown) == 1 else "stocks"
        lines.append(f"{len(shown)} {noun}{of_ranked} passed both steps in {run}.")
        lines.append("")
        lines.append("| Step 1 rank | Company | Ticker | Close (EUR) | Step 2 rules met |")
        lines.append("|---:|---|---|---:|---|")
        for payload in shown:
            rank = (payload.get('step1_model') or {}).get('rank')
            lines.append(f"| {rank if rank is not None else NOT_AVAILABLE} "
                         f"| {_cell(payload.get('company_name') or payload.get('stock_name', ''))} "
                         f"| {_cell(payload.get('stock_name', ''))} "
                         f"| {payload['latest_price']:.2f} "
                         f"| {_rules_met(payload)} |")

    notes = []
    hidden = len(buys) - len(shown)
    if hidden:
        verb = "is" if hidden == 1 else "are"
        notes.append(f"{hidden} more at or below EUR {min_price_eur:g} {verb} left out, as on the dashboard.")
    if fundamentals_updated is not None:
        notes.append(f"Step 2 read the financial statements cached on {fundamentals_updated.isoformat()}.")
    if notes:
        lines.extend(["", " ".join(notes)])
    return "\n".join(lines)


def _auc_text(validation: Dict[str, Any]) -> str:
    """Formats the validation AUC with its 95% interval."""
    auc, interval = validation.get('auc_mean'), validation.get('auc_ci') or [None, None]
    text = NOT_AVAILABLE if auc is None else f"{auc:.3f}"
    if interval[0] is not None and interval[1] is not None:
        text += f" (95% interval {interval[0]:.3f} to {interval[1]:.3f})"
    return text


def _test_period(validation: Dict[str, Any]) -> str:
    """Formats the number of test dates and the test years."""
    years = [y['year'] for y in validation.get('years') or [] if y.get('year') is not None]
    period = f" from {min(years)} to {max(years)}" if years else ""
    return f"{validation.get('n_dates', NOT_AVAILABLE)} month-ends{period}"


def _gate_text(gate: Dict[str, Any]) -> str:
    """Formats the result of the model gate."""
    return {True: "passed", False: f"failed ({gate.get('reason')})"}.get(gate.get('passed'), NOT_AVAILABLE)


def render_lift_chart(groups: List[Dict[str, Any]], base_rate: float, threshold: str, horizon: Any) -> str:
    """
    Renders the lift table of the validation as a Mermaid bar chart.

    The bars are the hit rates of the score groups in percent; a flat line marks the hit
    rate of all ranked stocks.

    Args:
        groups (List[Dict[str, Any]]): Score groups of the validation (`group`, `hit_rate`),
            ordered from the highest scores to the lowest.
        base_rate (float): Hit rate of all ranked stocks.
        threshold (str): Target gain as text, for example '10%'.
        horizon (Any): Horizon of the target in trading days.

    Returns:
        str: A fenced Mermaid `xychart-beta` block.
    """
    share = 100 / len(groups)
    rates = [100 * group['hit_rate'] for group in groups]
    upper = 5 * (int(max(rates + [100 * base_rate]) // 5) + 1)
    labels = ", ".join(f'"{group["group"]}"' for group in groups)
    return "\n".join([
        "```mermaid",
        "---",
        "config:",
        "  themeVariables:",
        "    xyChart:",
        f'      plotColorPalette: "{", ".join(LIFT_CHART_COLORS)}"',
        "---",
        "xychart-beta",
        f'    title "Stocks that gained at least {threshold} within {horizon} trading days, by score group"',
        f'    x-axis "Score group (1 = top {share:.0f}% of the daily ranking, {len(groups)} = bottom {share:.0f}%)" [{labels}]',
        f'    y-axis "Share of the group (%)" 0 --> {upper}',
        f'    bar [{", ".join(f"{rate:.1f}" for rate in rates)}]',
        f'    line [{", ".join(f"{100 * base_rate:.1f}" for _ in rates)}]',
        "```",
    ])


def render_model_metrics(report: Dict[str, Any]) -> str:
    """
    Renders the walk-forward validation of the Step 1 model: the lift chart per score
    group with the AUC and the gate below it. A report without the lift table (written
    before `score_groups` existed) is rendered as a table of the overall metrics.

    Args:
        report (Dict[str, Any]): The published batch report.

    Returns:
        str: Markdown of the block.
    """
    model = report.get('step1_model') or {}
    validation = model.get('validation') or {}
    run_date = _run_date(report)
    if not validation:
        return f"The run of {run_date} published no validation of the Step 1 model."

    parameters = report.get('parameters') or {}
    top = _percent(parameters.get('step1_up_share'), 0)
    threshold = _percent(parameters.get('threshold'), 0)
    horizon = parameters.get('horizon_days', NOT_AVAILABLE)
    gate_text = _gate_text(model.get('gate') or {})
    base_rate = validation.get('base_rate')

    groups = [g for g in validation.get('score_groups') or [] if g.get('hit_rate') is not None]
    if len(groups) >= 2 and base_rate is not None:
        return "\n".join([
            render_lift_chart(groups, base_rate, threshold, horizon),
            "",
            f"The stocks of every test date are split into {len(groups)} groups of equal size by their model "
            f"score. In the top group, {_percent(groups[0]['hit_rate'])} of the stocks gained at least {threshold} "
            f"within {horizon} trading days. In the bottom group it was {_percent(groups[-1]['hit_rate'])}, and "
            f"among all ranked stocks {_percent(base_rate)} (the line).",
            "",
            f"Measured out of sample on {_test_period(validation)}. AUC of the ranking: {_auc_text(validation)}. "
            f"Model gate: {gate_text}. Recomputed in the run of {run_date}.",
        ])

    excess = validation.get('top_minus_universe_fwd')
    excess_text = NOT_AVAILABLE if excess is None else f"{100 * excess:+.1f} percentage points"
    rows = [
        ("Out-of-sample AUC of the ranking (0.5 is chance)", _auc_text(validation)),
        ("Test dates", _test_period(validation)),
        ("Test dates with an AUC above 0.5", _percent(validation.get('share_dates_above_half'), 0)),
        (f"Stocks in the top {top} that gained at least {threshold}",
         f"{_percent(validation.get('top_hit_rate'))}, against {_percent(base_rate)} of all ranked stocks"),
        (f"{horizon}-day return of the top {top} minus all ranked stocks", excess_text),
        ("Model gate", gate_text),
    ]
    lines = ["| Metric | Value |", "|---|---|"]
    lines.extend(f"| {name} | {value} |" for name, value in rows)
    lines.extend(["", f"Walk-forward validation, recomputed in the run of {run_date}."])
    return "\n".join(lines)


def update_readme(readme_path: str, report: Dict[str, Any], min_price_eur: float,
                  fundamentals_updated: Optional[date] = None) -> bool:
    """
    Rewrites the generated blocks of the README from a batch report.

    A missing file, missing markers or a report with an unexpected structure do not stop
    the run: the README is a view of the report, and the report itself is already
    published at this point.

    Args:
        readme_path (str): Path of the README.md to update.
        report (Dict[str, Any]): The published batch report.
        min_price_eur (float): Price limit of the dashboard (`min_price_eur`).
        fundamentals_updated (Optional[date]): Last refresh of the fundamentals cache.

    Returns:
        bool: True if the file was read and both blocks were rendered into it.
    """
    try:
        with open(readme_path, 'r', encoding='utf-8') as f:
            text = f.read()
        updated = replace_block(text, BUY_CANDIDATES_BLOCK,
                                render_buy_candidates(report, min_price_eur, fundamentals_updated))
        updated = replace_block(updated, MODEL_METRICS_BLOCK, render_model_metrics(report))
        if updated != text:
            # Written to a temporary file first, so a failed write never truncates the README
            temporary_path = f"{readme_path}.tmp"
            with open(temporary_path, 'w', encoding='utf-8') as f:
                f.write(updated)
            os.replace(temporary_path, readme_path)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as e:
        logger.warning(f"The generated sections of {readme_path} were not updated: {e}")
        return False
    logger.info(f"Updated the buy candidates and model metrics in {readme_path}.")
    return True
