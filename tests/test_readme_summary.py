"""
Offline tests of the generated README sections (src/orchestration/readme_summary.py):
the buy-candidate table with the dashboard price filter, the validation metrics, the
lift charts, the replacement between the marker comments and the behavior without
markers or file.
"""
import logging
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional
from xml.etree import ElementTree

import pytest

from src.orchestration.lift_chart import axis_ticks, bar_axis_ticks
from src.orchestration.readme_summary import (BUY_CANDIDATES_BLOCK, CHART_DIR, HIT_RATE_CHART, MODEL_METRICS_BLOCK,
                                              RETURN_CHART, block_markers, render_buy_candidates,
                                              render_lift_charts, render_model_metrics, replace_block,
                                              update_readme)
from src.orchestration.report import publish_report


def _payload(ticker: str, prediction: str, price: float, rank: Optional[int] = None,
             score: Optional[int] = None) -> Dict[str, Any]:
    """Builds a prediction payload with the fields the README table reads."""
    payload: Dict[str, Any] = {'stock_name': ticker, 'company_name': f"{ticker}  AG | O.N.",
                               'final_prediction': prediction, 'latest_price': price,
                               'step1_model': {'rank': rank}}
    if score is not None:
        payload['step2_model'] = {'feature_diagnostics': {'Total Score': score, 'Applicable Rules': 10}}
    return payload


def _report(gate_passed: bool = True) -> Dict[str, Any]:
    """Builds a batch report with two buy candidates above the price limit and one below."""
    return {
        'execution_date': '2026-12-11T01:30:00.000000Z',
        'parameters': {'step1_up_share': 0.10, 'threshold': 0.10, 'horizon_days': 126},
        'step1_model': {
            'scoring_date': '2026-12-10',
            'cross_section': {'n_ranked': 359},
            'gate': {'passed': gate_passed, 'reason': None if gate_passed else 'ci_lower_at_or_below_threshold'},
            'validation': {'auc_mean': 0.5617, 'auc_ci': [0.545, 0.5759], 'n_dates': 89,
                           'share_dates_above_half': 0.9326, 'top_hit_rate': 0.4013, 'base_rate': 0.3254,
                           'top_minus_universe_fwd': 0.0623, 'years': [{'year': 2019}, {'year': 2026}]},
        },
        'predictions': [
            _payload('BBB.DE', 'UP_FINAL_BUY', 50.0, rank=9, score=8),
            _payload('AAA.DE', 'UP_FINAL_BUY', 20.0, rank=4, score=7),
            _payload('PEN.DE', 'UP_FINAL_BUY', 10.0, rank=2, score=9),
            _payload('UPP.DE', 'UP', 30.0, rank=1),
            _payload('NOT.DE', 'NOT_UP', 30.0, rank=200),
        ],
    }


def _readme() -> str:
    """Returns a README text with both generated blocks and text around them."""
    buy_begin, buy_end = block_markers(BUY_CANDIDATES_BLOCK)
    metrics_begin, metrics_end = block_markers(MODEL_METRICS_BLOCK)
    return f"# Title\n\n{buy_begin}\nold table\n{buy_end}\n\nkept text\n\n{metrics_begin}\n{metrics_end}\n\nfooter\n"


def test_the_table_lists_buy_candidates_above_the_price_limit_by_rank() -> None:
    table = render_buy_candidates(_report(), min_price_eur=10, fundamentals_updated=date(2026, 11, 24))
    rows = [line for line in table.splitlines() if line.startswith('| ') and '.DE' in line]
    assert rows == ['| 4 | AAA.DE AG \\| O.N. | AAA.DE | 20.00 | 7 of 10 |',
                    '| 9 | BBB.DE AG \\| O.N. | BBB.DE | 50.00 | 8 of 10 |']
    assert table.startswith('2 stocks out of 359 ranked passed both steps in the run of 2026-12-11 '
                            'on the closing prices of 2026-12-10.')
    assert '1 more at or below EUR 10 is left out' in table
    assert 'cached on 2026-11-24' in table
    assert 'UPP.DE' not in table and 'NOT.DE' not in table


def test_a_failed_gate_and_an_empty_list_are_stated_without_a_table() -> None:
    failed = _report(gate_passed=False)
    failed['predictions'] = [_payload('NOT.DE', 'NOT_UP', 30.0)]
    assert 'the model gate failed' in render_buy_candidates(failed, min_price_eur=10)

    empty = _report()
    empty['predictions'] = [_payload('PEN.DE', 'UP_FINAL_BUY', 5.0, rank=2, score=9)]
    text = render_buy_candidates(empty, min_price_eur=10)
    assert text.startswith('No stock priced above EUR 10 passed both steps')
    assert '|' not in text


def test_the_metrics_come_from_the_validation_of_the_report() -> None:
    metrics = render_model_metrics(_report())
    assert '| 0.562 (95% interval 0.545 to 0.576) |' in metrics
    assert '| 89 month-ends from 2019 to 2026 |' in metrics
    assert '| Stocks in the top 10% that gained at least 10% | 40.1%, against 32.5% of all ranked stocks |' in metrics
    assert '| 126-day return of the top 10% minus all ranked stocks | +6.2 percentage points |' in metrics
    assert '| Model gate | passed |' in metrics
    assert 'failed (ci_lower_at_or_below_threshold)' in render_model_metrics(_report(gate_passed=False))


def _report_with_groups() -> Dict[str, Any]:
    """Builds the batch report with a lift table of three score groups."""
    report = _report()
    report['step1_model']['validation']['score_groups'] = [
        {'group': 1, 'n': 300, 'hit_rate': 0.4, 'lift': 1.23, 'mean_fwd': 0.0999},
        {'group': 2, 'n': 300, 'hit_rate': 0.3312, 'lift': 1.02, 'mean_fwd': 0.03},
        {'group': 3, 'n': 300, 'hit_rate': 0.2469, 'lift': 0.76, 'mean_fwd': -0.016},
    ]
    return report


def test_two_lift_charts_replace_the_table_when_the_report_has_score_groups() -> None:
    metrics = render_model_metrics(_report_with_groups())
    assert f"]({CHART_DIR}/{HIT_RATE_CHART})" in metrics and f"]({CHART_DIR}/{RETURN_CHART})" in metrics
    assert 'In the top group, 40.0% of the stocks gained at least 10% within 126 trading days.' in metrics
    assert 'In the bottom group it was 24.7%, and among all ranked stocks 32.5% (the dashed line).' in metrics
    assert 'The axis starts at 20%, not at zero' in metrics
    mean_return = ('The mean return over those 126 trading days was 10.0% in the top group, -1.6% in the bottom '
                   'group and 3.8% for all ranked stocks.')
    assert mean_return + "\n" in metrics   # no sentence on the best year without that value in the report
    report = _report_with_groups()
    report['step1_model']['validation']['top_group_without_best_year'] = {
        'year': 2020, 'mean_fwd': 0.0573, 'all_mean_fwd': 0.0151}
    assert (mean_return + ' Without 2020, the best year of the top group, its mean return was 5.7%, against 1.5% '
            'for all ranked stocks.') in render_model_metrics(report)
    assert ('Measured out of sample on 89 month-ends from 2019 to 2026. AUC of the ranking: 0.562 '
            '(95% interval 0.545 to 0.576). Model gate: passed. Recomputed in the run of 2026-12-11.') in metrics
    assert '| Metric | Value |' not in metrics


def test_the_charts_draw_one_bar_per_group_and_a_reference_line() -> None:
    charts = render_lift_charts(_report_with_groups())
    assert sorted(charts) == sorted([HIT_RATE_CHART, RETURN_CHART])
    for svg in charts.values():
        ElementTree.fromstring(svg)  # well-formed XML
        assert svg.count('<path class="bar"') == 3
        assert svg.count('<line class="reference"') == 1
        assert 'prefers-color-scheme: dark' in svg
    hit, ret = charts[HIT_RATE_CHART], charts[RETURN_CHART]
    assert '>Share of stocks that gained at least 10% within 126 trading days</text>' in hit
    assert '>40.0%</text>' in hit and '>24.7%</text>' in hit and '>32.5%</text>' in hit
    assert '>33.1%</text>' not in hit                             # only the first and the last bar are labeled
    assert '>20%</text>' in hit and '>0%</text>' not in hit      # the axis starts below the smallest bar
    assert '>0%</text>' in ret and '>-5%</text>' in ret          # the return axis contains zero
    assert '>10.0%</text>' in ret and '>-1.6%</text>' in ret and '>3.8%</text>' in ret
    assert render_lift_charts(_report()) == {}


def test_axis_ticks_enclose_the_values_with_round_steps() -> None:
    assert axis_ticks(24.7, 40.0, include_zero=False) == [20, 25, 30, 35, 40]
    assert axis_ticks(0.9, 10.0, include_zero=True) == [0, 2, 4, 6, 8, 10]
    assert axis_ticks(-3.0, 17.0, include_zero=True) == [-5, 0, 5, 10, 15, 20]
    assert axis_ticks(5.0, 5.0, include_zero=False) == [5.0, 5.2, 5.4, 5.6, 5.8, 6.0]
    # A bar chart that does not start at zero keeps a tick below its smallest bar
    assert bar_axis_ticks([25.0, 40.0], 32.0, include_zero=False) == [20, 25, 30, 35, 40]
    assert bar_axis_ticks([24.7, 40.0], 32.0, include_zero=False) == [20, 25, 30, 35, 40]
    assert bar_axis_ticks([1.0, 10.0], 4.0, include_zero=True) == [0, 2, 4, 6, 8, 10]


def test_a_report_without_model_summary_renders_no_metrics_table() -> None:
    report = _report()
    del report['step1_model']
    assert render_model_metrics(report) == 'The run of 2026-12-11 published no validation of the Step 1 model.'
    assert 'passed both steps in the run of 2026-12-11.' in render_buy_candidates(report, min_price_eur=10)


def test_only_the_text_between_the_markers_is_replaced() -> None:
    updated = replace_block(_readme(), BUY_CANDIDATES_BLOCK, 'new table\n')
    assert 'old table' not in updated
    assert updated.count('new table') == 1
    assert updated.startswith('# Title\n') and 'kept text' in updated and updated.endswith('footer\n')
    assert replace_block(updated, BUY_CANDIDATES_BLOCK, 'new table') == updated
    with pytest.raises(ValueError):
        replace_block('no markers here', BUY_CANDIDATES_BLOCK, 'x')


def test_publish_updates_the_readme_only_when_a_path_is_given(tmp_path: Path,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)  # no fundamentals manifest: the refresh date is left out
    readme = tmp_path / 'README.md'
    readme.write_text(_readme(), encoding='utf-8')
    report = _report()
    settings = {'history_retention_days': 200, 'min_price_eur': 10}
    now = datetime(2026, 12, 11, 1, 30, tzinfo=timezone.utc)

    publish_report(report['predictions'], settings, str(tmp_path / 'out'), now=now)
    assert readme.read_text(encoding='utf-8') == _readme()

    publish_report(report['predictions'], settings, str(tmp_path / 'out'), now=now,
                   step1_model_summary=report['step1_model'], readme_path=str(readme))
    text = readme.read_text(encoding='utf-8')
    assert '| 4 | AAA.DE AG \\| O.N. | AAA.DE | 20.00 | 7 of 10 |' in text
    assert '| Model gate | passed |' in text
    assert 'old table' not in text and 'kept text' in text and 'cached on' not in text


def test_missing_markers_or_file_are_logged_and_do_not_stop_the_run(tmp_path: Path,
                                                                     caplog: pytest.LogCaptureFixture) -> None:
    readme = tmp_path / 'README.md'
    readme.write_text('# Title without markers\n', encoding='utf-8')
    with caplog.at_level(logging.WARNING):
        assert update_readme(str(readme), _report(), 10) is False
        assert update_readme(str(tmp_path / 'missing.md'), _report(), 10) is False
    assert readme.read_text(encoding='utf-8') == '# Title without markers\n'
    assert len([r for r in caplog.records if 'were not updated' in r.message]) == 2


def test_a_malformed_report_leaves_the_readme_unchanged(tmp_path: Path) -> None:
    readme = tmp_path / 'README.md'
    readme.write_text(_readme(), encoding='utf-8')
    report = _report()
    report['step1_model']['validation']['years'] = ['2019']
    assert update_readme(str(readme), report, 10) is False
    assert readme.read_text(encoding='utf-8') == _readme()
    assert list(tmp_path.iterdir()) == [readme]


def test_the_charts_are_written_next_to_the_readme(tmp_path: Path) -> None:
    readme = tmp_path / 'README.md'
    readme.write_text(_readme(), encoding='utf-8')
    assert update_readme(str(readme), _report_with_groups(), 10) is True
    chart_dir = tmp_path.joinpath(*CHART_DIR.split('/'))
    assert sorted(path.name for path in chart_dir.iterdir()) == sorted([HIT_RATE_CHART, RETURN_CHART])
    assert f"]({CHART_DIR}/{HIT_RATE_CHART})" in readme.read_text(encoding='utf-8')
