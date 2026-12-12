"""
SVG bar charts of the Step 1 lift table for the root README.md: one thin bar per score
group and a dashed reference line for all ranked stocks. The charts are plain SVG text,
so no plotting library is needed.
"""
import math
from typing import List, Sequence
from xml.sax.saxutils import escape

# Geometry of a chart in pixels
WIDTH, HEIGHT = 760, 360
MARGIN_LEFT, MARGIN_RIGHT, MARGIN_TOP, MARGIN_BOTTOM = 62, 128, 62, 58
BAR_WIDTH = 24
BAR_RADIUS = 4
TARGET_TICKS = 5

# Colors on the light and on the dark surface (the page's color scheme selects the set)
STYLE = """
    text { font-family: -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif; }
    .surface { fill: #ffffff; }
    .ink { fill: #191919; }
    .ink2 { fill: #666666; }
    .grid { stroke: #e7e7e7; stroke-width: 1; }
    .axis { stroke: #c2c2c2; stroke-width: 1; }
    .bar { fill: #257de0; }
    .reference { stroke: #666666; stroke-width: 1.5; stroke-dasharray: 6 4; }
    @media (prefers-color-scheme: dark) {
      .surface { fill: #191919; }
      .ink { fill: #efefef; }
      .ink2 { fill: #9c9c9c; }
      .grid { stroke: #303030; }
      .axis { stroke: #474747; }
      .bar { fill: #338ced; }
      .reference { stroke: #9c9c9c; }
    }
"""

def axis_ticks(low: float, high: float, include_zero: bool) -> List[float]:
    """
    Returns evenly spaced axis ticks that enclose a value range.

    The spacing is 1, 2 or 5 times a power of ten, chosen to give about TARGET_TICKS
    intervals. Without `include_zero` the axis starts at the tick below the smallest
    value.

    Args:
        low (float): Smallest value to show.
        high (float): Largest value to show.
        include_zero (bool): Whether the axis has to contain zero.

    Returns:
        List[float]: The ticks from the lower to the upper end of the axis.
    """
    if include_zero:
        low, high = min(low, 0.0), max(high, 0.0)
    if high <= low:
        high = low + 1.0
    raw = (high - low) / TARGET_TICKS
    magnitude = 10 ** math.floor(math.log10(raw))
    step = next(factor * magnitude for factor in (1, 2, 5, 10) if factor * magnitude >= raw - 1e-12)
    first = math.floor(low / step + 1e-9)
    last = math.ceil(high / step - 1e-9)
    return [round(index * step, 10) for index in range(first, last + 1)]


def bar_axis_ticks(values: Sequence[float], reference: float, include_zero: bool) -> List[float]:
    """
    Returns the y-axis ticks of a bar chart of `values` with a reference line.

    Without `include_zero` the axis starts at a tick below the smallest value, so that
    the shortest bar keeps a visible height.

    Args:
        values (Sequence[float]): Bar values.
        reference (float): Height of the reference line.
        include_zero (bool): Whether the axis has to contain zero.

    Returns:
        List[float]: The ticks from the lower to the upper end of the axis.
    """
    shown = list(values) + [reference]
    ticks = axis_ticks(min(shown), max(shown), include_zero)
    if not include_zero and ticks[0] >= min(shown):
        ticks.insert(0, round(2 * ticks[0] - ticks[1], 10))
    return ticks


def _bar_path(x: float, y_base: float, y_value: float) -> str:
    """Returns the outline of a bar: square at the baseline, rounded at the data end."""
    left, right = round(x - BAR_WIDTH / 2, 1), round(x + BAR_WIDTH / 2, 1)
    radius = min(BAR_RADIUS, abs(y_base - y_value))
    turn = radius if y_value < y_base else -radius   # towards the baseline
    sweep = 1 if y_value < y_base else 0
    return (f"M{left},{y_base} L{left},{round(y_value + turn, 1)} "
            f"A{radius},{radius} 0 0 {sweep} {round(left + radius, 1)},{y_value} "
            f"L{round(right - radius, 1)},{y_value} "
            f"A{radius},{radius} 0 0 {sweep} {right},{round(y_value + turn, 1)} L{right},{y_base} Z")


def render_bar_chart(title: str, y_label: str, x_label: str, labels: Sequence[str], values: Sequence[float],
                     reference: float, reference_name: str, include_zero: bool, unit: str = '%') -> str:
    """
    Renders one bar per group and a dashed reference line as SVG.

    The bars are thin and share one color; horizontal hairlines replace the frame of the
    plot. The first and the last bar carry their value as text, the other values are read
    from the axis. The reference line ends in its name and value. With `include_zero`
    the bars grow from zero (downwards for negative values), otherwise from the lower end
    of the axis.

    Args:
        title (str): Chart title.
        y_label (str): Label of the y-axis.
        x_label (str): Label of the x-axis.
        labels (Sequence[str]): Group labels along the x-axis.
        values (Sequence[float]): Value of every group.
        reference (float): Height of the reference line.
        reference_name (str): Name written at the end of the reference line.
        include_zero (bool): Whether the y-axis has to contain zero.
        unit (str): Unit appended to the tick and value labels.

    Returns:
        str: The SVG document.
    """
    ticks = bar_axis_ticks(values, reference, include_zero)
    lower, upper = ticks[0], ticks[-1]
    baseline = 0.0 if include_zero else lower
    plot_left, plot_right = MARGIN_LEFT, WIDTH - MARGIN_RIGHT
    plot_top, plot_bottom = MARGIN_TOP, HEIGHT - MARGIN_BOTTOM
    band = (plot_right - plot_left) / len(values)

    def y_of(value: float) -> float:
        return round(plot_bottom - (value - lower) / (upper - lower) * (plot_bottom - plot_top), 1)

    def x_of(index: int) -> float:
        return round(plot_left + band * (index + 0.5), 1)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" width="{WIDTH}" '
        f'height="{HEIGHT}" role="img" aria-labelledby="title">',
        f'<title id="title">{escape(title)}</title>',
        f'<style>{STYLE}</style>',
        f'<rect class="surface" width="{WIDTH}" height="{HEIGHT}"/>',
        f'<text class="ink" x="{plot_left}" y="28" font-size="15" font-weight="600">{escape(title)}</text>',
    ]
    for tick in ticks:
        y = y_of(tick)
        line_class = 'axis' if tick == baseline else 'grid'
        parts.append(f'<line class="{line_class}" x1="{plot_left}" x2="{plot_right}" y1="{y}" y2="{y}"/>')
        parts.append(f'<text class="ink2" x="{plot_left - 8}" y="{y + 4}" font-size="11" '
                     f'text-anchor="end">{tick:g}{escape(unit)}</text>')
    for index, label in enumerate(labels):
        parts.append(f'<text class="ink2" x="{x_of(index)}" y="{plot_bottom + 18}" font-size="11" '
                     f'text-anchor="middle">{escape(str(label))}</text>')
    middle_y = (plot_top + plot_bottom) / 2
    parts.append(f'<text class="ink2" x="{(plot_left + plot_right) / 2}" y="{HEIGHT - 14}" font-size="12" '
                 f'text-anchor="middle">{escape(x_label)}</text>')
    parts.append(f'<text class="ink2" x="16" y="{middle_y}" font-size="12" text-anchor="middle" '
                 f'transform="rotate(-90 16 {middle_y})">{escape(y_label)}</text>')

    base_y = y_of(baseline)
    for index, value in enumerate(values):
        parts.append(f'<path class="bar" d="{_bar_path(x_of(index), base_y, y_of(value))}"/>')
    for index in (0, len(values) - 1):
        value_y = y_of(values[index])
        label_y = value_y - 7 if values[index] >= baseline else value_y + 15
        parts.append(f'<text class="ink" x="{x_of(index)}" y="{label_y}" font-size="11" font-weight="600" '
                     f'text-anchor="middle">{values[index]:.1f}{escape(unit)}</text>')

    reference_y = y_of(reference)
    parts.append(f'<line class="reference" x1="{plot_left}" x2="{plot_right}" y1="{reference_y}" y2="{reference_y}"/>')
    parts.append(f'<text class="ink2" x="{plot_right + 8}" y="{reference_y - 2}" font-size="11">'
                 f'{escape(reference_name)}</text>')
    parts.append(f'<text class="ink2" x="{plot_right + 8}" y="{reference_y + 12}" font-size="11">'
                 f'{reference:.1f}{escape(unit)}</text>')
    parts.append('</svg>')
    return "\n".join(parts) + "\n"
