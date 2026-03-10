# Feature 03 — Reliability Diagrams

**Branch**: `feature/03-reliability-diagrams`  
**Depends on**: Features 01, 02

## Goal

Implement reliability diagram plotting — the most informative visual diagnostic for calibration. Includes confidence histogram subplot and multi-model comparison.

## Module Structure

```
src/ds_calibrate_ml/visualization/
├── __init__.py
└── reliability.py
```

## Functions to Implement

### `reliability.py`

```python
def reliability_diagram(
    y_true,
    y_prob,
    *,
    n_bins: int = 15,
    strategy: str = "uniform",
    show_histogram: bool = True,
    show_ece: bool = True,
    title: str | None = None,
    ax: matplotlib.axes.Axes | None = None,
    color: str | None = None,
    label: str | None = None,
) -> matplotlib.figure.Figure:
    """Plot a reliability diagram with optional confidence histogram.
    
    The reliability diagram plots mean predicted probability (x-axis) vs 
    observed frequency (y-axis) per bin. The diagonal represents perfect 
    calibration. Points above the diagonal indicate underconfidence; 
    below indicates overconfidence.
    
    Parameters
    ----------
    y_true : array-like of shape (n,)
    y_prob : array-like of shape (n,) — P(y=1) for binary
    n_bins : int, default=15
    strategy : {"uniform", "quantile"}
    show_histogram : bool, default=True
        If True, add a subplot below showing sample counts per bin.
        Sparsely populated bins produce unreliable estimates — the 
        histogram reveals this.
    show_ece : bool, default=True
        If True, annotate the plot with the ECE value.
    title : str, optional
    ax : Axes, optional — if provided, plot on this axes (no histogram subplot)
    color : str, optional
    label : str, optional — legend label for multi-model overlays
    
    Returns
    -------
    matplotlib.figure.Figure
    
    Notes
    -----
    For rigorous evaluation, optimal bin count scales as n^{1/3} 
    (Futami et al. 2024), and at least 1,000 samples are needed for 
    stable estimates with 15 bins — ideally 5,000+.
    """

def reliability_diagram_comparison(
    results: list[dict],
    *,
    n_bins: int = 15,
    strategy: str = "uniform",
    show_histogram: bool = True,
    title: str = "Calibration Comparison",
) -> matplotlib.figure.Figure:
    """Overlay reliability diagrams for multiple models.
    
    Parameters
    ----------
    results : list of dict, each with keys:
        - "y_true": array of shape (n,)
        - "y_prob": array of shape (n,)
        - "label": str — model name
        - "color": str, optional
    
    Returns
    -------
    matplotlib.figure.Figure
    """
```

## Visual Requirements

- Plot the perfect calibration diagonal as a dashed gray line
- Bin bars or points with error representation (either bar width or markers with connecting lines)
- Histogram subplot shares the x-axis with the reliability plot
- Color-code overconfident bins (below diagonal) vs underconfident bins (above diagonal) with subtle shading
- ECE annotation in a text box on the plot
- Use matplotlib's constrained_layout for clean spacing
- Default figure size: (7, 5) without histogram, (7, 7) with histogram

## Tests

File: `tests/test_visualization/test_reliability.py`

- **Smoke test**: `reliability_diagram` returns a `matplotlib.figure.Figure` and does not raise
- **With histogram**: figure has 2 axes (main + histogram)
- **Without histogram**: figure has 1 axes
- **Custom axes**: passing `ax=` plots on the provided axes
- **Comparison plot**: overlay of 3 models produces figure with correct number of legend entries
- **ECE annotation**: when `show_ece=True`, the axes contains a text element with "ECE"
- **Bin count**: number of bars/points matches non-empty bin count from `compute_bins`
- **Close all figures after tests** to avoid memory warnings (`plt.close("all")` in teardown)

## Acceptance Criteria

- Plots render without error for binary calibration data
- Visual inspection: diagonal line present, bars/points visible, histogram shows counts
- Comparison mode overlays multiple curves on same axes with legend
- `uv run pytest tests/test_visualization/` passes
