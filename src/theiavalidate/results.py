"""
Comparison results of a single column comparison across two tables.
Allows for inspection of the comparison results, including the passed/failed mask and the differing rows.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pandas as pd

from theiavalidate import reporting


@dataclass
class ColumnResult:
    """The outcome of comparing one column across the two tables.

    `passed` is the full per-key mask (True = match / within threshold). `left`
    and `right` hold display-ready values for the *differing* rows only — the
    comparator decides their representation.
    `measures` carries per-row numerics (e.g. percent_diff) surfaced per differing
    comparison in `differences_df`.
    `populated_left`/`populated_right` mark which cells hold a value (after
    na_values); without them every row counts as populated.
    """

    column: str
    method: str  # display label
    passed: pd.Series  # bool, indexed by key
    left: pd.Series  # differing rows only, indexed by key
    right: pd.Series
    measures: Optional[pd.DataFrame] = None  # per-key numerics, indexed by key
    populated_left: Optional[pd.Series] = None  # bool, indexed by key
    populated_right: Optional[pd.Series] = None

    @property
    def n_rows(self) -> int:
        """Shared rows, populated or not."""
        return int(len(self.passed))

    def _populated(self, mask: Optional[pd.Series]) -> pd.Series:
        if mask is None:
            return pd.Series(True, index=self.passed.index)
        return mask.astype(bool)

    @property
    def n_populated_left(self) -> int:
        return int(self._populated(self.populated_left).sum())

    @property
    def n_populated_right(self) -> int:
        return int(self._populated(self.populated_right).sum())

    @property
    def n_populated_either(self) -> int:
        """Rows with a value in at least one table: the rows that can differ.
        Rows empty in both tables pass and are not counted here."""
        either = self._populated(self.populated_left) | self._populated(
            self.populated_right
        )
        return int(either.sum())

    @property
    def n_differences(self) -> int:
        return int((~self.passed).sum())

    @property
    def percent_diff(self) -> Optional[pd.Series]:
        """Per-row percent difference, if the comparator computed it."""
        if self.measures is not None and "percent_diff" in self.measures.columns:
            return self.measures["percent_diff"]
        return None


@dataclass
class ComparisonResult:
    """The full comparison: per-column results plus what didn't line up."""

    key: str
    columns: dict[str, ColumnResult]
    left_name: str = "table1"
    right_name: str = "table2"
    # short names for column headers (summary, differences); default to the names
    left_label: Optional[str] = None
    right_label: Optional[str] = None
    rows_only_left: list = field(default_factory=list)
    rows_only_right: list = field(default_factory=list)
    columns_only_left: list[str] = field(default_factory=list)
    columns_only_right: list[str] = field(default_factory=list)
    # configured columns that couldn't be resolved: column -> "left"|"right"|"both"
    missing_columns: dict[str, str] = field(default_factory=dict)
    # shared rows empty in every compared column: key -> "left"|"right"|"both".
    # A warning only; it does not fail the gate.
    all_empty_rows: dict = field(default_factory=dict)
    # compared columns on the shared rows, as read (before na_values, parsing
    # or comparison); feeds `raw_differences_df`
    raw_left: Optional[pd.DataFrame] = field(default=None, repr=False)
    raw_right: Optional[pd.DataFrame] = field(default=None, repr=False)

    def __post_init__(self):
        if self.left_label is None:
            self.left_label = self.left_name
        if self.right_label is None:
            self.right_label = self.right_name

    @property
    def n_rows(self) -> int:
        """Rows shared by both tables (0 when no column was compared)."""
        first = next(iter(self.columns.values()), None)
        return first.n_rows if first is not None else 0

    @property
    def passed(self) -> bool:
        """Deterministic gate CI should check on: every compared column matched,
        no rows missing on either side, and no configured column went missing.
        (Unconfigured column extras — `columns_only_*` — do not fail the gate.)"""
        no_col_diffs = all(
            column.n_differences == 0 for column in self.columns.values()
        )
        return (
            no_col_diffs
            and not self.rows_only_left
            and not self.rows_only_right
            and not self.missing_columns
        )

    def summary_df(self) -> pd.DataFrame:
        """One row per column: method and difference counts — a census of where
        differences are, not how big. Per-comparison detail lives in
        `differences_df`."""
        rows = [
            {
                "column": name,
                "method": column.method,
                "n_rows": column.n_rows,
                "n_populated_left": column.n_populated_left,
                "n_populated_right": column.n_populated_right,
                "n_populated_either": column.n_populated_either,
                "n_differences": column.n_differences,
            }
            for name, column in self.columns.items()
        ]
        # explicit columns so an empty result (no columns compared) still has the
        # "column" index to set, rather than raising.
        cols = [
            "column",
            "method",
            "n_rows",
            "n_populated_left",
            "n_populated_right",
            "n_populated_either",
            "n_differences",
        ]
        return pd.DataFrame(rows, columns=cols).set_index("column")

    def differences_df(self) -> pd.DataFrame:
        """Differing rows only, with (column, table) MultiIndex columns. Numeric
        columns also get a `percent_diff` sub-column, so each differing comparison
        shows its percent difference beside the two values."""
        frames = []
        for name, column in self.columns.items():
            if column.n_differences == 0:
                continue
            data = {
                (name, self.left_label): column.left,
                (name, self.right_label): column.right,
            }
            percent = column.percent_diff
            if percent is not None:
                # restrict to the differing rows so we don't reintroduce passing rows
                data[(name, "percent_diff")] = percent.reindex(column.left.index)
            frames.append(pd.DataFrame(data))
        if not frames:
            return pd.DataFrame()
        out = pd.concat(frames, axis=1)
        out.columns = pd.MultiIndex.from_tuples(out.columns, names=["column", "table"])
        out.index.name = self.key
        return out

    def raw_differences_df(self) -> pd.DataFrame:
        """Original values wherever the two tables are not an exact match, in
        the `differences_df` layout (cells that match are left blank). Unlike
        `differences_df`, no comparison method is applied, so this also shows
        differences a method tolerates or normalizes away: values within a
        percent_diff threshold, reordered sets, different NA spellings."""
        if self.raw_left is None or self.raw_right is None:
            return pd.DataFrame()
        frames = []
        for name in self.columns:
            left, right = self.raw_left[name], self.raw_right[name]
            same = (left == right) | (left.isna() & right.isna())
            if same.all():
                continue
            idx = same.index[~same]
            frames.append(
                pd.DataFrame(
                    {
                        (name, self.left_label): left.loc[idx],
                        (name, self.right_label): right.loc[idx],
                    }
                )
            )
        if not frames:
            return pd.DataFrame()
        out = pd.concat(frames, axis=1)
        out.columns = pd.MultiIndex.from_tuples(out.columns, names=["column", "table"])
        out.index.name = self.key
        return out

    def differences_long_df(self) -> pd.DataFrame:
        """Tidy 'one differing cell per row' view, for the HTML report.

        `differences_df` is a wide, sparse matrix (one row per key, two or three
        columns per differing field) that scrolls sideways badly and is mostly
        empty cells. This flattens it so a reader scans *down* a fixed handful of
        columns — key, column, method, both values, percent_diff — instead of
        *across* dozens. Grouped by column so one field's differences cluster
        together. `percent_diff` is dropped when no compared column produced it.
        """
        rows = []
        for name, column in self.columns.items():
            if column.n_differences == 0:
                continue
            percent = column.percent_diff
            for key in column.left.index:
                rows.append(
                    {
                        self.key: key,
                        "column": name,
                        "method": column.method,
                        self.left_label: column.left.get(key),
                        self.right_label: column.right.get(key),
                        "percent_diff": (
                            percent.get(key) if percent is not None else None
                        ),
                    }
                )
        cols = [
            self.key,
            "column",
            "method",
            self.left_label,
            self.right_label,
            "percent_diff",
        ]
        df = pd.DataFrame(rows, columns=cols)
        if df["percent_diff"].isna().all():
            df = df.drop(columns=["percent_diff"])
        return df

    def to_dict(self) -> dict:
        """JSON-ready summary: counts and exclusives, no pandas. For CI asserts
        and passing results across process boundaries (e.g. bioforklift)."""
        return {
            "key": self.key,
            "passed": self.passed,
            "tables": {"left": self.left_name, "right": self.right_name},
            "labels": {"left": self.left_label, "right": self.right_label},
            "n_rows": self.n_rows,
            "exclusive_rows": {
                "left": list(self.rows_only_left),
                "right": list(self.rows_only_right),
            },
            "exclusive_columns": {
                "left": list(self.columns_only_left),
                "right": list(self.columns_only_right),
            },
            "missing_columns": dict(self.missing_columns),
            "warnings": {"all_empty_rows": dict(self.all_empty_rows)},
            "columns": {
                name: {
                    "method": column.method,
                    "n_populated_left": column.n_populated_left,
                    "n_populated_right": column.n_populated_right,
                    "n_populated_either": column.n_populated_either,
                    "n_differences": column.n_differences,
                }
                for name, column in self.columns.items()
            },
        }

    def write(
        self,
        outdir: str,
        *,
        prefix: str = "theiavalidate",
        tsv: bool = True,
        html: bool = False,
        pdf: bool = False,
        title: Optional[str] = None,
    ) -> Path:
        """Write artifacts. TSV here; html/pdf delegate to reporting.py (later)."""
        out = Path(outdir)
        out.mkdir(parents=True, exist_ok=True)
        if tsv:
            self.summary_df().to_csv(out / f"{prefix}_summary.tsv", sep="\t")
            diffs = self.differences_df()
            if not diffs.empty:
                diffs.to_csv(out / f"{prefix}_differences.tsv", sep="\t")
            raw = self.raw_differences_df()
            if not raw.empty:
                raw.to_csv(out / f"{prefix}_differences_raw.tsv", sep="\t")
        if html or pdf:
            reporting.render(
                self, out, prefix=prefix, html=html, pdf=pdf, title=title
            )

        return out
