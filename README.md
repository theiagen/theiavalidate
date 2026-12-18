# TheiaValidate

TheiaValidate compares two TSV files using a YAML configuration file.

The configuration defines which columns to compare amd their respective comparison method. TheiaValidate is mainly used to validate new releases of the [Public Health Bioinformatics (PHB)](https://github.com/theiagen/public_health_bioinformatics) workflows, but it works for any two tables that share a sample key.

Requires Python 3.12 or later.

## Install

```bash
uv sync
# or
pip install .
```

PDF output (`--pdf`) also requires [wkhtmltopdf](https://wkhtmltopdf.org/).

## Run

Each run needs a config and a join key.

The config is either a named preset (`--preset`) or your own YAML file (`--config`).

The join key is the column both tables use to identify samples. If the key is different between the tables, you must set this value with `--key1`/`key2` (these override any key set in the config).

```bash
# compare two Terra tables with the TheiaProk Illumina PE preset
theiavalidate validate TABLE1.tsv TABLE2.tsv --preset theiaprok_pe \
  --key1 entity:<table1>_id --key2 entity:<table2>_id \
  --label1 v4-2-0 --label2 v4-1-0 --outdir out --prefix theiaprok_pe --pdf

# compare with a custom config that already sets the key
theiavalidate validate TABLE1.tsv TABLE2.tsv --config my.yaml
```

Presets are not bundled with this package. By default, `--preset <name>` downloads `<name>.yaml` from the [PHB repo](https://github.com/theiagen/public_health_bioinformatics/tree/main/tests/config/theiavalidate) and caches it under `~/.cache/theiavalidate`. Use `--preset-dir` to read presets from a local directory instead (the preset name is the filename without its `.yaml` or `.yml` extension). See [Presets](#presets) for the available names and [CLI options](#cli-options) for every flag.

### CLI options

| option | description |
|---|---|
| `--version` | Prints the version of TheiaValidate |
| `--help` | Prints the help message |
| `validate` | main command to perform the validation; see below |

#### validate

| option | description |
|---|---|
| `TABLE1` `TABLE2` | The two TSV files to compare (positional). |
| `--config` | Path to a YAML config. Use either `--config` or `--preset`, not both. |
| `--preset` | Named workflow preset, e.g. `theiaprok_pe`. Resolved from `--preset-dir` if given, otherwise downloaded from the PHB repo and cached. |
| `--preset-dir` | Local directory of preset YAMLs to resolve `--preset` against (skips the download). Only applies with `--preset`. |
| `--preset-ref` | Git branch, tag, or commit to download presets from (default `main`). |
| `--refresh` | Re-download a cached preset instead of reusing the cached copy. Only applies with `--preset`. |
| `--key` | Join key column shared by both tables. Overrides the key in the config or preset. |
| `--key1` | Join key column in TABLE1. Overrides the config or preset; use with `--key2`. |
| `--key2` | Join key column in TABLE2. Overrides the config or preset; use with `--key1`. |
| `--outdir` | Directory for output files (default `.`). |
| `--prefix` | Output filename prefix (default `theiavalidate`). |
| `--title` | Report title, e.g. `TheiaProk Illumina PE v4.1.0 vs v4.2.0`. Shown above the table names in the HTML and PDF reports. |
| `--label1` | Short name for TABLE1 in column headers, e.g. `v4-1-0` (default: TABLE1's filename). |
| `--label2` | Short name for TABLE2 in column headers, e.g. `v4-2-0` (default: TABLE2's filename). Must differ from TABLE1's label. |
| `--html/--no-html` | Write an HTML report (default on). |
| `--pdf` | Also write a PDF report (requires `wkhtmltopdf`). |

`validate` exits with status 1 when differences are found.

### Python API

```python
from theiavalidate import compare_tables, Config

cfg = Config.from_yaml("my.yaml")
result = compare_tables(dev_df, main_df, cfg)   # pandas DataFrames in
assert result.passed
result.summary_df()
result.write("out/", prefix="run1", html=True)
```

## Data flow

```
TABLE1 ┐
       ├─ align ──► parse ──► coerce ──► compare ──► ComparisonResult ──► TSV / HTML / PDF
TABLE2 ┘  (key-join)  (split/  (to type)  (method)      (pass/fail
                       regex)                            + measure)
```

- **align** — outer-join on the key; shared rows are compared, exclusive rows/columns reported.
- **parse** — split a cell on a `delimiter`, or extract a `regex` group.
- **coerce** — cast to the column's `type` (`str`, `float`, `set[str]`, …).
- **compare** — run the column's `method`; a row passes if it matches / is within threshold.

## Config

```yaml
key: sample_id            # or key1/key2 for differing per-table columns
columns:
  gambit_predicted_taxon:
    method: exact
  assembly_length:
    type: float
    any_of:               # passes if EITHER branch passes
      - method: percent_diff
        threshold: 0.01
      - method: range
        threshold: 500
  amrfinderplus_amr_core_genes:
    method: exact
    type: set[str]         # order-independent set equality
    delimiter: ","
  pango_lineage:
    method: exact
    type: set[str]
    delimiter: [",", ";"]  # split on any of these
```

- `method`: how to compare a column
- `type`: python value to coerce into
- `mappings`: `na_values`, `delimiter`/`parse`
- `any_of`: list of `method` branches; a cell passes if **any** branch passes
- `all_of`: list of `method` branches; a cell passes only if **every** branch passes
- `delimiter`: custom delimiter for `method: exact` with `type: set[str]`; give a list (e.g. `[",", ";"]`) to split on any of several

## Comparison Methods

| method | use | notes |
|---|---|---|
| `exact` | equality | any type; `set[str]` → set equality |
| `percent_diff` | numeric within % | `threshold` as fraction (0.01 = 1%); scalar numeric only |
| `range` | numeric/date within absolute delta | `threshold` in value units (days for dates); scalar only |
| `ignore` | skip | always passes; keeps a column in the config without comparing it |
| `file_exact` | file content equality | md5 of local path or `gs://`/`s3://` URI |

Cells that are null in both tables match. A cell that is null in only one table is a mismatch. Combine methods with `any_of` (OR) or `all_of` (AND).

## Output

Under `--outdir`:

- `<prefix>_summary.tsv` — per-column method, `n_rows` (samples in both tables), `n_populated_left`/`n_populated_right`/`n_populated_either` (cells with a value), and `n_differences`
- `<prefix>_differences.tsv` — differing rows after comparisons with both values 
- `<prefix>_differences_raw.tsv` — original values wherever the two tables are not an exact string match, including differences within a threshold (e.g. set reordering, small numeric drift, `NA` vs empty); written only when such differences exist
- `<prefix>_report.html` / `.pdf` — rendered report

Cells empty in both tables pass but are not counted as populated. The HTML report also lists samples that are empty in every compared column of either table in a Warnings section (usually a sample that failed in that run).

## Presets

Presets live in the
[theiagen/public_health_bioinformatics](https://github.com/theiagen/public_health_bioinformatics/tree/main/tests/config/theiavalidate)
repo (not bundled with this package), named `<workflow>_<readtype>`:

`theiaprok_{pe,se,ont,fasta}`, `theiacov_{pe,se,ont,fasta,clearlabs}`,
`theiaeuk_{pe,ont}`, `theiameta_pe`, `theiaviral_{pe,ont,panel}`.

`--preset <name>` downloads `<name>.yaml` from there (cached under
`~/.cache/theiavalidate`), or resolves it from a local `--preset-dir`.

## Development

Example PHB inputs live in `tests/phb/`, and `test_run.sh` runs a TheiaProk comparison against them. 
