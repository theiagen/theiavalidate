"""CLI surface: version, config/preset selection, and exit codes."""

import textwrap
from importlib import metadata

from click.testing import CliRunner

from theiavalidate.cli import main


def _write(path, text):
    path.write_text(textwrap.dedent(text).lstrip())


def _tables(tmp_path, right_len="100"):
    left = tmp_path / "left.tsv"
    right = tmp_path / "right.tsv"
    _write(left, "id\tlen\na\t100\n")
    _write(right, f"id\tlen\na\t{right_len}\n")
    return left, right


def _config(tmp_path):
    cfg = tmp_path / "cfg.yaml"
    _write(
        cfg,
        """
        key: id
        columns:
          len:
            type: float
            method: percent_diff
            threshold: 0.01
        """,
    )
    return cfg


class TestVersion:
    def test_version_flag(self):
        result = CliRunner().invoke(main, ["--version"])
        assert result.exit_code == 0
        assert metadata.version("theiavalidate") in result.output


class TestValidateSelection:
    def test_requires_exactly_one_of_config_or_preset(self, tmp_path):
        left, right = _tables(tmp_path)
        result = CliRunner().invoke(main, ["validate", str(left), str(right)])
        assert result.exit_code != 0
        assert "exactly one of --config or --preset" in result.output

    def test_config_and_preset_together_rejected(self, tmp_path):
        left, right = _tables(tmp_path)
        cfg = _config(tmp_path)
        result = CliRunner().invoke(
            main,
            ["validate", str(left), str(right), "--config", str(cfg), "--preset", "x"],
        )
        assert result.exit_code != 0
        assert "exactly one of --config or --preset" in result.output

    def test_preset_dir_without_preset_rejected(self, tmp_path):
        left, right = _tables(tmp_path)
        cfg = _config(tmp_path)
        (tmp_path / "presets").mkdir()
        result = CliRunner().invoke(
            main,
            ["validate", str(left), str(right), "--config", str(cfg),
             "--preset-dir", str(tmp_path / "presets")],
        )
        assert result.exit_code != 0
        assert "--preset-dir/--refresh only apply with --preset" in result.output


class TestPresetDir:
    """--preset resolved against a local directory (no network)."""

    def test_runs_with_local_preset_dir(self, tmp_path):
        left, right = _tables(tmp_path)
        preset_dir = tmp_path / "presets"
        preset_dir.mkdir()
        _write(
            preset_dir / "theiaprok_pe.yaml",
            """
            key: id
            columns:
              len:
                type: float
                method: percent_diff
                threshold: 0.01
            """,
        )
        result = CliRunner().invoke(
            main,
            ["validate", str(left), str(right), "--preset", "theiaprok_pe",
             "--preset-dir", str(preset_dir), "--outdir", str(tmp_path), "--no-html"],
        )
        assert result.exit_code == 0
        assert "PASSED" in result.output

    def test_unknown_preset_in_dir_errors(self, tmp_path):
        left, right = _tables(tmp_path)
        preset_dir = tmp_path / "presets"
        preset_dir.mkdir()
        result = CliRunner().invoke(
            main,
            ["validate", str(left), str(right), "--preset", "missing",
             "--preset-dir", str(preset_dir)],
        )
        assert result.exit_code != 0
        assert "not found" in result.output


class TestValidateExitCodes:
    def test_passing_run_exits_zero(self, tmp_path):
        left, right = _tables(tmp_path, right_len="100")
        cfg = _config(tmp_path)
        result = CliRunner().invoke(
            main,
            ["validate", str(left), str(right), "--config", str(cfg),
             "--outdir", str(tmp_path), "--no-html"],
        )
        assert result.exit_code == 0
        assert "PASSED" in result.output

    def test_differences_exit_nonzero(self, tmp_path):
        left, right = _tables(tmp_path, right_len="500")
        cfg = _config(tmp_path)
        result = CliRunner().invoke(
            main,
            ["validate", str(left), str(right), "--config", str(cfg),
             "--outdir", str(tmp_path), "--no-html"],
        )
        assert result.exit_code == 1
        assert "DIFFERENCES FOUND" in result.output

    def test_writes_summary_output(self, tmp_path):
        left, right = _tables(tmp_path)
        cfg = _config(tmp_path)
        CliRunner().invoke(
            main,
            ["validate", str(left), str(right), "--config", str(cfg),
             "--outdir", str(tmp_path), "--prefix", "run", "--no-html"],
        )
        assert (tmp_path / "run_summary.tsv").exists()

    def test_title_in_html_report(self, tmp_path):
        left, right = _tables(tmp_path)
        cfg = _config(tmp_path)
        CliRunner().invoke(
            main,
            ["validate", str(left), str(right), "--config", str(cfg),
             "--outdir", str(tmp_path), "--prefix", "run",
             "--title", "TheiaProk <PE> v4.1.0 vs v4.2.0"],
        )
        report = (tmp_path / "run_report.html").read_text()
        assert "<h1>TheiaProk &lt;PE&gt; v4.1.0 vs v4.2.0</h1>" in report
        assert f"<p class='tables'>{left.name} vs {right.name}</p>" in report


class TestLabels:
    def test_labels_in_html_report(self, tmp_path):
        left, right = _tables(tmp_path, right_len="200")
        cfg = _config(tmp_path)
        CliRunner().invoke(
            main,
            ["validate", str(left), str(right), "--config", str(cfg),
             "--outdir", str(tmp_path), "--prefix", "run",
             "--label1", "v1", "--label2", "v2"],
        )
        report = (tmp_path / "run_report.html").read_text()
        assert "Shown below as <code>v1</code> and <code>v2</code>." in report
        assert "<th>v1</th><th>v2</th>" in report
        diffs = (tmp_path / "run_differences.tsv").read_text()
        assert "\tv1\tv2" in diffs

    def test_same_labels_rejected(self, tmp_path):
        left, right = _tables(tmp_path)
        cfg = _config(tmp_path)
        res = CliRunner().invoke(
            main,
            ["validate", str(left), str(right), "--config", str(cfg),
             "--outdir", str(tmp_path), "--label1", "v", "--label2", "v"],
        )
        assert res.exit_code != 0
        assert "different labels" in res.output
