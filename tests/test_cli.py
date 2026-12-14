from __future__ import annotations

from mica.cli import main


def test_cli_list(capsys) -> None:
    assert main(["list"]) == 0
    output = capsys.readouterr().out
    assert "MICA" in output
    assert "quantization" in output
    assert "model-architecture" in output


def test_cli_list_json(capsys) -> None:
    assert main(["list", "--json"]) == 0
    output = capsys.readouterr().out
    assert '"slug": "model-architecture"' in output
    assert output.count('"number"') == 20


def test_cli_info_unknown_domain(capsys) -> None:
    assert main(["info", "not-a-domain"]) == 2
    assert "unknown domain" in capsys.readouterr().err


def test_cli_info_known_domain(capsys) -> None:
    assert main(["info", "03"]) == 0
    output = capsys.readouterr().out
    assert "Quantization" in output
    assert "03-quantization" in output


def test_cli_verify_checks_committed_results(capsys) -> None:
    assert main(["verify"]) == 0
    output = capsys.readouterr().out
    assert "verified" in output
    assert "with committed results" in output
    assert "complete and self-consistent" in output


def test_cli_benchmark_aggregates_results(capsys) -> None:
    assert main(["benchmark"]) == 0
    output = capsys.readouterr().out
    assert "quantization" in output
    assert "experiments with results" in output
    assert "desktop" in output


def test_cli_benchmark_json_is_machine_readable(capsys) -> None:
    import json

    assert main(["benchmark", "--json"]) == 0
    document = json.loads(capsys.readouterr().out)
    assert len(document["experiments"]) >= 70
    assert set(document["counts_by_kind"]) <= {
        "desktop",
        "simulated-hardware",
        "hardware",
        "unknown",
    }
    assert all(row["run_id"] for row in document["experiments"])


def test_cli_benchmark_unknown_domain(capsys) -> None:
    assert main(["benchmark", "--domain", "not-a-domain"]) == 2
    assert "unknown domain" in capsys.readouterr().err


def test_cli_run_accepts_domain_before_options(capsys) -> None:
    # Regression: argparse.REMAINDER used to swallow --experiment when the
    # domain was written first, which is the order every README documents.
    assert main(["run", "model-compression", "--experiment", "not-a-real-experiment"]) == 2
    assert "no experiment matching" in capsys.readouterr().err


def test_cli_run_accepts_domain_after_options(capsys) -> None:
    assert main(["run", "--experiment", "not-a-real-experiment", "model-compression"]) == 2
    assert "no experiment matching" in capsys.readouterr().err
