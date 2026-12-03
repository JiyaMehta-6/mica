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
