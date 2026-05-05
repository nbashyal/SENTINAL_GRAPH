from sentinel_graph.cli import main


def test_cli_fixtures_smoke(capsys):
    exit_code = main(["fixtures", "--dataset", "scifact"])
    output = capsys.readouterr().out

    assert exit_code == 0
    assert '"dataset": "scifact"' in output


def test_cli_simulate_writes_outputs(tmp_path, capsys):
    exit_code = main(
        [
            "simulate",
            "--dataset",
            "pubmedqa",
            "--seed",
            "2",
            "--failure-mode",
            "clean",
            "--output-dir",
            str(tmp_path),
        ]
    )
    output = capsys.readouterr().out

    assert exit_code == 0
    assert '"training_rows": 1' in output
    assert (tmp_path / "episodes.jsonl").exists()
    assert (tmp_path / "training_rows.jsonl").exists()
    assert (tmp_path / "feature_rows.jsonl").exists()
