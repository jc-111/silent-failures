from sfrd.outputs import latest, output_path


def test_existing_files_are_not_overwritten(tmp_path, monkeypatch):
    monkeypatch.delenv("SFRD_OVERWRITE_FROZEN", raising=False)
    frozen = tmp_path / "results.json"
    assert output_path(frozen) == frozen  # new file: written in place
    frozen.write_text("frozen")
    alt = output_path(frozen)
    assert alt == tmp_path / "reruns" / "results.json" and alt.parent.is_dir()
    assert latest(frozen) == frozen
    alt.write_text("rerun")
    assert latest(frozen) == alt and frozen.read_text() == "frozen"


def test_explicit_overwrite(tmp_path, monkeypatch):
    frozen = tmp_path / "results.json"
    frozen.write_text("frozen")
    monkeypatch.setenv("SFRD_OVERWRITE_FROZEN", "1")
    assert output_path(frozen) == frozen
