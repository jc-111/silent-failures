import json
import sys
from pathlib import Path

import pytest

from sfrd import ci_gate
from sfrd import release_gate as rg

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples/ci_gate"
SYN = ROOT / "examples/release_gate/synthetic"
WF = ROOT / ".github/workflows"
sys.path.insert(0, str(ROOT / "scripts"))
import make_ci_gate_examples  # noqa: E402

GHA_VARS = ("GITHUB_ACTIONS", "GITHUB_STEP_SUMMARY", "GITHUB_OUTPUT", "GITHUB_SHA", "GITHUB_RUN_ID",
            "GITHUB_SERVER_URL", "GITHUB_REPOSITORY", "GITHUB_REF", "GITHUB_WORKFLOW")


@pytest.fixture(autouse=True)
def no_github_env(monkeypatch):
    for v in GHA_VARS:
        monkeypatch.delenv(v, raising=False)


def args_for(candidate, out, ex=EX, canaries=True):
    a = ["--current", str(ex / "current.trec"), "--candidate", str(ex / candidate),
         "--qrels", str(ex / "qrels.txt"), "--out-dir", str(out)]
    return a + (["--canaries", str(ex / "canaries.txt")] if canaries else [])


def test_rule_is_still_the_frozen_one():
    assert rg.FROZEN == {"delta": 0.02, "k": 10}


def test_safe_update_passes_and_writes_reports(tmp_path):
    assert ci_gate.main(args_for("candidate_safe.trec", tmp_path) + ["--label", "safe"]) == 0
    report = json.loads((tmp_path / "gate_report.json").read_text())
    assert report["decision"] == "PASS" and report["label"] == "safe"
    assert set(report["inputs"]) == {"current", "candidate", "qrels", "canaries"}
    assert all(len(v["sha256"]) == 64 for v in report["inputs"].values())
    md = (tmp_path / "gate_report.md").read_text()
    assert "Retrieval quality gate: **PASS** (safe)" in md and "INCONCLUSIVE" in md
    assert "Retrieval release gate (prototype)" in (tmp_path / "gate_report.txt").read_text()


def test_degraded_update_blocks(tmp_path):
    assert ci_gate.main(args_for("candidate_degraded.trec", tmp_path)) == 1
    report = json.loads((tmp_path / "gate_report.json").read_text())
    assert report["decision"] == "BLOCK" and report["mean_delta"] <= -0.02
    assert "**BLOCK**" in (tmp_path / "gate_report.md").read_text()


@pytest.mark.parametrize("ex,candidate,canaries", [
    (EX, "candidate_safe.trec", True), (EX, "candidate_degraded.trec", True),
    (SYN, "candidate_regressed.trec", False), (SYN, "candidate_rescaled.trec", False)])
def test_wrapper_matches_release_gate_cli(tmp_path, ex, candidate, canaries):
    """The CI wrapper must return exactly the decision and exit code of the evaluated CLI."""
    a = args_for(candidate, tmp_path / "ci", ex, canaries)
    cli_args = [x for x in a if x not in ("--out-dir", str(tmp_path / "ci"))] + ["--json", str(tmp_path / "cli.json")]
    assert ci_gate.main(a) == rg.main(cli_args)
    ci, cli = json.loads((tmp_path / "ci/gate_report.json").read_text()), json.loads((tmp_path / "cli.json").read_text())
    for key in ("decision", "rule", "mean_delta", "n_canaries", "counts", "per_query", "review_advisory"):
        assert ci[key] == cli[key], key


def test_invalid_input_exits_2_with_error_report(tmp_path, capsys):
    bad = tmp_path / "missing.trec"
    bad.write_text("c001 Q0 d1 1 1.0 x\n")  # lacks every other canary
    a = ["--current", str(EX / "current.trec"), "--candidate", str(bad), "--qrels", str(EX / "qrels.txt"),
         "--canaries", str(EX / "canaries.txt"), "--out-dir", str(tmp_path / "out")]
    assert ci_gate.main(a) == 2
    assert "**ERROR**" in (tmp_path / "out/gate_report.md").read_text()
    assert "fails closed" in capsys.readouterr().err


def test_config_cannot_loosen_threshold(tmp_path):
    cfg = tmp_path / "c.json"
    cfg.write_text('{"delta": 0.5}')
    assert ci_gate.main(args_for("candidate_degraded.trec", tmp_path / "o") + ["--config", str(cfg)]) == 2


def test_github_actions_integration(tmp_path, monkeypatch, capsys):
    summary, output = tmp_path / "summary.md", tmp_path / "output.txt"
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("GITHUB_SHA", "abc123")
    monkeypatch.setenv("GITHUB_SERVER_URL", "https://github.example")
    monkeypatch.setenv("GITHUB_REPOSITORY", "org/repo")
    monkeypatch.setenv("GITHUB_RUN_ID", "42")
    assert ci_gate.main(args_for("candidate_degraded.trec", tmp_path / "out")) == 1
    assert "::error title=Retrieval quality gate: BLOCK" in capsys.readouterr().out
    assert "**BLOCK**" in summary.read_text()
    assert "decision=BLOCK" in output.read_text().splitlines()
    ci = json.loads((tmp_path / "out/gate_report.json").read_text())["ci"]
    assert ci["github_sha"] == "abc123" and ci["run_url"] == "https://github.example/org/repo/actions/runs/42"


def test_advisory_becomes_warning_annotation(tmp_path, monkeypatch, capsys):
    ids = [f"q{i}" for i in range(10)]
    (tmp_path / "qrels.txt").write_text("".join(f"{q} 0 rel 1\n" for q in ids))
    (tmp_path / "current.trec").write_text("".join(f"{q} Q0 rel 1 2 c\n{q} Q0 x 2 1 c\n" for q in ids))
    (tmp_path / "cand.trec").write_text("".join(
        f"{q} Q0 rel 1 {1 if q == 'q0' else 2} c\n{q} Q0 x 2 {2 if q == 'q0' else 1} c\n" for q in ids))
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    code = ci_gate.main(args_for("cand.trec", tmp_path / "out", tmp_path, canaries=False))
    out = capsys.readouterr().out
    assert code == 1 and "::warning title=Retrieval quality gate advisory" in out
    assert "**Advisory:**" in (tmp_path / "out/gate_report.md").read_text()


def test_committed_examples_match_generator():
    assert make_ci_gate_examples.main(["--check", "--out", str(EX)]) == 0


def test_examples_are_far_from_threshold(tmp_path):
    safe, degraded = make_ci_gate_examples.check_margins(make_ci_gate_examples.render(), tmp_path)
    assert abs(safe) < 0.01 and degraded < -0.08


def write_inputs(path, **spec):
    path.write_text(json.dumps(spec))
    return path


def test_inputs_file_supplies_artifacts(tmp_path):
    spec = write_inputs(tmp_path / "in.json", current_run=str(EX / "current.trec"),
                        candidate_run=str(EX / "candidate_degraded.trec"), qrels=str(EX / "qrels.txt"),
                        canaries=str(EX / "canaries.txt"), label="from file")
    assert ci_gate.main(["--inputs", str(spec), "--out-dir", str(tmp_path / "o")]) == 1
    report = json.loads((tmp_path / "o/gate_report.json").read_text())
    assert report["label"] == "from file" and report["inputs"]["candidate"]["path"].endswith("candidate_degraded.trec")


def test_flags_override_inputs_file(tmp_path):
    spec = write_inputs(tmp_path / "in.json", current_run=str(EX / "current.trec"),
                        candidate_run=str(EX / "candidate_degraded.trec"), qrels=str(EX / "qrels.txt"))
    out = tmp_path / "o"
    assert ci_gate.main(["--inputs", str(spec), "--candidate", str(EX / "candidate_safe.trec"), "--label", "flag",
                         "--out-dir", str(out)]) == 0
    assert json.loads((out / "gate_report.json").read_text())["label"] == "flag"


@pytest.mark.parametrize("spec", [{"current_run": "a"}, {"candidate": "x"}, {"current_run": 1}, [1]])
def test_bad_or_incomplete_inputs_exit_2(tmp_path, spec, capsys):
    f = tmp_path / "in.json"
    f.write_text(json.dumps(spec))
    assert ci_gate.main(["--inputs", str(f), "--out-dir", str(tmp_path / "o")]) == 2
    assert "ci_gate: error:" in capsys.readouterr().err


def test_no_inputs_at_all_exits_2(tmp_path):
    assert ci_gate.main(["--out-dir", str(tmp_path / "o")]) == 2


def test_committed_inputs_file_points_at_demo_and_passes(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)  # paths in the inputs file are relative to the repository root, as in CI
    assert ci_gate.main(["--inputs", ".github/retrieval-gate-inputs.json", "--out-dir", str(tmp_path / "o")]) == 0


def test_workflows_keep_blocking_and_self_test_separate():
    gate = (WF / "retrieval-quality-gate.yml").read_text()
    selftest = (WF / "gate-self-test.yml").read_text()
    caller = (WF / "retrieval-gate-example-caller.yml").read_text()
    assert 'python -m sfrd.ci_gate "${args[@]}"' in gate
    assert "--inputs .github/retrieval-gate-inputs.json" in gate and "workflow_call:" in gate
    # the blocking job must not swallow the gate's exit code
    for text in (gate, caller):
        for forbidden in ("continue-on-error", "|| true", "set +e"):
            assert forbidden not in text, forbidden
    assert "candidate_degraded" not in gate and "candidate_degraded" not in caller
    assert "uses: ./.github/workflows/retrieval-quality-gate.yml" in caller and "runs_artifact:" in caller
    # the self-test asserts the intentional BLOCK instead of failing on it
    assert "expected_exit: 1" in selftest and 'test "$code" -eq "${{ matrix.expected_exit }}"' in selftest
