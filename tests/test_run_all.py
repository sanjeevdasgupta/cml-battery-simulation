import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_all.py"


def _run_all() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_all", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_all"] = module
    spec.loader.exec_module(module)
    return module


def _scripts(steps: list) -> list[str]:  # type: ignore[type-arg]
    return [Path(step.command[1]).stem for step in steps]


def test_quick_run_writes_apart_and_skips_the_paper() -> None:
    module = _run_all()
    args = module.parse_arguments(["--quick"])
    assert args.out.name == "quick"
    steps = module.plan(args)
    scripts = _scripts(steps)
    assert scripts.count("run_montecarlo") == 8
    assert "download_data" not in scripts
    assert all(step.command[0] != "quarto" for step in steps)
    assert all(
        "--replications" not in step.command
        or step.command[step.command.index("--replications") + 1] in "23"
        for step in steps
    )


def test_outputs_alone_rebuild_the_paper() -> None:
    module = _run_all()
    args = module.parse_arguments(["--stages", "outputs"])
    steps = module.plan(args)
    assert _scripts(steps)[:2] == [
        "summarise_results",
        "write_supplementary_tables",
    ]
    assert [step.command[:2] for step in steps[-2:]] == [
        ("quarto", "render")
    ] * 2


def test_some_estimators_leave_out_group_effects() -> None:
    module = _run_all()
    args = module.parse_arguments(
        ["--stages", "simulate", "--estimators", "bid_based"]
    )
    assert set(_scripts(module.plan(args))) == {"run_montecarlo"}


def test_outputs_need_every_scenario() -> None:
    module = _run_all()
    with pytest.raises(SystemExit):
        module.parse_arguments(["--scenarios", "S0"])
