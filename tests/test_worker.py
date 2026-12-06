from __future__ import annotations

from pathlib import Path

from src.pipeline import CycleStats
from src.worker import allow_handoff, run_worker_loop


def test_worker_loop_handoff_and_sleep_behavior(tmp_path: Path) -> None:
    output_file = tmp_path / "github_output.txt"
    sleeps: list[float] = []
    now = {"t": 0.0}

    def monotonic() -> float:
        return now["t"]

    def sleep(sec: float) -> None:
        sleeps.append(sec)
        now["t"] += sec

    cycles_run = {"n": 0}

    def one_cycle() -> CycleStats:
        cycles_run["n"] += 1
        now["t"] += 10.0
        return CycleStats(sources_ok=3)

    rc = run_worker_loop(
        cycles=3,
        interval=180,
        max_hours=5.0,
        run_one_cycle=one_cycle,
        save_state=lambda: False,
        sleep_fn=sleep,
        monotonic_fn=monotonic,
        handoff_fn=lambda: allow_handoff(str(output_file)),
    )
    assert rc == 0
    assert cycles_run["n"] == 3
    assert sleeps == [170.0, 170.0, 170.0]
    assert output_file.read_text() == "handoff=true\n"


def test_worker_loop_early_handoff_on_code_change() -> None:
    handed_off = {"flag": False}
    cycles_run = {"n": 0}

    def check_updates() -> bool:
        return cycles_run["n"] == 1

    def one_cycle() -> CycleStats:
        cycles_run["n"] += 1
        return CycleStats(sources_ok=3)

    rc = run_worker_loop(
        cycles=5,
        interval=180,
        max_hours=5.0,
        run_one_cycle=one_cycle,
        save_state=lambda: True,
        check_updates=check_updates,
        sleep_fn=lambda _: None,
        monotonic_fn=lambda: 0.0,
        handoff_fn=lambda: handed_off.__setitem__("flag", True),
    )
    assert rc == 0
    assert cycles_run["n"] == 1
    assert handed_off["flag"] is True


def test_worker_loop_no_handoff_on_checkpoint_failure() -> None:
    handed_off = {"flag": False}

    def fail_save() -> bool:
        raise RuntimeError("non-fast-forward conflict")

    rc = run_worker_loop(
        cycles=5,
        interval=180,
        max_hours=5.0,
        run_one_cycle=lambda: CycleStats(sources_ok=3),
        save_state=fail_save,
        sleep_fn=lambda _: None,
        monotonic_fn=lambda: 0.0,
        handoff_fn=lambda: handed_off.__setitem__("flag", True),
    )
    assert rc == 1
    assert handed_off["flag"] is False
