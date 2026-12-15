"""Tests for the Linux tray surface in linux_tray.py.

The session gate reads real session records through ``scan_sessions`` in a
temporary Claude directory: a live record carries this test process's pid and
its ``/proc`` start ticks. Tests where an auto-switch engine runs use a real
``ClaudeAccountSwitcher`` and the real engine; the others use a subclass of the
TUI tests' ``FakeSwitcher``. ``systemctl`` and program launches are faked; no test
reaches a real unit or opens a window.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("dbus_fast")
if sys.platform != "linux":
    pytest.skip("the tray reads Linux /proc start ticks", allow_module_level=True)

from claude_swap import launch_agent, linux_service, linux_tray, menubar  # noqa: E402
from claude_swap.autoswitch import (  # noqa: E402
    AutoSwitchEngine,
    ErrorEvent,
    QuarantineEvent,
    SwitchEvent,
)
from claude_swap.exceptions import ClaudeSwitchError, CredentialReadError  # noqa: E402
from claude_swap.linux_tray import (  # noqa: E402
    ICON_ATTENTION,
    ICON_IDLE,
    ICON_RUNNING,
    Action,
    TrayController,
    TrayView,
    engine_wanted,
    render_menu,
    sessions_open,
    tray_icon,
    tray_label,
)
from claude_swap.menubar import MenuBarSettings, _adapt_snapshot, menu_note  # noqa: E402
from claude_swap.models import AccountsSnapshot  # noqa: E402
from claude_swap.process_detection import process_start_ticks  # noqa: E402
from claude_swap.settings import load_settings  # noqa: E402
from claude_swap.sni import MenuNode  # noqa: E402
from claude_swap.switcher import (  # noqa: E402
    USAGE_RELOGIN_REQUIRED,
    ClaudeAccountSwitcher,
    sentinel_note,
)
from tests.test_sni import until  # noqa: E402
from tests.test_tui import FakeSwitcher, make_account, make_entry  # noqa: E402

STOPPED = "Auto-switch stopped"


# --- fixtures and helpers ------------------------------------------------------


@pytest.fixture(autouse=True)
def fake_systemctl(monkeypatch):
    """The tray's two systemd calls, recorded; the real ``systemctl`` never runs."""
    calls: list = []
    state = {"enabled": False}

    def enabled() -> bool:
        calls.append("is-enabled")
        return state["enabled"]

    def set_enabled(value: bool) -> None:
        calls.append(("set", value))
        state["enabled"] = value

    monkeypatch.setattr(linux_service, "start_at_login_enabled", enabled)
    monkeypatch.setattr(linux_service, "set_start_at_login", set_enabled)
    return calls


@pytest.fixture(autouse=True)
def fast_ticks(monkeypatch):
    """``serve`` ticks every 0.05 s; a test that needs another tick sets its own."""
    monkeypatch.setattr(linux_tray, "TICK_S", 0.05)


class TraySwitcher(FakeSwitcher):
    """``FakeSwitcher`` plus the three switcher members the tray reads.

    ``switch_to`` records its ``json_output`` and returns the JSON-mode fields the
    tray reads, set from ``switched``, ``message`` and ``warnings``.
    """

    def __init__(self, accounts, backup_dir: Path):
        super().__init__(accounts, backup_dir)
        self._logger = logging.getLogger("claude-swap")
        self.config_path = backup_dir / ".claude.json"
        self.json_output: bool | None = None
        self.switched = True
        self.message = ""
        self.warnings: list[str] = []

    def switch_to(self, identifier, json_output=False, force=False):
        self.json_output = json_output
        super().switch_to(identifier, json_output=json_output, force=force)
        return {"switched": self.switched, "message": self.message, "warnings": self.warnings}

    def _get_claude_config_path(self) -> Path:
        return self.config_path

    def _get_current_account(self):
        acc = next((a for a in self._accounts if a.number == self.active), None)
        return (acc.email, acc.org_uuid) if acc else None


def two_accounts(active: str = "2"):
    return [
        make_account(1, active=active == "1", entry=make_entry(30.0, 20.0)),
        make_account(2, active=active == "2", entry=make_entry(47.0, 12.0), alias="work"),
    ]


@pytest.fixture
def notes():
    return []


@pytest.fixture
def claude_dir(tmp_path):
    path = tmp_path / "claude"
    path.mkdir()
    return path


@pytest.fixture
def controllers(notes, claude_dir):
    """Builds controllers; every engine they started is stopped and joined at teardown."""
    made: list[TrayController] = []

    def make(switcher, **kwargs) -> TrayController:
        controller = TrayController(
            switcher,
            settings_path=switcher.backup_dir / "menubar_settings.json",
            log_path=switcher.backup_dir / "claude-swap.log",
            notify=lambda summary, body: notes.append((summary, body)),
            claude_dir=kwargs.pop("claude_dir", claude_dir),
            **kwargs,
        )
        made.append(controller)
        return controller

    yield make
    for controller in made:
        controller._stop_engine()
        for thread in controller._engine_threads:
            thread.join(timeout=15)


@pytest.fixture
def fake_switcher(tmp_path):
    backup = tmp_path / "backup"
    backup.mkdir()
    return TraySwitcher(two_accounts(), backup)


@pytest.fixture
def real_switcher(temp_home, mock_claude_config):
    """A real switcher with two slots, seeded as tests/test_tui.py does."""
    switcher = ClaudeAccountSwitcher()
    switcher._setup_directories()
    switcher._init_sequence_file()
    data = switcher._get_sequence_data()
    data["sequence"] = [1, 2]
    data["accounts"] = {
        "1": {"email": "test@example.com", "uuid": "test-uuid-1234"},
        "2": {"email": "other@example.com", "uuid": "uuid-2"},
    }
    switcher._write_json(switcher.sequence_file, data)
    return switcher


def write_record(claude_dir: Path, pid: int, **fields) -> Path:
    sessions = claude_dir / "sessions"
    sessions.mkdir(exist_ok=True)
    data = {
        "pid": pid,
        "sessionId": f"session-{pid}",
        "cwd": "/home/user/project",
        "startedAt": int(time.time() * 1000),
        "kind": "interactive",
        "entrypoint": "cli",
        **fields,
    }
    path = sessions / f"{pid}.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def write_live_record(claude_dir: Path) -> Path:
    return write_record(claude_dir, os.getpid(), procStart=process_start_ticks(os.getpid()))


def dead_pid() -> int:
    child = subprocess.Popen(["true"])
    child.wait()
    return child.pid


def enable_auto(switcher, on: bool = True) -> None:
    path = switcher.backup_dir / "menubar_settings.json"
    settings = MenuBarSettings.load(path)
    settings.auto_switch_enabled = on
    settings.save(path)


def health(view: TrayView, now: float):
    return render_menu(view, now)[0]


def find(nodes, label):
    for node in nodes:
        if node.label == label:
            return node
    raise AssertionError(f"no row labeled {label!r} in {[n.label for n in nodes]}")


def walk(nodes):
    for node in nodes:
        yield node
        yield from walk(node.children)


def snapshot_of(accounts) -> dict:
    return _adapt_snapshot(
        AccountsSnapshot(active_number=None, accounts=tuple(accounts), taken_at=time.time())
    )


def view_of(
    accounts=(),
    *,
    sessions: bool = True,
    auto: bool = False,
    engine: bool = False,
    threshold: int = 90,
    history=(),
    title_pct: str = "both",
) -> TrayView:
    return TrayView(
        snapshot=snapshot_of(accounts),
        settings=MenuBarSettings(auto_switch_enabled=auto, title_pct=title_pct),
        sessions_open=sessions,
        engine_running=engine,
        threshold=threshold,
        history=tuple(history),
        start_at_login=False,
    )


def stopped_notes(notes) -> list:
    return [n for n in notes if n[0] == STOPPED]


class FakeEngine:
    """Stands in for AutoSwitchEngine: runs until it is stopped.

    ``on_event`` is the callback the tray gave it, for a test to send events.
    """

    def __init__(self, on_event):
        self.on_event = on_event
        self.stopped = threading.Event()

    def run_loop(self):
        self.stopped.wait()

    def stop(self):
        self.stopped.set()


@pytest.fixture
def engines():
    """An engine factory for TrayController; `engines.made` lists every engine built."""
    made: list[FakeEngine] = []

    def factory(on_event):
        made.append(FakeEngine(on_event))
        return made[-1]

    factory.made = made
    return factory


# --- T20 ---


def test_t20_engine_runs_only_when_enabled_and_a_session_is_open():
    assert engine_wanted(True, True) is True
    assert engine_wanted(True, False) is False
    assert engine_wanted(False, True) is False
    assert engine_wanted(False, False) is False


# --- T21 / T22 ---


@pytest.mark.asyncio
async def test_t21_a_session_opening_starts_the_engine(real_switcher, controllers, claude_dir):
    enable_auto(real_switcher)
    controller = controllers(real_switcher)

    await controller.check_sessions()
    assert controller.view().engine_running is False
    assert health(controller.view(), time.time()).label.startswith(
        "Auto-switch idle, no Claude session open"
    )

    write_live_record(claude_dir)
    await controller.check_sessions()
    assert controller._engine_threads[-1].is_alive()
    assert health(controller.view(), time.time()).label.startswith("Auto-switch running")


@pytest.mark.asyncio
async def test_t21_auto_switch_off_starts_no_engine_with_a_session_open(
    real_switcher, controllers, claude_dir
):
    controller = controllers(real_switcher)
    write_live_record(claude_dir)

    await controller.check_sessions()

    assert controller.sessions_open is True
    assert controller.view().engine_running is False
    assert controller._engine_threads == []


@pytest.mark.asyncio
async def test_t22_the_last_session_closing_stops_the_engine_quietly(
    real_switcher, controllers, claude_dir, notes
):
    enable_auto(real_switcher)
    controller = controllers(real_switcher)
    record = write_live_record(claude_dir)
    await controller.check_sessions()
    thread = controller._engine_threads[-1]
    assert thread.is_alive()

    record.unlink()
    await controller.check_sessions()

    thread.join(timeout=5)
    assert not thread.is_alive()
    assert controller.view().engine_running is False
    controller.drain_engine_events()
    assert stopped_notes(notes) == []


@pytest.mark.asyncio
async def test_t21_the_first_session_opening_is_logged_once(
    fake_switcher, controllers, claude_dir, caplog
):
    controller = controllers(fake_switcher)
    write_live_record(claude_dir)

    with caplog.at_level(logging.INFO, logger="claude-swap"):
        await controller.check_sessions()
        await controller.check_sessions()

    assert caplog.text.count("Claude Code session(s) open") == 1


# --- T23 / T24 ---


def test_t23_a_live_record_is_open(claude_dir):
    write_live_record(claude_dir)
    assert sessions_open(claude_dir) is True


def test_t23_a_dead_pid_is_not_open(claude_dir):
    write_record(claude_dir, dead_pid())
    assert sessions_open(claude_dir) is False


def test_t23_a_recycled_pid_is_not_open(claude_dir):
    write_record(claude_dir, os.getpid(), procStart="1")
    assert sessions_open(claude_dir) is False


def test_t23_a_record_that_cannot_be_read_counts_as_open(claude_dir):
    (claude_dir / "sessions").mkdir()
    (claude_dir / "sessions" / "123.json").write_text("not json", encoding="utf-8")
    assert sessions_open(claude_dir) is True


def test_t23_a_sessions_folder_that_cannot_be_listed_counts_as_open(claude_dir):
    (claude_dir / "sessions").write_text("a file, not a folder", encoding="utf-8")
    assert sessions_open(claude_dir) is True


def test_t24_no_sessions_folder_is_closed(claude_dir):
    assert not (claude_dir / "sessions").exists()
    assert sessions_open(claude_dir) is False


# --- T25 ---


@pytest.mark.asyncio
async def test_t25_an_engine_that_dies_while_wanted_shows_attention_until_restarted(
    real_switcher, controllers, claude_dir, notes, monkeypatch
):
    real_run_loop = AutoSwitchEngine.run_loop

    def boom(self):
        raise RuntimeError("boom")

    monkeypatch.setattr(AutoSwitchEngine, "run_loop", boom)
    enable_auto(real_switcher)
    controller = controllers(real_switcher)
    write_live_record(claude_dir)
    await controller.check_sessions()
    controller._engine_threads[-1].join(timeout=5)
    controller.drain_engine_events()

    stopped = stopped_notes(notes)
    assert len(stopped) == 1
    assert "RuntimeError: boom" in stopped[0][1]
    now = time.time()
    row = health(controller.view(), now)
    assert row.label.startswith("⚠ Auto-switch stopped")
    assert row.action == Action("restart_engine")
    assert tray_icon(controller.view(), now) == ICON_ATTENTION

    threads = len(controller._engine_threads)
    await controller.check_sessions()
    assert len(controller._engine_threads) == threads
    assert controller.view().engine_running is False

    monkeypatch.setattr(AutoSwitchEngine, "run_loop", real_run_loop)
    await controller.handle(Action("restart_engine"))
    assert controller._engine_threads[-1].is_alive()
    assert controller.view().engine_running is True
    assert controller._engine_failure is None


@pytest.mark.asyncio
async def test_t25_an_engine_that_fails_to_start_is_a_notification(
    fake_switcher, controllers, claude_dir, notes
):
    def broken(_on_event):
        raise RuntimeError("no engine")

    enable_auto(fake_switcher)
    controller = controllers(fake_switcher, engine_factory=broken)
    write_live_record(claude_dir)

    await controller.check_sessions()

    assert notes == [("Auto-switch failed to start", "no engine")]
    assert controller.view().engine_running is False


async def running_engine(switcher, controllers, claude_dir, engines) -> TrayController:
    """A controller hosting a fake engine, with a session open."""
    enable_auto(switcher)
    controller = controllers(switcher, engine_factory=engines)
    write_live_record(claude_dir)
    await controller.check_sessions()
    assert len(engines.made) == 1
    return controller


@pytest.mark.asyncio
async def test_t25_an_auto_switch_is_a_notification_and_asks_for_a_refresh(
    fake_switcher, controllers, claude_dir, engines, notes
):
    controller = await running_engine(fake_switcher, controllers, claude_dir, engines)
    event = SwitchEvent(
        trigger="proactive",
        from_ref={"number": "2"},
        to_ref={"number": "1", "email": "user1@example.com"},
    )
    assert controller.refresh_wanted is False

    engines.made[-1].on_event(event)
    controller.drain_engine_events()

    assert notes == [("Auto-switched account", event.human())]
    assert controller.refresh_wanted is True


@pytest.mark.asyncio
async def test_t25_an_engine_error_is_a_notification(
    fake_switcher, controllers, claude_dir, engines, notes
):
    controller = await running_engine(fake_switcher, controllers, claude_dir, engines)
    event = ErrorEvent(message="usage endpoint unreachable")

    engines.made[-1].on_event(event)
    controller.drain_engine_events()

    assert notes == [("Auto-switch error", event.human())]


@pytest.mark.asyncio
async def test_t25_a_quarantine_is_a_notification(
    fake_switcher, controllers, claude_dir, engines, notes
):
    controller = await running_engine(fake_switcher, controllers, claude_dir, engines)
    event = QuarantineEvent(number="1", email="user1@example.com", reason="invalid-grant")

    engines.made[-1].on_event(event)
    controller.drain_engine_events()

    assert notes == [("Account quarantined", event.human())]


# --- T26 / T27 ---


def _work(entry=None):
    return make_account(2, active=True, alias="work", entry=entry or make_entry(47.0, 12.0))


def test_t26_label_and_icon_with_a_session_open():
    view = view_of([_work()], sessions=True)
    now = time.time()
    assert tray_label(view, now) == "work · 47% · 12%"
    assert tray_icon(view, now) == ICON_RUNNING


def test_t26_label_and_icon_with_no_session_open():
    view = view_of([_work()], sessions=False)
    now = time.time()
    assert tray_label(view, now) == "idle · work · 47% · 12%"
    assert tray_icon(view, now) == ICON_IDLE


def test_t26_label_with_no_active_account():
    now = time.time()
    assert tray_label(view_of([], sessions=False), now) == "idle"
    assert tray_label(view_of([], sessions=True), now) == ""


def test_t26_label_for_a_sentinel_usage_has_no_percent():
    entry = make_entry(sentinel=USAGE_RELOGIN_REQUIRED)
    view = view_of([_work(entry)], sessions=True)
    assert tray_label(view, time.time()) == "work"


def test_t26_attention_icon_with_a_session_open_and_idle_with_none():
    # health_label (S6) checks idle before the engine state, so a recorded
    # failure shows attention only while a session is open; reconcile clears
    # the failure when the last session closes.
    now = time.time()
    failed = view_of([_work()], sessions=True, auto=True, engine=False)
    assert tray_icon(failed, now) == ICON_ATTENTION
    idle = view_of([_work()], sessions=False, auto=True, engine=False)
    assert tray_icon(idle, now) == ICON_IDLE


def test_t27_idle_health_row():
    entry = make_entry(47.0, 12.0, age_s=90)
    now = time.time()
    row = health(view_of([_work(entry)], sessions=False, auto=True), now)
    assert row.label == "Auto-switch idle, no Claude session open · usage read 1m ago"
    assert row.action is None
    off = health(view_of([_work(entry)], sessions=False, auto=False), now)
    assert off.label.startswith("Auto-switch off · ")


# --- T28 ---


def test_t28_menu_shape_matches_the_mac_menu_without_dialog_items():
    view = view_of(two_accounts("2"), sessions=True, auto=True, engine=True, threshold=90)
    now = time.time()
    nodes = render_menu(view, now)

    account_labels = [
        menubar.format_account_label(
            num, email, display, now, alias=alias, disabled=disabled,
            fetched_at=fetched_at, login_expires_at=expires, quarantined=quarantined,
        )
        for (
            num, email, _active, display, _last_good, alias, disabled, fetched_at,
            expires, quarantined,
        ) in view.snapshot["accounts"]
    ]
    labels = [node.label for node in nodes]
    assert labels[0].startswith("Auto-switch running")
    assert labels[1:] == [
        "",
        *account_labels,
        "",
        "Rotate to next",
        "Switch to best",
        "Next available",
        "",
        "Add account",
        "Disable / enable account",
        "Refresh current credentials",
        "Switch history",
        "",
        "Settings",
        "Refresh now",
        "Quit",
    ]
    assert [node.separator for node in nodes].count(True) == 4
    assert account_labels[0].startswith("1  user1@example.com")
    assert account_labels[1].startswith("2  work  (user2@example.com)")
    assert [(n.label, n.action) for n in nodes[5:8]] == [
        ("Rotate to next", Action("switch", None)),
        ("Switch to best", Action("switch", "best")),
        ("Next available", Action("switch", "next-available")),
    ]
    assert find(nodes, "Refresh current credentials").action == Action("refresh_creds")

    first, second = nodes[2], nodes[3]
    assert (first.action, first.checked) == (Action("switch_to", "1"), False)
    assert (second.action, second.checked) == (Action("switch_to", "2"), True)

    add = find(nodes, "Add account")
    assert [(c.label, c.action) for c in add.children] == [
        ("Sign in to another account…", Action("add_signin")),
        ("From current login", Action("add_login")),
    ]
    disable = find(nodes, "Disable / enable account")
    assert [(c.label, c.action, c.checked) for c in disable.children] == [
        ("1  user1@example.com", Action("set_disabled", "1"), False),
        ("2  work  (user2@example.com)", Action("set_disabled", "2"), False),
    ]
    history = find(nodes, "Switch history")
    assert history.children[-1].label == "Open full log…"
    assert history.children[-1].action == Action("open_log")

    settings = find(nodes, "Settings")
    auto = find(settings.children, "Auto-switch accounts")
    assert (auto.action, auto.checked) == (Action("toggle_auto"), True)
    threshold = find(settings.children, "Auto-switch threshold")
    assert [(c.label, c.checked) for c in threshold.children] == [
        ("80%", False), ("90%", True), ("95%", False), ("98%", False),
    ]
    assert find(threshold.children, "95%").action == Action("threshold", 95)
    assert [c.label for c in settings.children] == [
        "Show account name in menu bar",
        "Title percentage",
        "Show model limits in title",
        "Refresh interval",
        "Auto-switch accounts",
        "Auto-switch threshold",
        "",
        "Start at login",
    ]
    assert [c.label for c in find(settings.children, "Title percentage").children] == [
        "None", "Session (5h)", "Weekly (7d)", "Both (5h · 7d)",
    ]
    assert [c.label for c in find(settings.children, "Refresh interval").children] == [
        "30 seconds", "60 seconds", "5 minutes",
    ]
    assert find(nodes, "Quit").action == Action("quit")
    assert find(nodes, "Refresh now").action == Action("refresh_now")

    every = [node.label for node in walk(nodes)]
    assert not any("Remove account" in label for label in every)
    assert not any("setup-token" in label for label in every)


def test_t28_no_accounts_and_no_history():
    nodes = render_menu(view_of([], sessions=True), time.time())
    assert nodes[2] == MenuNode("No managed accounts")
    history = find(nodes, "Switch history")
    assert history.children[0].label == "No switches logged yet"
    assert history.children[0].action is None


def test_t28_history_rows_carry_no_action():
    view = view_of(two_accounts(), history=("1 → 2   2026-12-14 10:00",))
    history = find(render_menu(view, time.time()), "Switch history")
    assert history.children[0] == MenuNode("1 → 2   2026-12-14 10:00")


# --- T28b ---


class FakeChild:
    def __init__(self, running: bool = True):
        self.running = running

    def poll(self):
        return None if self.running else 0


@pytest.fixture
def launches(monkeypatch):
    """``subprocess.Popen`` replaced by a recorder; ``found`` decides ``shutil.which``."""

    class Recorder:
        def __init__(self):
            self.calls: list = []
            self.found: set[str] = set()
            self.error: OSError | None = None

        def popen(self, argv, **kwargs):
            if self.error is not None:
                raise self.error
            self.calls.append((list(argv), kwargs))
            return FakeChild()

    rec = Recorder()
    monkeypatch.setattr(linux_tray.subprocess, "Popen", rec.popen)
    monkeypatch.setattr(
        linux_tray.shutil, "which", lambda name: f"/usr/bin/{name}" if name in rec.found else None
    )
    monkeypatch.delenv("INVOCATION_ID", raising=False)
    return rec


DETACHED = {
    "stdin": subprocess.DEVNULL,
    "stdout": subprocess.DEVNULL,
    "stderr": subprocess.DEVNULL,
    "start_new_session": True,
}
SCOPE = ["systemd-run", "--user", "--scope", "--quiet", "--collect", "--"]


@pytest.mark.asyncio
async def test_t28b_sign_in_under_systemd_runs_in_its_own_scope(
    fake_switcher, controllers, launches, monkeypatch
):
    monkeypatch.setenv("INVOCATION_ID", "abc")
    launches.found = {"xdg-terminal-exec", "systemd-run"}
    controller = controllers(fake_switcher)
    cmd = [*launch_agent.resolve_program(), "login"]

    await controller.handle(Action("add_signin"))

    assert launches.calls == [([*SCOPE, "xdg-terminal-exec", "--", *cmd], DETACHED)]
    assert len(controller._children) == 1


@pytest.mark.asyncio
async def test_t28b_sign_in_without_systemd_runs_the_terminal_directly(
    fake_switcher, controllers, launches
):
    launches.found = {"xdg-terminal-exec", "systemd-run"}
    controller = controllers(fake_switcher)
    cmd = [*launch_agent.resolve_program(), "login"]

    await controller.handle(Action("add_signin"))

    assert launches.calls == [(["xdg-terminal-exec", "--", *cmd], DETACHED)]
    assert len(controller._children) == 1


@pytest.mark.asyncio
async def test_t28b_sign_in_falls_back_to_x_terminal_emulator(
    fake_switcher, controllers, launches
):
    launches.found = {"x-terminal-emulator"}
    controller = controllers(fake_switcher)
    cmd = [*launch_agent.resolve_program(), "login"]

    await controller.handle(Action("add_signin"))

    assert launches.calls == [(["x-terminal-emulator", "-e", *cmd], DETACHED)]
    assert len(controller._children) == 1


@pytest.mark.asyncio
async def test_t28b_sign_in_with_no_terminal_says_to_run_cswap_login(
    fake_switcher, controllers, launches, notes
):
    controller = controllers(fake_switcher)

    await controller.handle(Action("add_signin"))

    assert launches.calls == []
    assert len(notes) == 1
    assert "cswap login" in notes[0][1]


@pytest.mark.asyncio
async def test_t28b_a_failed_terminal_start_is_a_notification(
    fake_switcher, controllers, launches, notes
):
    launches.found = {"xdg-terminal-exec"}
    launches.error = OSError("boom")
    controller = controllers(fake_switcher)

    await controller.handle(Action("add_signin"))

    assert len(notes) == 1
    assert notes[0][1].startswith("Couldn't open a terminal for the sign-in (boom)")
    assert controller._children == set()
    assert controller.quit_code is None


@pytest.mark.asyncio
async def test_t28b_open_log_opens_the_log_or_its_folder(
    fake_switcher, controllers, launches, notes
):
    launches.found = {"xdg-open"}
    controller = controllers(fake_switcher)
    log_path = fake_switcher.backup_dir / "claude-swap.log"

    await controller.handle(Action("open_log"))
    log_path.write_text("x", encoding="utf-8")
    await controller.handle(Action("open_log"))

    assert launches.calls == [
        (["xdg-open", str(log_path.parent)], DETACHED),
        (["xdg-open", str(log_path)], DETACHED),
    ]
    assert len(controller._children) == 2
    assert notes == []

    launches.error = OSError("nope")
    await controller.handle(Action("open_log"))
    assert len(notes) == 1
    assert notes[0][1].startswith("Couldn't open the log")


@pytest.mark.asyncio
async def test_t28b_a_missing_xdg_open_under_systemd_is_a_notification(
    fake_switcher, controllers, launches, notes, monkeypatch
):
    monkeypatch.setenv("INVOCATION_ID", "abc")
    launches.found = {"systemd-run"}
    controller = controllers(fake_switcher)

    await controller.handle(Action("open_log"))

    assert launches.calls == []
    assert len(notes) == 1
    assert notes[0][1].startswith("Couldn't open the log")


# --- T28c ---


@pytest.mark.asyncio
async def test_t28c_from_current_login_adds_the_account(fake_switcher, controllers):
    controller = controllers(fake_switcher)
    await controller.handle(Action("add_login"))
    assert fake_switcher.calls[-1] == ("add", None, False)


@pytest.mark.asyncio
async def test_t28c_refresh_credentials_needs_a_login(fake_switcher, controllers, notes):
    fake_switcher.active = None
    controller = controllers(fake_switcher)

    await controller.handle(Action("refresh_creds"))

    assert notes == [("claude-swap", "No active Claude Code login detected. Log in first.")]
    assert not any(call[0] == "add" for call in fake_switcher.calls)


@pytest.mark.asyncio
async def test_t28c_refresh_credentials_saves_the_current_login(fake_switcher, controllers):
    controller = controllers(fake_switcher)
    await controller.handle(Action("refresh_creds"))
    assert [c for c in fake_switcher.calls if c[0] == "add"] == [("add", None, False)]


@pytest.mark.asyncio
async def test_t28c_a_credential_read_error_is_a_notification(tmp_path, controllers, notes):
    class Unreadable(TraySwitcher):
        def add_account(self, slot=None, assume_yes=False):
            raise CredentialReadError("x")

    controller = controllers(Unreadable(two_accounts(), tmp_path))
    await controller.handle(Action("refresh_creds"))
    assert notes == [("claude-swap", "x")]


# --- T28d ---


@pytest.mark.asyncio
async def test_t28d_finished_children_are_reaped(fake_switcher, controllers, monkeypatch):
    monkeypatch.delenv("INVOCATION_ID", raising=False)
    controller = controllers(fake_switcher)

    child = linux_tray._launch(["true"])
    controller._children.add(child)
    assert child in controller._children

    proc_stat = Path(f"/proc/{child.pid}/stat")
    # The child stays a zombie (state Z) until it is waited on.
    await until(lambda: proc_stat.read_text().rpartition(")")[2].split()[0] == "Z", timeout=5.0)
    assert child in controller._children
    controller.reap_children()
    assert controller._children == set()
    assert not Path(f"/proc/{child.pid}").exists()

    running = FakeChild(running=True)
    controller._children.add(running)
    controller.reap_children()
    assert controller._children == {running}


# --- T29 / T30 / T31 ---


@pytest.mark.asyncio
async def test_t29_click_to_switch(fake_switcher, controllers):
    controller = controllers(fake_switcher)
    await controller.refresh()
    assert tray_label(controller.view(), time.time()).startswith("idle · work")

    await controller.handle(Action("switch_to", "1"))

    assert fake_switcher.calls[-1] == ("switch_to", "1")
    # JSON mode, as the engine switches: no display tail, no prompt.
    assert fake_switcher.json_output is True
    assert controller.refresh_wanted is True
    await controller.refresh(full=controller.refresh_full)
    view = controller.view()
    assert tray_label(view, time.time()) == "idle · user1 · 30% · 20%"
    rows = render_menu(view, time.time())
    assert (rows[2].action, rows[2].checked) == (Action("switch_to", "1"), True)
    assert rows[3].checked is False


@pytest.mark.asyncio
async def test_t29_switch_messages_reach_the_log(fake_switcher, controllers, caplog):
    controller = controllers(fake_switcher)
    fake_switcher.warnings = ["w1"]
    fake_switcher.message = "m0"
    with caplog.at_level(logging.INFO, logger="claude-swap"):
        await controller.handle(Action("switch_to", "1"))
    assert ("claude-swap", logging.WARNING, "w1") in caplog.record_tuples
    assert "m0" not in caplog.text  # a switch that happened says nothing more

    caplog.clear()
    fake_switcher.warnings = []
    fake_switcher.switched = False
    fake_switcher.message = "m1"
    with caplog.at_level(logging.INFO, logger="claude-swap"):
        await controller.handle(Action("switch_to", "1"))
    assert ("claude-swap", logging.INFO, "m1") in caplog.record_tuples


@pytest.mark.asyncio
async def test_t30_rotate_best_and_next_available(fake_switcher, controllers):
    controller = controllers(fake_switcher)
    for arg in ("best", None, "next-available"):
        await controller.handle(Action("switch", arg))
    assert [c for c in fake_switcher.calls if c[0] == "switch"] == [
        ("switch", "best"), ("switch", None), ("switch", "next-available"),
    ]


@pytest.mark.asyncio
async def test_t31_a_failed_switch_is_a_notification(tmp_path, controllers, notes):
    class Locked(TraySwitcher):
        def switch_to(self, identifier, json_output=False, force=False):
            raise ClaudeSwitchError("locked")

    controller = controllers(Locked(two_accounts(), tmp_path))
    await controller.handle(Action("switch_to", "1"))
    assert notes == [("claude-swap", "locked")]
    assert controller.quit_code is None
    await controller.handle(Action("switch", "best"))
    assert notes == [("claude-swap", "locked")]


@pytest.mark.asyncio
async def test_t30_disable_flips_the_rows_current_state(fake_switcher, controllers):
    controller = controllers(fake_switcher)
    await controller.refresh()
    await controller.handle(Action("set_disabled", "1"))
    assert controller.refresh_wanted is True
    await controller.refresh(full=controller.refresh_full)  # as serve's next tick does
    await controller.handle(Action("set_disabled", "1"))
    assert [c for c in fake_switcher.calls if c[0] == "set_disabled"] == [
        ("set_disabled", "1", True), ("set_disabled", "1", False),
    ]


@pytest.mark.asyncio
async def test_t30_start_at_login_toggles_the_unit(fake_switcher, controllers, fake_systemctl):
    controller = controllers(fake_switcher)
    await controller.refresh()
    assert controller.view().start_at_login is False

    await controller.handle(Action("toggle_login"))

    assert ("set", True) in fake_systemctl
    assert controller.refresh_wanted is True
    await controller.refresh(full=controller.refresh_full)
    assert controller.view().start_at_login is True


# --- T32 ---


def _saved_auto(switcher) -> bool:
    data = json.loads((switcher.backup_dir / "menubar_settings.json").read_text())
    return data["auto_switch_enabled"]


@pytest.mark.asyncio
async def test_t32_the_auto_toggle_saves_and_gates(real_switcher, controllers, claude_dir):
    controller = controllers(real_switcher)
    write_live_record(claude_dir)
    await controller.check_sessions()
    assert controller.view().engine_running is False

    await controller.handle(Action("toggle_auto"))
    assert _saved_auto(real_switcher) is True
    thread = controller._engine_threads[-1]
    assert thread.is_alive()

    await controller.handle(Action("toggle_auto"))
    assert _saved_auto(real_switcher) is False
    assert controller.view().engine_running is False
    thread.join(timeout=5)
    assert not thread.is_alive()


@pytest.mark.asyncio
async def test_t32_toggling_on_with_no_session_starts_no_engine(
    real_switcher, controllers
):
    controller = controllers(real_switcher)
    await controller.check_sessions()

    await controller.handle(Action("toggle_auto"))

    assert _saved_auto(real_switcher) is True
    assert controller.view().engine_running is False
    assert controller._engine_threads == []


@pytest.mark.asyncio
async def test_t32_threshold_is_saved_to_the_core_settings(real_switcher, controllers):
    controller = controllers(real_switcher)
    await controller.handle(Action("threshold", 95))
    assert load_settings(real_switcher.backup_dir).threshold == 95
    data = json.loads((real_switcher.backup_dir / "settings.json").read_text())
    assert data["autoswitch"]["threshold"] == 95
    assert controller.view().threshold == 95


@pytest.mark.asyncio
async def test_t32_a_threshold_change_restarts_a_running_engine(
    fake_switcher, controllers, claude_dir, engines
):
    controller = await running_engine(fake_switcher, controllers, claude_dir, engines)
    first = engines.made[0]

    await controller.handle(Action("threshold", 95))

    assert first.stopped.is_set()
    assert len(engines.made) == 2
    assert not engines.made[1].stopped.is_set()
    assert controller.view().engine_running is True


@pytest.mark.asyncio
async def test_t32_display_settings_are_saved(fake_switcher, controllers):
    controller = controllers(fake_switcher)
    path = fake_switcher.backup_dir / "menubar_settings.json"
    await controller.handle(Action("toggle_name"))
    await controller.handle(Action("toggle_scoped"))
    await controller.handle(Action("title_pct", "5h"))
    await controller.handle(Action("interval", 300))
    saved = MenuBarSettings.load(path)
    assert (saved.show_account_name, saved.title_scoped) == (False, True)
    assert (saved.title_pct, saved.refresh_interval) == ("5h", 300)


# --- T33 / T33b ---


def test_t33_idle_reads_the_store_only(fake_switcher, controllers):
    controller = controllers(fake_switcher)
    assert controller.sessions_open is False

    controller.take_refresh(False)
    assert fake_switcher.fetch_sets[-1] == set()

    controller.take_refresh(True)
    assert fake_switcher.fetch_sets[-1] is None


@pytest.mark.asyncio
async def test_t33_a_session_with_no_engine_reads_the_network(
    fake_switcher, controllers, claude_dir
):
    controller = controllers(fake_switcher)
    write_live_record(claude_dir)
    await controller.check_sessions()
    assert controller.view().engine_running is False

    controller.take_refresh(False)

    assert fake_switcher.fetch_sets[-1] is None


@pytest.mark.asyncio
async def test_t33_plans_refresh_only_while_a_session_is_open(
    fake_switcher, controllers, claude_dir, engines
):
    idle = controllers(fake_switcher)
    idle.take_refresh(False)
    assert fake_switcher.fetch_sets[-1] == set()
    assert fake_switcher.plan_refreshes == 0

    enable_auto(fake_switcher)
    working = controllers(fake_switcher, engine_factory=engines)
    write_live_record(claude_dir)
    await working.check_sessions()
    assert len(engines.made) == 1
    working.take_refresh(False)
    assert fake_switcher.fetch_sets[-1] == set()
    assert fake_switcher.plan_refreshes == 1


@pytest.mark.asyncio
async def test_t33b_an_unavailable_usage_shows_its_note(tmp_path, controllers):
    entry = make_entry(sentinel=USAGE_RELOGIN_REQUIRED)
    switcher = TraySwitcher([make_account(1, active=True, entry=entry)], tmp_path)
    controller = controllers(switcher)

    await controller.refresh()

    view = controller.view()
    row = render_menu(view, time.time())[2]
    assert menu_note(sentinel_note(USAGE_RELOGIN_REQUIRED, "1")) in row.label
    assert "%" not in tray_label(view, time.time())


@pytest.mark.asyncio
async def test_t33b_a_failing_snapshot_keeps_the_last_one(tmp_path, controllers):
    class Failing(TraySwitcher):
        fail = False

        def accounts_snapshot(self, fetch=None):
            if self.fail:
                raise RuntimeError("store unreadable")
            return super().accounts_snapshot(fetch)

    switcher = Failing(two_accounts(), tmp_path)
    controller = controllers(switcher)
    await controller.refresh()
    before = controller.snapshot

    switcher.fail = True
    assert controller.take_refresh(False) is None
    await controller.refresh()

    assert controller.snapshot is before
    assert len(controller.snapshot["accounts"]) == 2


# --- T34 ---


class FakeItem:
    """Stands in for sni.TrayItem in ``serve``; records what it was told."""

    def __init__(self):
        self.labels: list[str] = []
        self.icons: list[str] = []
        self.menus: list = []
        self.closed = False
        self.gone = asyncio.Event()

    def set_label(self, text):
        self.labels.append(text)

    def set_icon(self, name):
        self.icons.append(name)

    def set_menu(self, nodes):
        self.menus.append(tuple(nodes))

    async def wait_disconnected(self):
        await self.gone.wait()

    def close(self):
        self.closed = True


@pytest.mark.asyncio
async def test_t34_quit_returns_zero_and_joins_the_engine(
    real_switcher, controllers, claude_dir
):
    enable_auto(real_switcher)
    write_live_record(claude_dir)
    controller = controllers(real_switcher)
    item = FakeItem()

    task = asyncio.create_task(linux_tray.serve(controller, item))
    await until(lambda: controller._engine_threads and item.labels, timeout=5.0)
    thread = controller._engine_threads[-1]
    assert thread.is_alive()
    assert item.icons[-1] == ICON_RUNNING

    await controller.handle(Action("quit"))

    assert await asyncio.wait_for(task, 20) == 0
    assert not thread.is_alive()
    assert controller.view().engine_running is False
    assert item.closed is True


@pytest.mark.asyncio
async def test_t34_a_lost_bus_returns_one(fake_switcher, controllers, caplog):
    controller = controllers(fake_switcher)
    item = FakeItem()
    item.gone.set()

    with caplog.at_level(logging.ERROR, logger="claude-swap"):
        code = await asyncio.wait_for(linux_tray.serve(controller, item), 10)

    assert code == 1
    assert item.closed is True
    assert "tray: session bus closed" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
async def test_t34_sigterm_and_sigint_end_serve_with_zero(fake_switcher, controllers, signum):
    # A stand-in handler, so a signal serve does not catch fails the test
    # instead of ending the test process.
    missed: list = []
    previous = signal.signal(signum, lambda *_: missed.append(signum))
    try:
        controller = controllers(fake_switcher)
        item = FakeItem()
        task = asyncio.create_task(linux_tray.serve(controller, item))
        await until(lambda: item.labels, timeout=5.0)

        os.kill(os.getpid(), signum)

        assert await asyncio.wait_for(task, 10) == 0
        assert missed == []
        assert item.closed is True
    finally:
        signal.signal(signum, previous)


def test_t34_a_rewritten_config_naming_another_account_is_a_change(
    real_switcher, controllers, tmp_path, monkeypatch
):
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    config = real_switcher._get_claude_config_path()
    assert tmp_path in config.parents  # never the real config

    def rewrite(email: str, mtime: int) -> None:
        account = {"emailAddress": email, "accountUuid": "uuid"}
        config.write_text(json.dumps({"oauthAccount": account}), encoding="utf-8")
        os.utime(config, (mtime, mtime))

    controller = controllers(real_switcher)
    rewrite("test@example.com", 1_000_000)
    assert controller.detect_active_change() is True  # the first look

    rewrite("other@example.com", 1_000_100)
    assert controller.detect_active_change() is True
    assert controller.detect_active_change() is False  # same modification time

    rewrite("other@example.com", 1_000_200)
    assert controller.detect_active_change() is False


@pytest.mark.asyncio
async def test_t34_refresh_now_takes_a_full_snapshot(fake_switcher, controllers):
    controller = controllers(fake_switcher)
    item = FakeItem()
    task = asyncio.create_task(linux_tray.serve(controller, item))
    await until(lambda: item.labels, timeout=5.0)
    taken = len(fake_switcher.fetch_sets)

    await controller.handle(Action("refresh_now"))
    await until(lambda: len(fake_switcher.fetch_sets) > taken, timeout=5.0)
    await controller.handle(Action("quit"))

    assert await asyncio.wait_for(task, 10) == 0
    # Idle, a routine take reads the store only (set()); a full take, everything (None).
    assert fake_switcher.fetch_sets[taken:] == [None]


class SlowSwitcher(TraySwitcher):
    """Counts snapshot takes; a take waits while ``gate`` is clear, then ``delay`` s."""

    def __init__(self, accounts, backup_dir: Path):
        super().__init__(accounts, backup_dir)
        self.gate = threading.Event()
        self.gate.set()
        self.delay = 0.0
        self.lock = threading.Lock()
        self.started = 0
        self.finished = 0
        self.in_flight = 0
        self.most_in_flight = 0
        self.took_at: list[float] = []  # when each take ended

    def accounts_snapshot(self, fetch=None):
        with self.lock:
            self.started += 1
            self.in_flight += 1
            self.most_in_flight = max(self.most_in_flight, self.in_flight)
        try:
            self.gate.wait(10)
            time.sleep(self.delay)
            return super().accounts_snapshot(fetch)
        finally:
            with self.lock:
                self.in_flight -= 1
                self.finished += 1
                self.took_at.append(time.monotonic())


@pytest.mark.asyncio
async def test_t34_requests_during_a_refresh_run_once_more_and_full_wins(
    tmp_path, controllers
):
    switcher = SlowSwitcher(two_accounts(), tmp_path)
    controller = controllers(switcher)
    item = FakeItem()
    task = asyncio.create_task(linux_tray.serve(controller, item))
    await until(lambda: item.labels, timeout=5.0)
    taken = len(switcher.fetch_sets)

    switcher.gate.clear()
    await controller.handle(Action("switch", "best"))
    await until(lambda: switcher.in_flight == 1, timeout=5.0)
    await controller.handle(Action("switch", "best"))
    await controller.handle(Action("refresh_now"))
    switcher.gate.set()
    await until(lambda: len(switcher.fetch_sets) == taken + 2, timeout=5.0)
    await asyncio.sleep(3 * linux_tray.TICK_S)  # room for a wrong third take
    await controller.handle(Action("quit"))

    assert await asyncio.wait_for(task, 10) == 0
    # The blocked routine take, then one more for both requests, full.
    assert switcher.fetch_sets[taken:] == [set(), None]


@pytest.mark.asyncio
async def test_t34_a_refresh_slower_than_the_interval_runs_once_per_completion(
    tmp_path, controllers
):
    switcher = SlowSwitcher(two_accounts(), tmp_path)
    switcher.delay = 0.15
    controller = controllers(switcher)
    controller.settings.refresh_interval = 0.05
    item = FakeItem()
    task = asyncio.create_task(linux_tray.serve(controller, item))

    await until(lambda: switcher.finished >= 3, timeout=15.0)
    await controller.handle(Action("quit"))

    assert await asyncio.wait_for(task, 10) == 0
    assert switcher.most_in_flight == 1
    assert switcher.started == switcher.finished


@pytest.mark.asyncio
async def test_t34_serve_draws_the_idle_label_and_menu(fake_switcher, controllers):
    controller = controllers(fake_switcher)
    item = FakeItem()

    task = asyncio.create_task(linux_tray.serve(controller, item))
    await until(lambda: item.labels, timeout=5.0)
    await controller.handle(Action("quit"))
    assert await asyncio.wait_for(task, 10) == 0

    assert item.labels[-1] == "idle · work · 47% · 12%"
    assert item.icons[-1] == ICON_IDLE
    assert item.menus[-1][0].label.startswith("Auto-switch off")


LABEL_ACCOUNT_1 = "idle · user1 · 30% · 20%"


class TimedItem(FakeItem):
    """A FakeItem that also records when each label was drawn."""

    def __init__(self):
        super().__init__()
        self.label_at: list[float] = []

    def set_label(self, text):
        super().set_label(text)
        self.label_at.append(time.monotonic())


@pytest.mark.asyncio
async def test_t34_a_finished_refresh_is_drawn_without_waiting_for_the_tick(
    tmp_path, controllers, monkeypatch
):
    monkeypatch.setattr(linux_tray, "TICK_S", 0.5)
    switcher = SlowSwitcher(two_accounts(), tmp_path)
    switcher.delay = 0.05
    controller = controllers(switcher)
    item = TimedItem()
    task = asyncio.create_task(linux_tray.serve(controller, item))
    await until(lambda: item.labels, timeout=5.0)
    takes = len(switcher.took_at)

    await controller.handle(Action("switch_to", "1"))
    await until(lambda: LABEL_ACCOUNT_1 in item.labels, timeout=5.0)
    # Ends on the lost-bus path, which wakes the tick at once; Quit would
    # wait out the 0.5 s tick.
    item.gone.set()
    assert await asyncio.wait_for(task, 10) == 1

    drawn_at = item.label_at[item.labels.index(LABEL_ACCOUNT_1)]
    assert drawn_at - switcher.took_at[takes] < 0.2


def switch_and_rewrite(switcher, identifier, tail_s: float = 0.0, **kwargs):
    """Switches the fake as the real switch does: rewrites the Claude config to
    name the new login, then works on for ``tail_s`` s before it returns."""
    result = TraySwitcher.switch_to(switcher, identifier, **kwargs)
    account = {"emailAddress": f"user{identifier}@example.com", "accountUuid": "uuid"}
    switcher.config_path.write_text(json.dumps({"oauthAccount": account}), encoding="utf-8")
    time.sleep(tail_s)
    return result


@pytest.mark.asyncio
@pytest.mark.parametrize("tail_s", [0.0, 0.2], ids=["instant", "slow_tail"])
async def test_t34_a_switch_click_refreshes_once(
    fake_switcher, controllers, monkeypatch, tail_s
):
    monkeypatch.setattr(
        fake_switcher,
        "switch_to",
        lambda identifier, **kwargs: switch_and_rewrite(
            fake_switcher, identifier, tail_s, **kwargs
        ),
    )
    controller = controllers(fake_switcher)
    item = FakeItem()
    task = asyncio.create_task(linux_tray.serve(controller, item))
    await until(lambda: item.labels, timeout=5.0)
    taken = len(fake_switcher.fetch_sets)

    await controller.handle(Action("switch_to", "1"))
    await until(lambda: LABEL_ACCOUNT_1 in item.labels, timeout=5.0)
    drawn = len(item.labels)
    await until(lambda: len(item.labels) >= drawn + 5, timeout=5.0)  # 5 more ticks
    await controller.handle(Action("quit"))

    assert await asyncio.wait_for(task, 10) == 0
    assert len(fake_switcher.fetch_sets) - taken == 1


@pytest.mark.asyncio
async def test_t34_serve_does_not_spin_after_a_refresh(fake_switcher, controllers):
    controller = controllers(fake_switcher)
    item = FakeItem()
    task = asyncio.create_task(linux_tray.serve(controller, item))
    await until(lambda: item.labels, timeout=5.0)
    refreshed_at = controller.refreshed_at

    await controller.handle(Action("refresh_now"))
    await until(lambda: controller.refreshed_at > refreshed_at, timeout=5.0)
    drawn = len(item.labels)
    await asyncio.sleep(0.5)
    spun = len(item.labels) - drawn
    await controller.handle(Action("quit"))

    assert await asyncio.wait_for(task, 10) == 0
    # The 0.05 s tick draws about 10 times in 0.5 s.
    assert spun <= 15


@pytest.mark.asyncio
async def test_t34_a_config_rewrite_alone_moves_the_label(fake_switcher, controllers):
    # The refresh interval stays at its 60 s default, so only detection can
    # move the label within a second.
    controller = controllers(fake_switcher)
    item = FakeItem()
    task = asyncio.create_task(linux_tray.serve(controller, item))
    await until(lambda: item.labels, timeout=5.0)

    switch_and_rewrite(fake_switcher, "1")  # a switch made outside the tray
    await until(lambda: LABEL_ACCOUNT_1 in item.labels, timeout=1.0)
    await controller.handle(Action("quit"))

    assert await asyncio.wait_for(task, 10) == 0


@pytest.mark.asyncio
async def test_t34_serve_reads_once_at_startup(fake_switcher, controllers):
    account = {"emailAddress": "user2@example.com", "accountUuid": "uuid"}
    fake_switcher.config_path.write_text(
        json.dumps({"oauthAccount": account}), encoding="utf-8"
    )
    controller = controllers(fake_switcher)
    item = FakeItem()
    task = asyncio.create_task(linux_tray.serve(controller, item))
    await until(lambda: len(item.labels) >= 6, timeout=5.0)  # 5 ticks after the first
    await controller.handle(Action("quit"))

    assert await asyncio.wait_for(task, 10) == 0
    assert len(fake_switcher.fetch_sets) == 1


# --- run() ---


def test_run_without_the_extra_names_it(fake_switcher, monkeypatch):
    monkeypatch.setitem(sys.modules, "dbus_fast", None)
    with pytest.raises(ClaudeSwitchError, match="needs the 'menubar' extra"):
        linux_tray.run(fake_switcher)
