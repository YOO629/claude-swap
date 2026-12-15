"""Tests for the systemd user unit that keeps the Linux tray icon running.

``spawn.run`` is replaced by a recorder that answers ``systemctl --user`` with
canned output, so the real ``systemctl`` never runs and no unit on this machine
is touched. ``XDG_CONFIG_HOME`` points at the test's tmp dir, so ``unit_path()``
never resolves to the real ~/.config. Only the last test runs a real program,
``systemd-analyze verify``, which reads the unit file and changes nothing.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from claude_swap import launch_agent, linux_service, spawn
from claude_swap.exceptions import ClaudeSwitchError

UNIT = "cswap-menubar.service"
PROGRAM = ["/h/.local/bin/cswap"]


class FakeSystemctl:
    """Answers ``systemctl --user <args>`` by subcommand and records each call.

    ``main_pids`` are handed out in order to ``show -p MainPID`` reads; the
    last one repeats. ``returncodes`` maps a subcommand to its exit code.
    """

    def __init__(self):
        self.calls: list[list[str]] = []
        self.main_pids = ["0"]
        self.returncodes: dict[str, int] = {}
        self.show_output = ""

    def __call__(self, argv, **kwargs):
        assert list(argv[:2]) == ["systemctl", "--user"]
        args = list(argv[2:])
        self.calls.append(args)
        stdout = ""
        if args[:3] == ["show", "-p", "MainPID"]:
            stdout = (self.main_pids.pop(0) if len(self.main_pids) > 1 else self.main_pids[0]) + "\n"
        elif args[0] == "show":
            stdout = self.show_output
        return subprocess.CompletedProcess(
            argv, self.returncodes.get(args[0], 0), stdout=stdout, stderr=""
        )

    def actions(self) -> list[list[str]]:
        """Every call except the ``show`` reads."""
        return [call for call in self.calls if call[0] != "show"]


@pytest.fixture(autouse=True)
def config_home(tmp_path, monkeypatch):
    home = tmp_path / "config"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home))
    return home


@pytest.fixture(autouse=True)
def systemctl(monkeypatch):
    fake = FakeSystemctl()
    monkeypatch.setattr(spawn, "run", fake)
    return fake


@pytest.fixture
def data_dir(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    return data


def _plant_unit(program=PROGRAM, env=None):
    path = linux_service.unit_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(linux_service.build_unit(program, env or {}), encoding="utf-8")
    return path


def _stamp(data_dir, pid, version):
    from claude_swap.update_check import install_identity

    identity = install_identity()
    launch_agent.worker_stamp_path(data_dir).write_text(
        json.dumps({"pid": pid, "started_at": 1.0, "version": version, "source": identity["source"]})
    )


def _current_version():
    from claude_swap.update_check import install_identity

    return install_identity()["version"]


# --- unit text -----------------------------------------------------------------


def test_unit_path_follows_xdg_config_home_and_falls_back_to_dot_config(config_home):
    assert linux_service.unit_path() == config_home / "systemd" / "user" / UNIT
    assert linux_service.unit_path({}) == Path.home() / ".config" / "systemd" / "user" / UNIT


def test_t10_unit_text_forwards_only_the_allowlisted_environment():
    env = {
        "HTTPS_PROXY": "http://p:1",
        "AWS_SECRET": "x",
        "no_proxy": "",
        "XDG_DATA_HOME": "/d%x",
    }
    assert linux_service.build_unit(PROGRAM, env) == (
        "[Unit]\n"
        "Description=claude-swap tray icon (cswap menubar)\n"
        "PartOf=graphical-session.target\n"
        "After=graphical-session.target\n"
        "\n"
        "[Service]\n"
        "Type=exec\n"
        'ExecStart="/h/.local/bin/cswap" "menubar" "--foreground"\n'
        "Restart=on-failure\n"
        "RestartSec=5\n"
        'Environment="HTTPS_PROXY=http://p:1"\n'
        'Environment="no_proxy="\n'
        'Environment="XDG_DATA_HOME=/d%%x"\n'
        "\n"
        "[Install]\n"
        "WantedBy=graphical-session.target\n"
    )


def test_t10_unit_text_without_forwarded_keys_has_no_environment_line():
    text = linux_service.build_unit(PROGRAM, {"AWS_SECRET": "x"})
    assert "Environment=" not in text
    assert "RestartSec=5\n\n[Install]\n" in text


def test_t10_environment_values_keep_a_dollar_sign():
    # systemd.exec(5), Environment=: "the \"$\" character has no special
    # meaning", so a doubled $$ would reach the tray as two dollar signs.
    text = linux_service.build_unit(PROGRAM, {"HTTPS_PROXY": 'http://u:pa$s"\\@p:1'})
    assert 'Environment="HTTPS_PROXY=http://u:pa$s\\"\\\\@p:1"\n' in text


def test_t11_exec_start_quotes_space_percent_and_quote_and_keeps_a_dollar_in_the_program():
    # systemd.service(5), "Command lines": the first word is not expanded, so
    # $ stays single there; `systemd-analyze verify` rejects "$$" in it.
    text = linux_service.build_unit(['/a b/c%d$e"f'], {})
    assert 'ExecStart="/a b/c%%d$e\\"f" "menubar" "--foreground"\n' in text


def test_t11_a_dollar_in_a_later_word_is_doubled():
    text = linux_service.build_unit(["/p/cswap", "-m", "a\\b$c"], {})
    assert 'ExecStart="/p/cswap" "-m" "a\\\\b$$c" "menubar" "--foreground"\n' in text


# --- ensure ----------------------------------------------------------------------


def test_t12_first_setup_writes_enables_and_starts(systemctl, data_dir):
    systemctl.main_pids = ["0", "4242"]

    result = linux_service.ensure(program=PROGRAM, env={}, backup_dir=data_dir)

    path = linux_service.unit_path()
    assert path.read_text(encoding="utf-8") == linux_service.build_unit(PROGRAM, {})
    if sys.platform != "win32":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert systemctl.actions() == [
        ["show-environment"],
        ["daemon-reload"],
        ["enable", UNIT],
        ["start", UNIT],
    ]
    assert result == {
        "action": "first-setup",
        "pid": 4242,
        "unit": str(path),
        "stale_build": False,
    }


def test_t13_a_running_current_build_is_left_alone(systemctl, data_dir):
    path = _plant_unit()
    os.utime(path, ns=(1_000_000_000, 1_000_000_000))
    _stamp(data_dir, 4242, _current_version())
    systemctl.main_pids = ["4242"]

    result = linux_service.ensure(program=PROGRAM, env={}, backup_dir=data_dir)

    assert result["action"] == "already-running"
    assert result["pid"] == 4242
    assert result["stale_build"] is False
    assert systemctl.actions() == [["show-environment"]]
    assert path.stat().st_mtime_ns == 1_000_000_000


def test_t14_restart_flag_restarts_a_running_tray(systemctl, data_dir):
    _plant_unit()
    _stamp(data_dir, 4242, _current_version())
    systemctl.main_pids = ["4242"]

    result = linux_service.ensure(restart=True, program=PROGRAM, env={}, backup_dir=data_dir)

    assert result["action"] == "restarted"
    assert result["stale_build"] is False
    assert systemctl.actions() == [["show-environment"], ["restart", UNIT]]


def test_t14_a_running_older_build_is_restarted(systemctl, data_dir):
    _plant_unit()
    _stamp(data_dir, 4242, "0.0.0-older")
    systemctl.main_pids = ["4242"]

    result = linux_service.ensure(program=PROGRAM, env={}, backup_dir=data_dir)

    assert result["action"] == "restarted"
    assert result["stale_build"] is True
    assert systemctl.actions() == [["show-environment"], ["restart", UNIT]]


def test_t14_a_moved_program_rewrites_the_unit_and_keeps_its_environment(systemctl, data_dir):
    # The current shell may lack the proxy the installing shell had.
    path = _plant_unit(program=["/old/bin/cswap"], env={"HTTPS_PROXY": "http://p:1"})
    systemctl.main_pids = ["4242"]

    result = linux_service.ensure(program=PROGRAM, env={}, backup_dir=data_dir)

    text = path.read_text(encoding="utf-8")
    assert text == linux_service.build_unit(PROGRAM, {"HTTPS_PROXY": "http://p:1"})
    assert 'Environment="HTTPS_PROXY=http://p:1"' in text
    assert systemctl.actions() == [["show-environment"], ["daemon-reload"], ["restart", UNIT]]
    assert result["action"] == "restarted"
    assert result["stale_build"] is False


def test_t15_after_quit_the_tray_is_started(systemctl, data_dir):
    _plant_unit()
    systemctl.main_pids = ["0", "4242"]

    result = linux_service.ensure(program=PROGRAM, env={}, backup_dir=data_dir)

    assert systemctl.actions() == [["show-environment"], ["start", UNIT]]
    assert result["action"] == "started"
    assert result["pid"] == 4242


def test_first_setup_with_a_tray_already_running_restarts_it(systemctl, data_dir):
    # No unit file yet, but a tray from another install holds the bus name.
    systemctl.main_pids = ["4242", "4343"]

    result = linux_service.ensure(program=PROGRAM, env={}, backup_dir=data_dir)

    assert systemctl.actions() == [
        ["show-environment"],
        ["daemon-reload"],
        ["enable", UNIT],
        ["restart", UNIT],
    ]
    assert result["action"] == "restarted"
    assert result["pid"] == 4343


# --- install ---------------------------------------------------------------------


def test_install_writes_the_unit_then_reloads_enables_and_restarts(systemctl, monkeypatch):
    monkeypatch.setattr(launch_agent, "resolve_program", lambda: PROGRAM)
    systemctl.main_pids = ["4242"]

    result = linux_service.install()

    path = linux_service.unit_path()
    assert 'ExecStart="/h/.local/bin/cswap" "menubar" "--foreground"\n' in path.read_text(
        encoding="utf-8"
    )
    assert systemctl.actions() == [
        ["show-environment"],
        ["daemon-reload"],
        ["enable", UNIT],
        ["restart", UNIT],
    ]
    assert result == {"unit": str(path), "pid": 4242}


# --- uninstall and status --------------------------------------------------------


def test_t16_uninstall_disables_stops_and_removes_the_unit(systemctl):
    path = _plant_unit()

    result = linux_service.uninstall()

    assert result == {"removed": True}
    assert not path.exists()
    assert systemctl.actions() == [["disable", "--now", UNIT], ["daemon-reload"]]


def test_t16_uninstall_without_a_unit_calls_nothing(systemctl):
    assert linux_service.uninstall() == {"removed": False}
    assert systemctl.calls == []


def test_t17_status_reads_state_pid_and_login_start(systemctl):
    _plant_unit()
    systemctl.show_output = "ActiveState=active\nMainPID=4242\nUnitFileState=enabled\n"

    assert linux_service.status() == {
        "configured": True,
        "active_state": "active",
        "pid": 4242,
        "start_at_login": True,
    }


def test_t17_status_of_a_stopped_disabled_unit(systemctl):
    _plant_unit()
    systemctl.show_output = "ActiveState=inactive\nMainPID=0\nUnitFileState=disabled\n"

    assert linux_service.status() == {
        "configured": True,
        "active_state": "inactive",
        "pid": None,
        "start_at_login": False,
    }


def test_t17_status_without_a_unit_is_not_configured(systemctl):
    result = linux_service.status()
    assert result["configured"] is False
    assert result["pid"] is None
    assert result["start_at_login"] is False


def test_t17_service_pid_reads_main_pid_and_treats_zero_and_errors_as_none(systemctl, monkeypatch):
    systemctl.main_pids = ["4242"]
    assert linux_service.service_pid() == 4242
    assert systemctl.calls[-1] == ["show", "-p", "MainPID", "--value", UNIT]
    systemctl.main_pids = ["0"]
    assert linux_service.service_pid() is None
    systemctl.returncodes = {"show": 1}
    assert linux_service.service_pid() is None

    def missing(argv, **kwargs):
        raise FileNotFoundError(argv[0])

    monkeypatch.setattr(spawn, "run", missing)
    assert linux_service.service_pid() is None


# --- failures --------------------------------------------------------------------


def test_t18_no_user_manager_stops_before_writing(systemctl, data_dir):
    systemctl.returncodes = {"show-environment": 1}

    with pytest.raises(ClaudeSwitchError, match="No systemd user manager"):
        linux_service.ensure(program=PROGRAM, env={}, backup_dir=data_dir)

    assert not linux_service.unit_path().exists()
    assert systemctl.calls == [["show-environment"]]


def test_t18_missing_systemctl_is_named(monkeypatch, data_dir):
    def missing(argv, **kwargs):
        raise FileNotFoundError(argv[0])

    monkeypatch.setattr(spawn, "run", missing)

    with pytest.raises(ClaudeSwitchError, match="systemctl not found"):
        linux_service.ensure(program=PROGRAM, env={}, backup_dir=data_dir)
    assert not linux_service.unit_path().exists()


def test_a_systemctl_timeout_is_a_claude_switch_error_and_no_pid(monkeypatch):
    def hangs(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

    monkeypatch.setattr(spawn, "run", hangs)

    with pytest.raises(ClaudeSwitchError, match="timed out"):
        linux_service.kickstart()
    assert linux_service.service_pid() is None


# --- start at login and kickstart ------------------------------------------------


def test_t19_start_at_login_toggles_enable_without_stopping(systemctl):
    linux_service.set_start_at_login(False)
    assert systemctl.calls == [["disable", UNIT]]

    systemctl.calls.clear()
    linux_service.set_start_at_login(True)
    assert systemctl.calls == [["enable", UNIT]]


def test_t19_start_at_login_enabled_reads_is_enabled(systemctl):
    assert linux_service.start_at_login_enabled() is True
    assert systemctl.calls == [["is-enabled", "--quiet", UNIT]]
    systemctl.returncodes = {"is-enabled": 1}
    assert linux_service.start_at_login_enabled() is False


def test_t19_kickstart_restarts_or_starts_and_raises_on_failure(systemctl):
    linux_service.kickstart(restart=True)
    linux_service.kickstart()
    assert systemctl.calls == [["restart", UNIT], ["start", UNIT]]

    systemctl.returncodes = {"restart": 1}
    with pytest.raises(ClaudeSwitchError):
        linux_service.kickstart(restart=True)


# --- the real parser -------------------------------------------------------------


def _verify(path: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["systemd-analyze", "--user", "verify", str(path)],
        capture_output=True,
        text=True,
        timeout=60,
    )


def _unit_complaints(verified: subprocess.CompletedProcess, path: Path) -> list[str]:
    """Lines about this unit that say systemd skipped or rejected something.

    `verify` exits 0 on "..., ignoring", so the exit code alone passes a unit
    whose lines systemd dropped. Lines about other units on the box are not ours.
    """
    return [
        line
        for line in (verified.stdout + verified.stderr).splitlines()
        if line.startswith((str(path), UNIT)) and ("ignoring" in line or "Invalid" in line)
    ]


needs_analyze = pytest.mark.skipif(
    shutil.which("systemd-analyze") is None, reason="needs systemd-analyze"
)


@needs_analyze
def test_t19b_systemd_analyze_accepts_the_unit(tmp_path):
    path = tmp_path / UNIT
    path.write_text(
        linux_service.build_unit(
            [sys.executable, "-m", "claude_swap"],
            {"HTTPS_PROXY": "http://u:p%w$d@p:1", "no_proxy": ""},
        ),
        encoding="utf-8",
    )
    verified = _verify(path)
    assert verified.returncode == 0, verified.stdout + verified.stderr
    assert _unit_complaints(verified, path) == [], verified.stdout + verified.stderr


@needs_analyze
def test_t19b_systemd_analyze_accepts_a_dollar_in_the_program_path(tmp_path):
    program = tmp_path / "e$f" / "cswap"
    program.parent.mkdir()
    shutil.copy(shutil.which("true"), program)
    path = tmp_path / UNIT
    # A backslash in a forwarded value must be doubled too: unescaped, systemd
    # prints "Invalid syntax, ignoring" and drops the line.
    env = {"HTTPS_PROXY": "http://dom\\user@p:1"}
    path.write_text(linux_service.build_unit([str(program)], env), encoding="utf-8")

    verified = _verify(path)

    assert verified.returncode == 0, verified.stdout + verified.stderr
    assert _unit_complaints(verified, path) == [], verified.stdout + verified.stderr
