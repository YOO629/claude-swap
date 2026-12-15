"""Run the Linux tray icon (``cswap menubar``) as a systemd user unit.

The tray must outlive the terminal that set it up, start with the desktop and
come back after a crash, which is what a user unit gives. ``cswap menubar``
writes ``cswap-menubar.service`` under the user's systemd config directory and
asks the user manager to run it (:func:`ensure`). The process systemd spawns is
``cswap menubar --foreground``, the one invocation that draws the icon in place.

Why each directive is there:

* ``PartOf=`` and ``After=graphical-session.target``, with
  ``WantedBy=graphical-session.target``: the target is active only inside the
  desktop login, so the tray starts once the session bus and the top bar exist
  and stops with the desktop (systemd.special(7)).
* ``Type=exec``: ``systemctl start`` returns once the program has been
  executed, so a missing program fails the start, and ``MainPID`` can be read
  right after it.
* ``Restart=on-failure`` with ``RestartSec=5``: the tray exits 0 on Quit and on
  SIGTERM, which stays down, and non-zero on a crash or a lost bus, which systemd
  restarts.
* ``Environment=``: the user manager does not inherit the installing shell, so
  the proxy, certificate and profile variables in
  ``launch_agent._FORWARDED_ENV_KEYS`` are copied in, and nothing else. The file
  is written owner-only, because a proxy URL can carry credentials.

The unit pins the console script from :func:`launch_agent.resolve_program`, so
an upgraded cswap needs a restart, not a new unit. Every ``systemctl --user``
call goes through this module, and no call writes anywhere except
:func:`unit_path`.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping
from pathlib import Path

from claude_swap import launch_agent, spawn
from claude_swap.exceptions import ClaudeSwitchError
from claude_swap.fsutil import atomic_write_text

UNIT = "cswap-menubar.service"

_SYSTEMCTL_TIMEOUT_SECONDS = 15

_TEMPLATE = """\
[Unit]
Description=claude-swap tray icon (cswap menubar)
PartOf=graphical-session.target
After=graphical-session.target

[Service]
Type=exec
ExecStart={exec_start}
Restart=on-failure
RestartSec=5
{environment}
[Install]
WantedBy=graphical-session.target
"""


def unit_path(env: Mapping[str, str] | None = None) -> Path:
    """``$XDG_CONFIG_HOME/systemd/user/cswap-menubar.service``, or under ~/.config."""
    env = os.environ if env is None else env
    config_home = env.get("XDG_CONFIG_HOME")
    base = Path(config_home) if config_home else Path.home() / ".config"
    return base / "systemd" / "user" / UNIT


def _quote_value(value: str) -> str:
    """``value`` double-quoted for a unit file: \\ and " escaped, % doubled.

    The quoting and specifier rules of systemd.syntax(7) and systemd.unit(5).
    ``Environment=`` stops here: it gives ``$`` no special meaning
    (systemd.exec(5)), so doubling it would put ``$$`` in the value.
    """
    escaped = value.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%")
    return f'"{escaped}"'


def _quote(arg: str) -> str:
    """An ``ExecStart=`` argument after the program: :func:`_quote_value` plus ``$`` as ``$$``.

    systemd.service(5), "Command lines", expands ``$NAME`` in every word but
    the first and reads ``$$`` as one ``$``. The program word (argv[0]) is not
    expanded, so ``_render`` quotes it with :func:`_quote_value` alone: ``$$``
    there would name a path that does not exist.
    """
    return _quote_value(arg.replace("$", "$$"))


def _environment_lines(env: Mapping[str, str]) -> list[str]:
    """One ``Environment=`` line per forwarded key that is set, empty ones included."""
    return [
        f"Environment={_quote_value(f'{key}={env[key]}')}"
        for key in launch_agent._FORWARDED_ENV_KEYS
        if key in env
    ]


def _render(program: list[str] | None, environment: list[str]) -> str:
    first, *rest = launch_agent.program_arguments(program)
    return _TEMPLATE.format(
        exec_start=" ".join([_quote_value(first), *(_quote(arg) for arg in rest)]),
        environment="".join(f"{line}\n" for line in environment),
    )


def build_unit(program: list[str] | None, env: Mapping[str, str] | None = None) -> str:
    """The unit file's text for ``program`` (None: this install's) and the environment ``env`` forwards."""
    return _render(program, _environment_lines(os.environ if env is None else env))


def _lines(text: str, prefix: str) -> list[str]:
    return [line for line in text.splitlines() if line.startswith(prefix)]


def _systemctl(*args: str) -> subprocess.CompletedProcess:
    try:
        return spawn.run(
            ["systemctl", "--user", *args],
            capture_output=True,
            text=True,
            timeout=_SYSTEMCTL_TIMEOUT_SECONDS,
        )
    except FileNotFoundError:
        raise ClaudeSwitchError("systemctl not found; the tray service needs systemd.") from None
    except subprocess.TimeoutExpired:
        raise ClaudeSwitchError(f"systemctl --user {' '.join(args)} timed out.") from None


def _check(*args: str) -> None:
    """Run ``systemctl --user *args`` and raise when it exits non-zero."""
    done = _systemctl(*args)
    if done.returncode != 0:
        detail = (done.stderr or done.stdout or "").strip()
        raise ClaudeSwitchError(
            f"systemctl --user {' '.join(args)} failed (exit {done.returncode})"
            + (f": {detail}" if detail else "")
        )


def _require_user_manager() -> None:
    if _systemctl("show-environment").returncode != 0:
        raise ClaudeSwitchError(
            "No systemd user manager answers (systemctl --user show-environment failed)."
        )


def _write_unit(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, text, mode=0o600)


def service_pid() -> int | None:
    """The tray's pid, or None when it is not running or systemd cannot say."""
    try:
        done = _systemctl("show", "-p", "MainPID", "--value", UNIT)
    except ClaudeSwitchError:
        return None
    if done.returncode != 0:
        return None
    try:
        pid = int(done.stdout.strip())
    except ValueError:
        return None
    return pid or None


def start_at_login_enabled() -> bool:
    """Whether the unit is enabled, so the desktop login starts it."""
    return _systemctl("is-enabled", "--quiet", UNIT).returncode == 0


def set_start_at_login(enabled: bool) -> None:
    """Enable or disable the unit without starting or stopping it.

    The menu's toggle must never stop the tray whose menu was just clicked.
    """
    _check("enable" if enabled else "disable", UNIT)


def kickstart(*, restart: bool = False) -> None:
    """Start the tray, or restart it onto the installed build."""
    _check("restart" if restart else "start", UNIT)


def ensure(
    *,
    restart: bool = False,
    backup_dir: Path | None = None,
    program: list[str] | None = None,
    env: Mapping[str, str] | None = None,
) -> dict:
    """Make the tray run; first setup also enables it at login.

    A unit whose ``ExecStart`` no longer matches this install is rewritten,
    keeping the existing ``Environment=`` lines: this shell may lack the proxy
    variables the installing one had. A running tray is restarted when the unit
    was written, when ``restart`` asks for it (a setting the tray reads only at
    launch), or when it runs an older build. Returns ``{"action", "pid",
    "unit", "stale_build"}`` with action ``first-setup``, ``started``,
    ``restarted`` or ``already-running``.
    """
    _require_user_manager()
    path = unit_path()
    wanted = build_unit(program, env)

    first = not path.exists()
    written = first
    if first:
        _write_unit(path, wanted)
    else:
        current = path.read_text(encoding="utf-8")
        if _lines(current, "ExecStart=") != _lines(wanted, "ExecStart="):
            _write_unit(path, _render(program, _lines(current, "Environment=")))
            written = True
    if written:
        _check("daemon-reload")
    if first:
        _check("enable", UNIT)

    pid = service_pid()
    already_current = bool(pid) and not written and not restart
    stale = already_current and bool(launch_agent.worker_build_is_stale(pid, backup_dir))
    if already_current and not stale:
        action = "already-running"
    else:
        action = "restarted" if pid else ("first-setup" if first else "started")
        kickstart(restart=bool(pid))
        pid = service_pid()
    return {"action": action, "pid": pid, "unit": str(path), "stale_build": stale}


def install() -> dict:
    """Write the unit fresh from this shell's environment, enable it and restart it."""
    _require_user_manager()
    path = unit_path()
    _write_unit(path, build_unit(None))
    _check("daemon-reload")
    _check("enable", UNIT)
    _check("restart", UNIT)
    return {"unit": str(path), "pid": service_pid()}


def uninstall() -> dict:
    """Stop and disable the tray and remove its unit; ``{"removed": bool}``.

    The exit code of ``disable --now`` is not checked: the point is to arrive
    at "gone", and removing the file plus a reload gets there either way.
    """
    path = unit_path()
    if not path.exists():
        return {"removed": False}
    _systemctl("disable", "--now", UNIT)
    path.unlink()
    _systemctl("daemon-reload")
    return {"removed": True}


def status() -> dict:
    """``{"configured", "active_state", "pid", "start_at_login"}`` of the unit.

    Without a unit file nothing is asked of systemd, so a box with no user
    manager still reports "not configured".
    """
    if not unit_path().exists():
        return {"configured": False, "active_state": "inactive", "pid": None, "start_at_login": False}
    done = _systemctl("show", "-p", "ActiveState,MainPID,UnitFileState", UNIT)
    fields = dict(line.partition("=")[::2] for line in done.stdout.splitlines())
    try:
        pid = int(fields.get("MainPID", "0")) or None
    except ValueError:
        pid = None
    return {
        "configured": True,
        "active_state": fields.get("ActiveState") or "unknown",
        "pid": pid,
        "start_at_login": fields.get("UnitFileState") == "enabled",
    }
