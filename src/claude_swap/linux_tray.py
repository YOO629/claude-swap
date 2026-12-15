"""The tray icon of ``cswap menubar`` on a Linux desktop.

A thin surface over ``ClaudeAccountSwitcher`` and the core auto-switch engine, as
the macOS menu bar is: it holds no account logic, makes only the switcher calls
the Mac menu makes, and reuses menubar.py's settings file and display helpers.
The icon, label and menu reach the desktop through ``claude_swap.sni``.

Two rules shape it:

- Auto-switch runs only while at least one Claude Code session is open
  (:func:`engine_wanted`). A session record that cannot be read counts as open,
  because a false "idle" would stop switching under a running session.
- With no session open the icon stays, shows a pause icon and an "idle" label,
  and usage is read from the local store only.

The pure part (:func:`tray_label`, :func:`tray_icon`, :func:`render_menu`) turns a
:class:`TrayView` into what the tray shows. :class:`TrayController` changes its state only
on the asyncio loop thread; blocking work runs through ``asyncio.to_thread`` and the
engine runs in its own thread, whose events reach the loop through a locked list.
"""

from __future__ import annotations

import asyncio
import dataclasses
import errno
import os
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from claude_swap import launch_agent, linux_service
from claude_swap.autoswitch import AutoSwitchEngine
from claude_swap.exceptions import ClaudeSwitchError
from claude_swap.menubar import (
    AUTO_THRESHOLD_CHOICES,
    EMPTY_SNAPSHOT,
    ICON,
    REFRESH_CHOICES,
    TITLE_PCT_CHOICES,
    EngineStoppedEvent,
    MenuBarSettings,
    _adapt_snapshot,
    active_usage_age,
    engine_exit_applies,
    format_account_label,
    format_title,
    health_label,
    parse_switch_history,
    should_surface_engine_error,
)
from claude_swap.process_detection import scan_sessions
from claude_swap.settings import load_settings, set_setting
from claude_swap.snapshot_source import SnapshotSource

if TYPE_CHECKING:
    from claude_swap.sni import MenuNode, TrayItem

ICON_RUNNING = "emblem-synchronizing-symbolic"
ICON_IDLE = "media-playback-pause-symbolic"
ICON_ATTENTION = "dialog-warning-symbolic"
# How often the loop checks for open Claude Code sessions. Usage polling keeps
# its own cadence (poll_policy.py and the display refresh interval).
SESSION_POLL_S = 5.0
TICK_S = 1.0
ENGINE_JOIN_S = 15.0

# The Mac menu's labels for these choices (menubar.py, the Settings submenu).
TITLE_PCT_LABELS = {
    "off": "None",
    "5h": "Session (5h)",
    "7d": "Weekly (7d)",
    "both": "Both (5h · 7d)",
}
INTERVAL_LABELS = {30: "30 seconds", 60: "60 seconds", 300: "5 minutes"}

_SCOPE_PREFIX = ["systemd-run", "--user", "--scope", "--quiet", "--collect", "--"]


@dataclass(frozen=True)
class Action:
    """What a menu row does when clicked; ``kind`` picks the handler."""

    kind: str
    arg: str | int | None = None


@dataclass(frozen=True)
class TrayView:
    """Every input that drawing the tray reads."""

    snapshot: dict
    settings: MenuBarSettings
    sessions_open: bool
    engine_running: bool
    threshold: int
    history: tuple[str, ...]
    start_at_login: bool


@dataclass(frozen=True)
class RefreshResult:
    snapshot: dict
    threshold: int
    history: tuple[str, ...]
    start_at_login: bool


def engine_wanted(auto_enabled: bool, sessions_open: bool) -> bool:
    """The gate: auto-switch runs only while it is on and a session is open."""
    return auto_enabled and sessions_open


def sessions_open(claude_dir: Path | None = None) -> bool:
    """Whether a live Claude Code session cannot be ruled out. Blocks on file reads."""
    live, unreadable = scan_sessions(claude_dir)
    return bool(live) or unreadable > 0


def _health(view: TrayView, now: float) -> tuple[str, bool]:
    return health_label(
        auto_enabled=view.settings.auto_switch_enabled,
        engine_running=view.engine_running,
        usage_age=active_usage_age(view.snapshot, now),
        refresh_interval=view.settings.refresh_interval,
        idle=not view.sessions_open,
    )


def tray_label(view: TrayView, now: float) -> str:
    """The top-bar text: the Mac title without its glyph, led by "idle" when no
    session is open. The themed icon beside it stands in for the glyph."""
    snap = view.snapshot
    title = format_title(
        snap["active_email"], snap["active_usage"], view.settings, now,
        alias=snap["active_alias"],
    )
    text = title.split(ICON, 1)[1].strip()
    if not view.sessions_open:
        return f"idle · {text}" if text else "idle"
    return text


def tray_icon(view: TrayView, now: float) -> str:
    if _health(view, now)[1]:
        return ICON_ATTENTION
    return ICON_RUNNING if view.sessions_open else ICON_IDLE


def render_menu(view: TrayView, now: float) -> tuple[MenuNode, ...]:
    """The Mac menu, minus Remove account and From setup-token (both need a dialog)."""
    from claude_swap.sni import SEPARATOR, MenuNode

    label, attention = _health(view, now)
    accounts = view.snapshot["accounts"]
    account_rows = tuple(
        MenuNode(
            format_account_label(
                num, email, display, now, alias=alias, disabled=disabled,
                fetched_at=fetched_at, login_expires_at=login_expires_at,
                quarantined=quarantined,
            ),
            Action("switch_to", num),
            checked=is_active,
        )
        for (
            num, email, is_active, display, _last_good, alias, disabled, fetched_at,
            login_expires_at, quarantined,
        ) in accounts
    ) or (MenuNode("No managed accounts"),)
    disable_rows = tuple(
        MenuNode(
            f"{num}  {alias}  ({email})" if alias else f"{num}  {email}",
            Action("set_disabled", num),
            checked=disabled,
        )
        for (num, email, _a, _d, _lg, alias, disabled, _f, _e, _q) in accounts
    ) or (MenuNode("No managed accounts"),)
    history_rows = tuple(MenuNode(line) for line in view.history) or (
        MenuNode("No switches logged yet"),
    )
    settings = view.settings
    settings_menu = (
        MenuNode(
            "Show account name in menu bar", Action("toggle_name"),
            checked=settings.show_account_name,
        ),
        MenuNode("Title percentage", children=tuple(
            MenuNode(
                TITLE_PCT_LABELS[mode], Action("title_pct", mode),
                checked=settings.title_pct == mode,
            )
            for mode in TITLE_PCT_CHOICES
        )),
        MenuNode(
            "Show model limits in title", Action("toggle_scoped"),
            checked=settings.title_scoped,
        ),
        MenuNode("Refresh interval", children=tuple(
            MenuNode(
                INTERVAL_LABELS[secs], Action("interval", secs),
                checked=settings.refresh_interval == secs,
            )
            for secs in REFRESH_CHOICES
        )),
        MenuNode(
            "Auto-switch accounts", Action("toggle_auto"),
            checked=settings.auto_switch_enabled,
        ),
        MenuNode("Auto-switch threshold", children=tuple(
            MenuNode(f"{pct}%", Action("threshold", pct), checked=view.threshold == pct)
            for pct in AUTO_THRESHOLD_CHOICES
        )),
        SEPARATOR,
        MenuNode("Start at login", Action("toggle_login"), checked=view.start_at_login),
    )
    return (
        MenuNode(label, Action("restart_engine") if attention else None),
        SEPARATOR,
        *account_rows,
        SEPARATOR,
        MenuNode("Rotate to next", Action("switch", None)),
        MenuNode("Switch to best", Action("switch", "best")),
        MenuNode("Next available", Action("switch", "next-available")),
        SEPARATOR,
        MenuNode("Add account", children=(
            MenuNode("Sign in to another account…", Action("add_signin")),
            MenuNode("From current login", Action("add_login")),
        )),
        MenuNode("Disable / enable account", children=disable_rows),
        MenuNode("Refresh current credentials", Action("refresh_creds")),
        MenuNode("Switch history", children=(
            *history_rows,
            SEPARATOR,
            MenuNode("Open full log…", Action("open_log")),
        )),
        SEPARATOR,
        MenuNode("Settings", children=settings_menu),
        MenuNode("Refresh now", Action("refresh_now")),
        MenuNode("Quit", Action("quit")),
    )


def _launch(argv: list[str]) -> subprocess.Popen:
    """Start a desktop program without waiting for it; the caller reaps the child.

    Under systemd the program gets its own transient scope, so Quit or a
    restart of the tray's unit does not kill its window (systemd.kill(5),
    ``KillMode=control-group``). The program is looked up first because inside the
    scope a missing one would fail where nothing sees it.
    """
    if shutil.which(argv[0]) is None:
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), argv[0])
    if "INVOCATION_ID" in os.environ and shutil.which("systemd-run"):
        argv = [*_SCOPE_PREFIX, *argv]
    return subprocess.Popen(
        argv,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


class TrayController:
    """The tray's state and its reactions to clicks, sessions and engine events.

    Every method except :meth:`take_refresh` runs on the asyncio loop thread.
    ``notify(summary, body)`` shows a desktop notification and must not block.
    """

    def __init__(
        self,
        switcher,
        *,
        settings_path: Path,
        log_path: Path,
        notify: Callable[[str, str], None],
        claude_dir: Path | None = None,
        engine_factory: Callable | None = None,
    ) -> None:
        self.switcher = switcher
        self.settings_path = settings_path
        self.log_path = log_path
        self.notify = notify
        self.claude_dir = claude_dir
        self._logger = switcher._logger
        self._engine_factory = engine_factory or (
            lambda on_event: AutoSwitchEngine(
                switcher, load_settings(switcher.backup_dir), on_event, dry_run=False
            )
        )
        self._snapshot_source = SnapshotSource(switcher)

        self.snapshot: dict = dict(EMPTY_SNAPSHOT)
        self.settings = MenuBarSettings.load(settings_path)
        self.threshold = 0
        self.history: tuple[str, ...] = ()
        self.start_at_login = False
        # Refresh requests; `serve` reads and clears them when it starts a refresh.
        self.refresh_wanted = False
        self.refresh_full = False
        self.refreshed_at = 0.0
        # Blocking click actions still running; `serve` starts no refresh meanwhile.
        self.actions_running = 0

        self.sessions_open = False
        self._engine = None
        # Every engine thread started, so the exit can join one still finishing a switch.
        self._engine_threads: list[threading.Thread] = []
        self._engine_failure: str | None = None
        self._events: list = []
        self._event_lock = threading.Lock()
        self._errors_surfaced: dict[str, float] = {}

        self._children: set[subprocess.Popen] = set()
        self._config_mtime = 0.0
        self._config_email: str | None = None
        self.quit_code: int | None = None

        self._actions: dict[str, tuple[Callable, bool]] = {
            "switch_to": (self._switch_to, True),
            "switch": (lambda arg: self.switcher.switch(strategy=arg), True),
            "set_disabled": (self._set_disabled, True),
            "add_login": (lambda arg: self.switcher.add_account(), True),
            "refresh_creds": (self._refresh_creds, True),
            "toggle_login": (
                lambda arg: linux_service.set_start_at_login(not self.start_at_login), True
            ),
            # Every blocking entry asks for a refresh; for this one, a full
            # refresh is the work.
            "refresh_now": (lambda arg: None, True),
            "add_signin": (self._add_signin, False),
            "open_log": (self._open_log, False),
            "toggle_name": (self._toggle("show_account_name"), False),
            "toggle_scoped": (self._toggle("title_scoped"), False),
            "title_pct": (self._set("title_pct"), False),
            "interval": (self._set("refresh_interval"), False),
            "toggle_auto": (self._toggle_auto, False),
            "threshold": (self._set_threshold, False),
            "restart_engine": (self._restart_engine, False),
            "quit": (self._quit, False),
        }

    # ---- display state ----------------------------------------------------

    def view(self) -> TrayView:
        return TrayView(
            snapshot=self.snapshot,
            settings=dataclasses.replace(self.settings),
            sessions_open=self.sessions_open,
            engine_running=self._engine is not None,
            threshold=self.threshold,
            history=self.history,
            start_at_login=self.start_at_login,
        )

    def take_refresh(self, full: bool) -> RefreshResult | None:
        """Read everything the menu shows; blocks, so it runs in a worker thread.

        Routine reads stay in the local store while the engine runs (it paces
        fetching itself) or while no session is open; Refresh now reads more.
        Plans refresh only while a session is open. None when the snapshot
        fails, so the last one stays on screen.
        """
        store_only = not full and (self._engine is not None or not self.sessions_open)
        try:
            snap = _adapt_snapshot(
                self._snapshot_source.take(full=full, store_only=store_only)
            )
            threshold = int(load_settings(self.switcher.backup_dir).threshold)
            try:
                history = tuple(
                    parse_switch_history(self.log_path.read_text(encoding="utf-8"))
                )
            except OSError:
                history = ()
            try:
                start_at_login = linux_service.start_at_login_enabled()
            except ClaudeSwitchError:
                start_at_login = False
            if store_only and self.sessions_open:
                self._snapshot_source.refresh_plans()
        except Exception:
            self._logger.debug("tray snapshot failed", exc_info=True)
            return None
        return RefreshResult(snap, threshold, history, start_at_login)

    def apply_refresh(self, result: RefreshResult) -> None:
        self.snapshot = result.snapshot
        self.threshold = result.threshold
        self.history = result.history
        self.start_at_login = result.start_at_login

    async def refresh(self, full: bool = False) -> None:
        """One take and one apply; `serve` runs one at a time."""
        result = await asyncio.to_thread(self.take_refresh, full)
        if result is not None:
            self.apply_refresh(result)
        self.refreshed_at = time.monotonic()

    def detect_active_change(self) -> bool:
        """Whether the account the Claude config names changed since the last look.

        Reflects a switch from any source within a tick. The config is read
        only when its modification time moved, and a change counts only when
        the named email differs from the last one seen. `serve` asks only
        while no refresh and no click's action runs.
        """
        try:
            mtime = self.switcher._get_claude_config_path().stat().st_mtime
        except OSError:
            return False
        if mtime == self._config_mtime:
            return False
        self._config_mtime = mtime
        current = self.switcher._get_current_account()
        email = current[0] if current else None
        if email and email != self._config_email:
            self._config_email = email
            return True
        return False

    # ---- sessions and the engine -------------------------------------------

    async def check_sessions(self) -> None:
        self.apply_sessions(await asyncio.to_thread(sessions_open, self.claude_dir))

    def apply_sessions(self, now_open: bool) -> None:
        if now_open != self.sessions_open:
            self._logger.info(
                "Claude Code session(s) open: auto-switch can run"
                if now_open
                else "no Claude Code session open: auto-switch idle"
            )
        self.sessions_open = now_open
        self.reconcile_engine()

    def reconcile_engine(self) -> None:
        """Start or stop the engine to match the gate.

        A recorded failure keeps a wanted engine stopped until the health row
        is clicked; closing every session clears it.
        """
        if engine_wanted(self.settings.auto_switch_enabled, self.sessions_open):
            if self._engine is None and self._engine_failure is None:
                self._start_engine()
        else:
            self._stop_engine()

    def _start_engine(self) -> None:
        try:
            engine = self._engine_factory(self._on_engine_event)
        except Exception as e:  # a bad start must not take the tray down
            self._logger.warning("auto-switch engine failed to start: %s", e)
            self.notify("Auto-switch failed to start", str(e))
            self._engine_failure = str(e)
            return
        self._engine = engine
        self._engine_failure = None
        thread = threading.Thread(target=self._run_engine, args=(engine,), daemon=True)
        self._engine_threads = [t for t in self._engine_threads if t.is_alive()]
        self._engine_threads.append(thread)
        thread.start()

    def _run_engine(self, engine) -> None:
        # Engine thread: report which engine ended; the loop decides whether
        # it is still the hosted one.
        error = None
        try:
            engine.run_loop()
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
            self._logger.debug("auto-switch engine crashed", exc_info=True)
        finally:
            self._on_engine_event(EngineStoppedEvent(engine, error))

    def _stop_engine(self) -> None:
        # Let go of the engine before its thread reports the exit, so
        # engine_exit_applies ignores that report.
        if self._engine is not None:
            self._engine.stop()
            self._engine = None
        self._engine_failure = None

    def _on_engine_event(self, event) -> None:
        # Engine thread; must not raise.
        with self._event_lock:
            self._events.append(event)

    def drain_engine_events(self) -> None:
        with self._event_lock:
            events, self._events = self._events, []
        for ev in events:
            if ev.kind == "switch" and not getattr(ev, "dry_run", False):
                self.notify("Auto-switched account", ev.human())
                self.refresh_wanted = True
            elif ev.kind == "account-quarantined":
                self.notify("Account quarantined", ev.human())
            elif ev.kind == "all-exhausted":
                self.notify("All accounts exhausted", ev.human())
            elif ev.kind == "config-warning":
                self.notify("Configuration warning", ev.human())
            elif ev.kind == "error":
                # The engine retries by itself: say it once per distinct
                # message, then stay quiet for a while.
                if should_surface_engine_error(ev, self._errors_surfaced, time.monotonic()):
                    self._logger.warning("auto-switch %s", ev.human())
                    self.notify("Auto-switch error", ev.human())
            elif ev.kind == "engine-stopped":
                if engine_exit_applies(self._engine, ev.engine):
                    self._engine = None
                    self._engine_failure = ev.human()
                    self._logger.warning(
                        "auto-switch stopped (%s); the tray keeps showing usage "
                        "but will not switch until it is restarted",
                        self._engine_failure,
                    )
                    self.notify(
                        "Auto-switch stopped",
                        f"{self._engine_failure}. Open the menu to restart it.",
                    )
                    self.refresh_wanted = True

    def reap_children(self) -> None:
        """Wait on launched programs that exited, so none stays a zombie."""
        self._children = {c for c in self._children if c.poll() is None}

    async def shutdown(self) -> None:
        """Stop the engine and give its thread time to finish a switch in flight."""
        self._stop_engine()
        deadline = time.monotonic() + ENGINE_JOIN_S
        for thread in self._engine_threads:
            await asyncio.to_thread(thread.join, max(0.0, deadline - time.monotonic()))

    # ---- clicks ------------------------------------------------------------

    async def handle(self, action: Action) -> None:
        fn, blocking = self._actions[action.kind]
        if not blocking:
            fn(action.arg)
            return
        self.actions_running += 1
        try:
            await asyncio.to_thread(fn, action.arg)
        except ClaudeSwitchError as e:
            self.notify("claude-swap", str(e))
            return
        finally:
            self.actions_running -= 1
        self.refresh_wanted = True
        if action.kind == "refresh_now":
            self.refresh_full = True

    def _switch_to(self, arg) -> None:
        # JSON mode, as the engine switches: it skips the display tail (a usage
        # fetch and table) and hands back the messages it would have printed.
        result = self.switcher.switch_to(str(arg), json_output=True) or {}
        for warning in result.get("warnings", []):
            self._logger.warning("%s", warning)
        if not result.get("switched", True):
            self._logger.info("%s", result.get("message", ""))

    def _set_disabled(self, num) -> None:
        disabled = next(
            (row[6] for row in self.snapshot["accounts"] if str(row[0]) == str(num)), False
        )
        self.switcher.set_account_disabled(str(num), not disabled)

    def _refresh_creds(self, _arg) -> None:
        if self.switcher._get_current_account() is None:
            raise ClaudeSwitchError("No active Claude Code login detected. Log in first.")
        self.switcher.add_account(slot=None)

    def _add_signin(self, _arg) -> None:
        cmd = [*launch_agent.resolve_program(), "login"]
        if shutil.which("xdg-terminal-exec"):
            argv = ["xdg-terminal-exec", "--", *cmd]
        elif shutil.which("x-terminal-emulator"):
            argv = ["x-terminal-emulator", "-e", *cmd]
        else:
            self.notify(
                "claude-swap", "No terminal found. Run `cswap login` in a terminal to sign in."
            )
            return
        try:
            self._children.add(_launch(argv))
        except OSError as e:
            self.notify(
                "claude-swap",
                f"Couldn't open a terminal for the sign-in ({e}). "
                "Run `cswap login` in a terminal instead.",
            )

    def _open_log(self, _arg) -> None:
        target = self.log_path if self.log_path.exists() else self.log_path.parent
        try:
            self._children.add(_launch(["xdg-open", str(target)]))
        except OSError as e:
            self.notify("claude-swap", f"Couldn't open the log ({e}): {self.log_path}")

    def _toggle(self, name: str) -> Callable:
        def flip(_arg) -> None:
            setattr(self.settings, name, not getattr(self.settings, name))
            self.settings.save(self.settings_path)
        return flip

    def _set(self, name: str) -> Callable:
        def assign(arg) -> None:
            setattr(self.settings, name, arg)
            self.settings.save(self.settings_path)
        return assign

    def _toggle_auto(self, _arg) -> None:
        self.settings.auto_switch_enabled = not self.settings.auto_switch_enabled
        self.settings.save(self.settings_path)
        self.reconcile_engine()

    def _set_threshold(self, pct) -> None:
        try:
            set_setting(self.switcher.backup_dir, "autoswitch.threshold", str(pct))
        except Exception as e:
            self.notify("claude-swap", f"Couldn't set threshold: {e}")
            return
        self.threshold = int(pct)
        if self._engine is not None:  # a running engine reads its settings once
            self._stop_engine()
            self._start_engine()

    def _restart_engine(self, _arg) -> None:
        self._engine_failure = None
        self.reconcile_engine()

    def _quit(self, _arg) -> None:
        self.quit_code = 0


async def serve(controller: TrayController, item: TrayItem) -> int:
    """Run the tray until Quit or a signal (0) or until the bus goes away (1)."""
    loop = asyncio.get_running_loop()
    signals = (signal.SIGTERM, signal.SIGINT)
    for signum in signals:
        loop.add_signal_handler(signum, controller._quit, None)
    bus_gone = asyncio.ensure_future(item.wait_disconnected())
    refresh_task: asyncio.Task | None = None
    try:
        # Records the config the first read shows, so the first pass sees no change.
        controller.detect_active_change()
        await controller.refresh()
        await controller.check_sessions()
        sessions_at = loop.time()
        while controller.quit_code is None:
            if bus_gone.done():
                controller._logger.error("tray: session bus closed")
                return 1
            controller.drain_engine_events()
            controller.reap_children()
            if (refresh_task is None or refresh_task.done()) and not controller.actions_running:
                # Not while a click's action runs: its config rewrite and its
                # refresh request then land in this one pass, for one refresh.
                changed = controller.detect_active_change()
                if (
                    controller.refresh_wanted
                    or changed
                    or time.monotonic() - controller.refreshed_at
                    >= controller.settings.refresh_interval
                ):
                    # Cleared before the task starts, so a request made while it
                    # runs stays set for the first pass after it ends.
                    full, controller.refresh_full = controller.refresh_full, False
                    controller.refresh_wanted = False
                    refresh_task = asyncio.ensure_future(controller.refresh(full=full))
            if loop.time() - sessions_at >= SESSION_POLL_S:
                await controller.check_sessions()
                sessions_at = loop.time()
            now = time.time()
            view = controller.view()
            item.set_label(tray_label(view, now))
            item.set_icon(tray_icon(view, now))
            item.set_menu(render_menu(view, now))
            # A running refresh ends the wait too, so its result is drawn at once.
            running = refresh_task is not None and not refresh_task.done()
            await asyncio.wait(
                {bus_gone, refresh_task} if running else {bus_gone},
                timeout=TICK_S,
                return_when=asyncio.FIRST_COMPLETED,
            )
        return controller.quit_code
    finally:
        for signum in signals:
            loop.remove_signal_handler(signum)
        bus_gone.cancel()
        if refresh_task is not None:
            await asyncio.gather(refresh_task, return_exceptions=True)
        await controller.shutdown()
        item.close()


async def _main(switcher) -> int:
    from claude_swap.sni import TrayItem

    tasks: set[asyncio.Task] = set()

    def spawn(coro) -> None:
        # Kept until done, so a pending notification or click is not collected.
        task = asyncio.get_running_loop().create_task(coro)
        tasks.add(task)
        task.add_done_callback(_finished)

    def _finished(task: asyncio.Task) -> None:
        tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:
            switcher._logger.warning("tray: %s", task.exception(), exc_info=task.exception())

    item = TrayItem(
        item_id="claude-swap",
        title="claude-swap",
        icon_name=ICON_IDLE,
        on_click=lambda action: spawn(controller.handle(action)),
    )
    controller = TrayController(
        switcher,
        settings_path=switcher.backup_dir / "menubar_settings.json",
        log_path=switcher.backup_dir / "claude-swap.log",
        notify=lambda summary, body: spawn(item.notify(summary, body)),
    )
    await item.start()
    try:
        # Pid and build of this process, so a later `cswap menubar` or
        # `cswap upgrade` can tell a tray of an old build from the installed one.
        # Written once the bus name is ours, so a refused start leaves it alone.
        launch_agent.write_worker_stamp(switcher.backup_dir)
    except OSError:
        switcher._logger.debug("could not write the tray worker stamp", exc_info=True)
    return await serve(controller, item)


def run(switcher) -> int:
    """Entry point of ``cswap menubar --foreground`` on Linux. Blocks until Quit."""
    try:
        import dbus_fast  # noqa: F401  (optional extra)
    except ImportError as e:
        raise ClaudeSwitchError(
            "The tray needs the 'menubar' extra. "
            "Install with: uv tool install --force 'claude-swap[menubar]'"
        ) from e
    return asyncio.run(_main(switcher))
