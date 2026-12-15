"""Tests for the tray on a private session bus: the controller and sni.py together.

Each test runs ``linux_tray._main``, the body of ``cswap menubar --foreground``,
against its own ``dbus-daemon`` with a fake tray host (tests/test_sni.py). A client
connection reads the item and clicks menu rows with dbusmenu ``Event`` calls, as
GNOME Shell does. The switcher is the tray tests' fake, and the Claude directory
holds no session record, so no auto-switch engine runs and ``systemctl`` is faked.
"""

from __future__ import annotations

import asyncio
import os
import time

import pytest

pytest.importorskip("dbus_fast")

import pytest_asyncio  # noqa: E402
from dbus_fast import DBusError, Variant  # noqa: E402

from claude_swap import launch_agent, linux_tray, sni  # noqa: E402
from claude_swap.exceptions import ClaudeSwitchError  # noqa: E402
from claude_swap.linux_tray import tray_label  # noqa: E402
from claude_swap.menubar import MenuBarSettings  # noqa: E402
from tests.test_linux_tray import (  # noqa: E402, F401  (fixtures used by name)
    LABEL_ACCOUNT_1,
    TraySwitcher,
    fake_systemctl,
    two_accounts,
    view_of,
)
from tests.test_sni import (  # noqa: E402, F401  (fixtures used by name)
    GNOME_PROPS,
    ITEM_IFACE,
    MENU_IFACE,
    client,
    fake_notifications,
    fake_watcher,
    get_layout,
    item_name,
    private_bus,
    proxy,
    read_props,
)

# Planted account 2 as the label shows it while no session is open.
LABEL_ACCOUNT_2 = "idle · work · 47% · 12%"
WAIT_S = 10.0


@pytest_asyncio.fixture
async def running(private_bus, client, fake_systemctl, tmp_path, monkeypatch):
    """``_main`` serving two accounts (account 1 active) on the private bus.

    Yields the switcher and the ``_main`` task once the item serves its first
    label; a task still running at teardown is cancelled.
    """
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", private_bus.address)
    claude_dir = tmp_path / "claude"
    claude_dir.mkdir()
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(claude_dir))
    backup = tmp_path / "backup"
    backup.mkdir()
    switcher = TraySwitcher(two_accounts(active="1"), backup)

    task = asyncio.create_task(linux_tray._main(switcher))
    try:
        await wait_for_value(lambda: label(client), LABEL_ACCOUNT_1, task)
        yield switcher, task
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def wait_for_value(read, expected, task: asyncio.Task, timeout: float = WAIT_S):
    """Polls ``read()`` (sync or async) until it equals ``expected``.

    Fails at once if the tray's task ends first, with its result in the message.
    """
    deadline = time.monotonic() + timeout
    while True:
        if task.done():
            raise AssertionError(f"_main ended early: {task.result()!r}")
        value = read()
        if asyncio.iscoroutine(value):
            value = await value
        if value == expected:
            return
        if time.monotonic() > deadline:
            raise AssertionError(f"still {value!r}, wanted {expected!r}")
        await asyncio.sleep(0.05)


async def label(bus) -> str | None:
    """The item's label as the host reads it; None until the item is on the bus."""
    try:
        return (await read_props(bus, sni.ITEM_PATH, ITEM_IFACE))["XAyatanaLabel"]
    except DBusError:
        return None


def row(nodes: list[dict], prefix: str) -> dict:
    """The one layout row whose label starts with ``prefix``."""
    found = [n for n in nodes if n["props"].get("label", "").startswith(prefix)]
    assert len(found) == 1, f"{len(found)} rows start with {prefix!r}"
    return found[0]


async def click(bus, item_id: int) -> None:
    menu = await proxy(bus, sni.MENU_PATH, MENU_IFACE)
    await menu.call_event(item_id, "clicked", Variant("s", ""), 0)


# --- I1 ---


@pytest.mark.asyncio
async def test_i1_start_registers_and_serves_the_label_and_both_accounts(
    fake_watcher, running, client
):
    _switcher, task = running
    planted = view_of(
        two_accounts(active="1"), sessions=False, title_pct=MenuBarSettings().title_pct
    )
    assert tray_label(planted, time.time()) == LABEL_ACCOUNT_1

    await wait_for_value(lambda: fake_watcher.registered, [item_name()], task)
    assert await label(client) == LABEL_ACCOUNT_1
    props = await read_props(client, sni.ITEM_PATH, ITEM_IFACE)
    assert props["IconName"] == linux_tray.ICON_IDLE
    _, layout = await get_layout(client, GNOME_PROPS)
    first = row(layout["children"], "1  user1@example.com")
    second = row(layout["children"], "2  work  (user2@example.com)")
    assert first["props"]["toggle-state"] == 1
    assert second["props"]["toggle-state"] == 0
    labels = [n["props"].get("label", "") for n in layout["children"]]
    assert labels.index(first["props"]["label"]) < labels.index(second["props"]["label"])


# --- I2 ---


@pytest.mark.asyncio
async def test_i2_a_click_on_an_account_row_switches_and_relabels(running, client):
    switcher, task = running
    _, layout = await get_layout(client, GNOME_PROPS)

    await click(client, row(layout["children"], "2  work")["id"])

    await wait_for_value(lambda: ("switch_to", "2") in switcher.calls, True, task)
    await wait_for_value(lambda: label(client), LABEL_ACCOUNT_2, task)
    _, layout = await get_layout(client, GNOME_PROPS)
    assert row(layout["children"], "2  work")["props"]["toggle-state"] == 1
    assert row(layout["children"], "1  user1")["props"]["toggle-state"] == 0


# --- I3 ---


@pytest.mark.asyncio
async def test_i3_switch_to_best_and_the_auto_switch_toggle(running, client):
    switcher, task = running
    _, layout = await get_layout(client, GNOME_PROPS)
    settings_path = switcher.backup_dir / "menubar_settings.json"
    assert MenuBarSettings.load(settings_path).auto_switch_enabled is False

    await click(client, row(layout["children"], "Switch to best")["id"])
    await wait_for_value(lambda: ("switch", "best") in switcher.calls, True, task)

    auto = row(row(layout["children"], "Settings")["children"], "Auto-switch accounts")
    assert auto["props"]["toggle-state"] == 0
    await click(client, auto["id"])
    await wait_for_value(
        lambda: MenuBarSettings.load(settings_path).auto_switch_enabled, True, task
    )

    async def auto_state() -> int:
        _, now = await get_layout(client, GNOME_PROPS)
        settings = row(now["children"], "Settings")["children"]
        return row(settings, "Auto-switch accounts")["props"]["toggle-state"]

    await wait_for_value(auto_state, 1, task)


# --- I4 ---


@pytest.mark.asyncio
async def test_i4_a_click_on_quit_ends_main_with_zero(running, client):
    _switcher, task = running
    _, layout = await get_layout(client, GNOME_PROPS)

    await click(client, row(layout["children"], "Quit")["id"])

    assert await asyncio.wait_for(task, WAIT_S) == 0


# --- I5 ---


@pytest.mark.asyncio
async def test_i5_a_dead_session_bus_ends_main_with_one(running, private_bus, client):
    _switcher, task = running

    private_bus.kill()

    assert await asyncio.wait_for(task, WAIT_S) == 1
    with pytest.raises(EOFError):  # the client's own reader saw the same end
        await client.wait_for_disconnect()


# --- I6 ---


@pytest.mark.asyncio
async def test_i6_a_failed_switch_click_reaches_the_notification_server(
    fake_notifications, running, client, monkeypatch
):
    switcher, task = running

    def locked(identifier, json_output=False, force=False):
        raise ClaudeSwitchError("locked")

    monkeypatch.setattr(switcher, "switch_to", locked)
    _, layout = await get_layout(client, GNOME_PROPS)

    await click(client, row(layout["children"], "2  work")["id"])

    await wait_for_value(lambda: len(fake_notifications.calls), 1, task)
    assert fake_notifications.calls == [
        {"app_name": "claude-swap", "summary": "claude-swap", "body": "locked"}
    ]


# --- I7 ---


@pytest.mark.asyncio
async def test_i7_the_stamp_names_the_running_tray_and_a_refused_one_leaves_it(running):
    switcher, task = running
    stamp = launch_agent.worker_stamp_path(switcher.backup_dir)
    assert stamp.exists()
    assert launch_agent.read_worker_stamp(switcher.backup_dir)["pid"] == os.getpid()
    before = stamp.read_bytes()

    second = TraySwitcher(two_accounts(active="1"), switcher.backup_dir)
    with pytest.raises(ClaudeSwitchError, match="already running"):
        await asyncio.to_thread(linux_tray.run, second)

    assert stamp.read_bytes() == before
    assert not task.done()
