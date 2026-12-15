"""Tests for the StatusNotifierItem and dbusmenu objects in sni.py.

Each bus test runs against its own private ``dbus-daemon``. Test services play
the session-bus peers GNOME Shell provides: the tray host's
``org.kde.StatusNotifierWatcher`` and the notification server. Clients read the
tray through ``introspect`` and proxy objects, as the host does; nothing inside
dbus-fast is patched.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import shutil
import subprocess
from dataclasses import dataclass

import pytest

pytest.importorskip("dbus_fast")

import pytest_asyncio  # noqa: E402
from dbus_fast import Message, MessageType, Variant  # noqa: E402
from dbus_fast.aio import MessageBus  # noqa: E402
from dbus_fast.service import ServiceInterface, dbus_method  # noqa: E402

from claude_swap import sni  # noqa: E402
from claude_swap.exceptions import ClaudeSwitchError  # noqa: E402
from claude_swap.sni import SEPARATOR, MenuNode, TrayItem, escape_label  # noqa: E402

ITEM_IFACE = "org.kde.StatusNotifierItem"
MENU_IFACE = "com.canonical.dbusmenu"
NOTIFY_NAME = "org.freedesktop.Notifications"
NOTIFY_PATH = "/org/freedesktop/Notifications"
GNOME_PROPS = ["type", "children-display"]  # what GNOME's menu client asks for

# A session bus with nothing activatable: a test that finds no notification
# server must not start the host's own one on the private bus.
_BUS_CONFIG = """<!DOCTYPE busconfig PUBLIC
 "-//freedesktop//DTD D-Bus Bus Configuration 1.0//EN"
 "http://www.freedesktop.org/standards/dbus/1.0/busconfig.dtd">
<busconfig>
  <type>session</type>
  <listen>unix:path={socket}</listen>
  <auth>EXTERNAL</auth>
  <policy context="default">
    <allow send_destination="*" eavesdrop="true"/>
    <allow eavesdrop="true"/>
    <allow own="*"/>
  </policy>
</busconfig>
"""


@dataclass
class BusDaemon:
    address: str
    proc: subprocess.Popen

    def kill(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait(timeout=5)


@pytest.fixture
def private_bus(tmp_path):
    """A fresh ``dbus-daemon`` for one test, killed at teardown."""
    exe = shutil.which("dbus-daemon")
    if exe is None:
        pytest.skip("dbus-daemon is not installed")
    config = tmp_path / "bus.conf"
    config.write_text(_BUS_CONFIG.format(socket=tmp_path / "bus"))
    proc = subprocess.Popen(
        [
            exe,
            f"--config-file={config}",
            "--nofork",
            "--nopidfile",
            "--print-address=1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    daemon = BusDaemon(proc.stdout.readline().strip(), proc)
    try:
        assert daemon.address.startswith("unix:"), "dbus-daemon printed no address"
        yield daemon
    finally:
        daemon.kill()
        proc.stdout.close()


class FakeWatcher(ServiceInterface):
    """Plays the tray host's watcher and records each registration."""

    def __init__(self) -> None:
        super().__init__(sni.WATCHER_NAME)
        self.registered: list[str] = []

    @dbus_method()
    def RegisterStatusNotifierItem(self, service: "s"):  # noqa: N802, F821
        self.registered.append(service)


class FakeNotifications(ServiceInterface):
    """Plays the desktop's notification server and records each Notify."""

    def __init__(self) -> None:
        super().__init__(NOTIFY_NAME)
        self.calls: list[dict] = []

    @dbus_method()
    def Notify(  # noqa: N802
        self,
        app_name: "s",  # noqa: F821
        replaces_id: "u",  # noqa: F821
        app_icon: "s",  # noqa: F821
        summary: "s",  # noqa: F821
        body: "s",  # noqa: F821
        actions: "as",  # noqa: F821
        hints: "a{sv}",  # noqa: F722
        expire_timeout: "i",  # noqa: F821
    ) -> "u":  # noqa: F821
        self.calls.append({"app_name": app_name, "summary": summary, "body": body})
        return len(self.calls)


async def serve(address: str, name: str, path: str, iface: ServiceInterface) -> MessageBus:
    """Connects a test service, exports it at ``path`` and claims ``name``."""
    bus = await MessageBus(bus_address=address).connect()
    bus.export(path, iface)
    await bus.request_name(name)
    return bus


@pytest_asyncio.fixture
async def fake_watcher(private_bus):
    watcher = FakeWatcher()
    bus = await serve(private_bus.address, sni.WATCHER_NAME, sni.WATCHER_PATH, watcher)
    yield watcher
    bus.disconnect()


@pytest_asyncio.fixture
async def fake_notifications(private_bus):
    server = FakeNotifications()
    bus = await serve(private_bus.address, NOTIFY_NAME, NOTIFY_PATH, server)
    yield server
    bus.disconnect()


@pytest_asyncio.fixture
async def tray(private_bus):
    """Builds TrayItems on the private bus; ``start=True`` starts them too.

    Each item records its clicks in ``item.clicks``. Every item is closed at
    teardown, started or not.
    """
    items: list[TrayItem] = []

    async def make(*, start: bool = True) -> TrayItem:
        clicks: list = []
        item = TrayItem(
            item_id="claude-swap",
            title="claude-swap",
            icon_name="emblem-synchronizing-symbolic",
            on_click=clicks.append,
            bus_address=private_bus.address,
        )
        item.clicks = clicks
        items.append(item)
        if start:
            await item.start()
        return item

    yield make
    for item in items:
        item.close()


@pytest_asyncio.fixture
async def client(private_bus):
    bus = await MessageBus(bus_address=private_bus.address).connect()
    yield bus
    bus.disconnect()


def item_name() -> str:
    return f"org.kde.StatusNotifierItem-{os.getpid()}-1"


async def proxy(bus: MessageBus, path: str, iface: str):
    node = await bus.introspect(item_name(), path)
    return bus.get_proxy_object(item_name(), path, node).get_interface(iface)


async def read_props(bus: MessageBus, path: str, iface: str) -> dict:
    props = await proxy(bus, path, "org.freedesktop.DBus.Properties")
    return {k: v.value for k, v in (await props.call_get_all(iface)).items()}


async def listen(bus: MessageBus) -> list[tuple[str, list]]:
    """Records, in order, every signal the tray's item and menu send."""
    seen: list[tuple[str, list]] = []

    def handler(msg: Message) -> None:
        if msg.message_type == MessageType.SIGNAL and msg.interface in (
            ITEM_IFACE,
            MENU_IFACE,
        ):
            seen.append((msg.member, list(msg.body)))

    bus.add_message_handler(handler)
    reply = await bus.call(
        Message(
            destination="org.freedesktop.DBus",
            path="/org/freedesktop/DBus",
            interface="org.freedesktop.DBus",
            member="AddMatch",
            signature="s",
            body=[f"type='signal',sender='{item_name()}'"],
        )
    )
    assert reply.message_type == MessageType.METHOD_RETURN
    return seen


async def until(cond, timeout: float = 2.0) -> None:
    """Polls ``cond()`` (sync or async) until it is true."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while True:
        met = cond()
        if asyncio.iscoroutine(met):
            met = await met
        if met:
            return
        if loop.time() > deadline:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.02)


def plain(node) -> dict:
    """A dbusmenu ``(ia{sv}av)`` layout as nested plain dicts."""
    item_id, props, children = node
    return {
        "id": item_id,
        "props": {k: v.value for k, v in props.items()},
        "children": [plain(child.value) for child in children],
    }


async def get_layout(bus: MessageBus, names: list[str]) -> tuple[int, dict]:
    menu = await proxy(bus, sni.MENU_PATH, MENU_IFACE)
    revision, layout = await menu.call_get_layout(0, -1, names)
    return revision, plain(layout)


def id_of(layout: dict, label: str) -> int:
    for child in layout["children"]:
        if child["props"].get("label") == label:
            return child["id"]
    raise AssertionError(f"no row labeled {label!r}")


# --- T1 ---


@pytest.mark.asyncio
async def test_t1_start_registers_once_and_serves_the_item_properties(
    fake_watcher, tray, client
):
    await tray()

    assert fake_watcher.registered == [item_name()]
    props = await read_props(client, sni.ITEM_PATH, ITEM_IFACE)
    assert props["Id"] == "claude-swap"
    assert props["Category"] == "ApplicationStatus"
    assert props["Status"] == "Active"
    assert props["IconName"] == "emblem-synchronizing-symbolic"
    assert props["ItemIsMenu"] is True
    assert props["Menu"] == "/MenuBar"


# --- T2 ---


@pytest.mark.asyncio
async def test_t2_label_and_icon_send_their_signals_and_repeats_send_none(
    fake_watcher, tray, client
):
    item = await tray()
    seen = await listen(client)

    item.set_label("a · 5%")
    item.set_icon("media-playback-pause-symbolic")

    await until(lambda: len(seen) >= 2)
    assert seen == [("XAyatanaNewLabel", ["a · 5%", ""]), ("NewIcon", [])]
    props = await read_props(client, sni.ITEM_PATH, ITEM_IFACE)
    assert props["XAyatanaLabel"] == "a · 5%"
    assert props["IconName"] == "media-playback-pause-symbolic"

    item.set_label("a · 5%")
    item.set_icon("media-playback-pause-symbolic")
    await asyncio.sleep(0.3)
    assert len(seen) == 2


# --- T3 ---


def _gnome_shows(escaped: str) -> str:
    """GNOME's mnemonic strip, dbusMenu.js:742: ``.replace(/_([^_])/, '$1')``."""
    return re.sub(r"_([^_])", r"\1", escaped, count=1)


@pytest.mark.parametrize(
    ("text", "escaped"),
    [
        ("a_b@x", "a__b@x"),
        ("a_b_c", "a__b_c"),
        ("a__b", "a___b"),
        ("ab_", "ab_"),
        ("ab", "ab"),
    ],
)
def test_t3_escape_label_survives_gnomes_mnemonic_strip(text, escaped):
    assert escape_label(text) == escaped
    assert _gnome_shows(escape_label(text)) == text


def _sample_menu() -> tuple[MenuNode, ...]:
    return (
        MenuNode(label="Auto-switch", action="auto", checked=True),
        SEPARATOR,
        MenuNode(
            label="Settings",
            children=(
                MenuNode(label="One", action="one"),
                MenuNode(label="Two", action="two"),
            ),
        ),
        MenuNode(label="a_b_c@x", action="switch"),
        MenuNode(label="Info row"),
    )


@pytest.mark.asyncio
async def test_t3_layout_carries_every_property_whatever_is_asked(
    fake_watcher, tray, client
):
    item = await tray()
    seen = await listen(client)
    before, _ = await get_layout(client, [])

    item.set_menu(_sample_menu())

    revision, layout = await get_layout(client, [])
    assert revision == before + 1
    assert layout["id"] == 0
    assert layout["props"] == {"children-display": "submenu"}
    checked, separator, submenu, account, info = layout["children"]
    assert checked["props"] == {
        "label": "Auto-switch",
        "enabled": True,
        "toggle-type": "checkmark",
        "toggle-state": 1,
    }
    assert separator["props"]["type"] == "separator"
    assert submenu["props"] == {
        "label": "Settings",
        "enabled": True,
        "children-display": "submenu",
    }
    assert [c["props"]["label"] for c in submenu["children"]] == ["One", "Two"]
    assert account["props"] == {"label": "a__b_c@x", "enabled": True}
    assert info["props"] == {"label": "Info row", "enabled": False}

    assert await get_layout(client, GNOME_PROPS) == (revision, layout)

    await until(lambda: seen)
    assert seen == [("LayoutUpdated", [before + 1, 0])]

    item.set_menu(_sample_menu())
    await asyncio.sleep(0.3)
    assert len(seen) == 1


# --- T4 ---


@pytest.mark.asyncio
async def test_t4_clicks_reach_on_click_and_nothing_else_does(fake_watcher, tray, client):
    item = await tray()
    item.set_menu(
        (MenuNode(label="X", action="x"), MenuNode(label="Y", action="y"))
    )
    _, layout = await get_layout(client, GNOME_PROPS)
    x_id, y_id = id_of(layout, "X"), id_of(layout, "Y")
    unknown = max(x_id, y_id) + 1000
    menu = await proxy(client, sni.MENU_PATH, MENU_IFACE)

    await menu.call_event(x_id, "clicked", Variant("s", ""), 0)
    assert item.clicks == ["x"]

    await menu.call_event(x_id, "hovered", Variant("s", ""), 0)
    await menu.call_event(unknown, "clicked", Variant("s", ""), 0)
    assert item.clicks == ["x"]

    errors = await menu.call_event_group(
        [
            [y_id, "clicked", Variant("s", ""), 0],
            [unknown, "clicked", Variant("s", ""), 0],
        ]
    )
    assert item.clicks == ["x", "y"]
    assert errors == [unknown]


# --- T5 ---


@pytest.mark.asyncio
async def test_t5_an_action_keeps_its_id_across_a_rebuild(fake_watcher, tray, client):
    item = await tray()
    item.set_menu((MenuNode(label="A", action="x"), MenuNode(label="B", action="y")))
    _, layout = await get_layout(client, GNOME_PROPS)
    a_id = id_of(layout, "A")

    item.set_menu(
        (MenuNode(label="B", action="y"), MenuNode(label="A renamed", action="x"))
    )

    _, layout = await get_layout(client, GNOME_PROPS)
    assert id_of(layout, "A renamed") == a_id
    menu = await proxy(client, sni.MENU_PATH, MENU_IFACE)
    await menu.call_event(a_id, "clicked", Variant("s", ""), 0)
    assert item.clicks == ["x"]


# --- T6 ---


@pytest.mark.asyncio
async def test_t6_a_late_watcher_still_gets_the_registration(
    private_bus, tray, caplog
):
    caplog.set_level(logging.INFO, logger="claude-swap")

    await tray()

    waiting = [
        r for r in caplog.records
        if r.getMessage() == "no tray host on the session bus yet; waiting for one"
    ]
    assert len(waiting) == 1
    watcher = FakeWatcher()
    bus = await serve(private_bus.address, sni.WATCHER_NAME, sni.WATCHER_PATH, watcher)
    try:
        await until(lambda: watcher.registered == [item_name()])
    finally:
        bus.disconnect()


# --- T7 ---


@pytest.mark.asyncio
async def test_t7_a_restarted_watcher_gets_the_registration_again(private_bus, tray):
    first = FakeWatcher()
    first_bus = await serve(private_bus.address, sni.WATCHER_NAME, sni.WATCHER_PATH, first)
    await tray()
    assert first.registered == [item_name()]

    await first_bus.release_name(sni.WATCHER_NAME)
    second = FakeWatcher()
    second_bus = await serve(
        private_bus.address, sni.WATCHER_NAME, sni.WATCHER_PATH, second
    )
    try:
        await until(lambda: second.registered == [item_name()])
    finally:
        first_bus.disconnect()
        second_bus.disconnect()


# --- T8 ---


@pytest.mark.asyncio
async def test_t8_a_second_tray_on_the_same_bus_refuses_to_start(fake_watcher, tray):
    await tray()

    with pytest.raises(ClaudeSwitchError, match="already running"):
        await tray()


# --- T9 ---


@pytest.mark.asyncio
async def test_t9_notify_reaches_the_notification_server(
    fake_watcher, fake_notifications, tray
):
    item = await tray()

    await item.notify("S", "B")

    assert fake_notifications.calls == [
        {"app_name": "claude-swap", "summary": "S", "body": "B"}
    ]


@pytest.mark.asyncio
async def test_t9_notify_without_a_notification_server_does_not_raise(
    fake_watcher, tray
):
    item = await tray()

    await item.notify("S", "B")


@pytest.mark.asyncio
async def test_t9_wait_disconnected_returns_when_the_bus_dies(private_bus, tray):
    item = await tray()

    private_bus.kill()

    await asyncio.wait_for(item.wait_disconnected(), timeout=2)


# --- T9b ---


@pytest.mark.asyncio
async def test_t9b_no_bus_raises_a_plain_error(tmp_path):
    item = TrayItem(
        item_id="claude-swap",
        title="claude-swap",
        icon_name="emblem-synchronizing-symbolic",
        on_click=lambda action: None,
        bus_address=f"unix:path={tmp_path}/missing",
    )

    with pytest.raises(ClaudeSwitchError, match="No D-Bus session bus"):
        await item.start()


# --- FU1-S2 (a)-(e): the dbusmenu calls GNOME makes besides GetLayout ---


def rows(layout: dict) -> dict[int, dict]:
    """Every item below the root of a plain layout: id to its properties."""
    found = {}
    for child in layout["children"]:
        found[child["id"]] = child["props"]
        found.update(rows(child))
    return found


async def has_owner(bus: MessageBus, name: str) -> bool:
    reply = await bus.call(
        Message(
            destination="org.freedesktop.DBus",
            path="/org/freedesktop/DBus",
            interface="org.freedesktop.DBus",
            member="NameHasOwner",
            signature="s",
            body=[name],
        )
    )
    return reply.body[0]


@pytest.mark.asyncio
async def test_fu1_a_group_properties_match_the_layout(fake_watcher, tray, client):
    item = await tray()
    item.set_menu(_sample_menu())
    _, layout = await get_layout(client, GNOME_PROPS)
    auto = next(c for c in layout["children"] if c["props"].get("label") == "Auto-switch")
    menu = await proxy(client, sni.MENU_PATH, MENU_IFACE)

    groups = await menu.call_get_group_properties([auto["id"]], [])

    got = [[i, {k: v.value for k, v in props.items()}] for i, props in groups]
    assert got == [[auto["id"], auto["props"]]]
    assert got[0][1]["label"] == "Auto-switch"
    assert got[0][1]["enabled"] is True
    assert got[0][1]["toggle-state"] == 1


@pytest.mark.asyncio
async def test_fu1_b_about_to_show_asks_for_no_relayout(fake_watcher, tray, client):
    item = await tray()
    item.set_menu(_sample_menu())
    menu = await proxy(client, sni.MENU_PATH, MENU_IFACE)

    assert await menu.call_about_to_show(0) is False


@pytest.mark.asyncio
async def test_fu1_c_get_property_returns_the_label(fake_watcher, tray, client):
    item = await tray()
    item.set_menu(_sample_menu())
    _, layout = await get_layout(client, GNOME_PROPS)
    menu = await proxy(client, sni.MENU_PATH, MENU_IFACE)

    label = await menu.call_get_property(id_of(layout, "Info row"), "label")

    assert label.value == "Info row"


@pytest.mark.asyncio
async def test_fu1_d_layout_stops_at_the_depth_asked(fake_watcher, tray, client):
    item = await tray()
    item.set_menu(_sample_menu())
    menu = await proxy(client, sni.MENU_PATH, MENU_IFACE)

    _, root = await menu.call_get_layout(0, 0, [])
    _, top = await menu.call_get_layout(0, 1, [])

    assert plain(root) == {"id": 0, "props": {"children-display": "submenu"}, "children": []}
    top = plain(top)
    assert [c["props"]["label"] for c in top["children"]] == [
        "Auto-switch", "", "Settings", "a__b_c@x", "Info row",
    ]
    assert [c["children"] for c in top["children"]] == [[], [], [], [], []]


@pytest.mark.asyncio
async def test_fu1_e_close_gives_up_the_bus_names(fake_watcher, tray, client):
    item = await tray()
    assert await has_owner(client, item_name())

    item.close()

    async def released() -> bool:
        return not (
            await has_owner(client, item_name()) or await has_owner(client, sni.INSTANCE_NAME)
        )

    await until(released)


# --- FU1-S2 (f): ids of rows without an action ---


def _shaped_menu(build: int, history: int) -> tuple[MenuNode, ...]:
    """A row, a separator, the history, a submenu and a toggle. Every row without
    an action gets a new label on each build, as the tray's health row and
    switch history do."""
    return (
        MenuNode(label=f"health {build}"),
        SEPARATOR,
        *(MenuNode(label=f"switch {build}.{n}") for n in range(history)),
        MenuNode(
            label=f"Settings {build}",
            children=(MenuNode(label=f"child {build}"),),
        ),
        MenuNode(label=f"toggle {build}", checked=build % 2 == 0),
    )


def _shape(props: dict) -> dict:
    """The properties that pick the widget GNOME builds for an id
    (dbusMenu.js:590-592)."""
    return {k: props[k] for k in ("type", "children-display", "toggle-type") if k in props}


@pytest.mark.asyncio
async def test_fu1_f_ids_are_bounded_and_never_change_shape(fake_watcher, tray, client):
    item = await tray()
    layouts = []
    for build in range(50):
        item.set_menu(_shaped_menu(build, history=min(build + 1, 3)))
        _, layout = await get_layout(client, GNOME_PROPS)
        layouts.append(rows(layout))

    assert layouts[49][max(layouts[49])] == {
        "label": "toggle 49",
        "enabled": False,
        "toggle-type": "checkmark",
        "toggle-state": 0,
    }
    assert max(layouts[49]) == max(layouts[2])
    for before, after in zip(layouts, layouts[1:]):
        for item_id in before.keys() & after.keys():
            assert _shape(before[item_id]) == _shape(after[item_id]), item_id
