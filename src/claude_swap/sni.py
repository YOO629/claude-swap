"""The tray icon on a Linux desktop: a StatusNotifierItem with a dbusmenu menu.

This module is the D-Bus boundary of the Linux tray and the only one that
imports dbus-fast. It knows nothing about accounts: the caller hands it a label,
an icon name and a menu of `MenuNode` trees, and gets each clicked node's
`action` back through `on_click`.

The host it targets is GNOME Shell's AppIndicator extension
(`ubuntu-appindicators@ubuntu.com`, the version for shell 45-50):

- The label is the Ayatana extension property `XAyatanaLabel`; the host
  refreshes it from the `XAyatanaNewLabel(ss)` signal (appIndicator.js:748-751).
- The host's menu client asks `GetLayout` only for `type` and
  `children-display` (dbusMenu.js:354-355), applies every property that comes
  back to an item id it already knows and fetches nothing more for it
  (:393, :420). So `GetLayout` here returns every property of every item,
  whatever is asked, and ids stay stable per action: a click on a menu opened
  before a rebuild still reaches the action its row showed.
- Menu labels lose the first underscore that precedes a non-underscore
  character (dbusMenu.js:742), which `escape_label` undoes.

Specs: https://www.freedesktop.org/wiki/Specifications/StatusNotifierItem/StatusNotifierItem/
and https://github.com/AyatanaIndicators/libdbusmenu/blob/master/libdbusmenu-glib/dbus-menu.xml.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from typing import Any

from dbus_fast import (
    DBusError,
    ErrorType,
    Message,
    MessageType,
    NameFlag,
    PropertyAccess,
    RequestNameReply,
    Variant,
)
from dbus_fast.aio import MessageBus
from dbus_fast.errors import AuthError, InvalidAddressError
from dbus_fast.service import ServiceInterface, dbus_method, dbus_property, dbus_signal

from claude_swap.exceptions import ClaudeSwitchError

_logger = logging.getLogger("claude-swap")

ITEM_PATH = "/StatusNotifierItem"
MENU_PATH = "/MenuBar"
WATCHER_NAME = "org.kde.StatusNotifierWatcher"
WATCHER_PATH = "/StatusNotifierWatcher"
INSTANCE_NAME = "io.github.claude_swap.Tray"

_ITEM_IFACE = "org.kde.StatusNotifierItem"
_MENU_IFACE = "com.canonical.dbusmenu"
_NOTIFY_NAME = "org.freedesktop.Notifications"
_NOTIFY_PATH = "/org/freedesktop/Notifications"
_DBUS_NAME = "org.freedesktop.DBus"
_DBUS_PATH = "/org/freedesktop/DBus"
_WATCHER_OWNER_MATCH = (
    "type='signal',interface='org.freedesktop.DBus',"
    f"member='NameOwnerChanged',arg0='{WATCHER_NAME}'"
)
_ROOT_ID = 0
_LAYOUT_SIG = "(ia{sv}av)"


@dataclass(frozen=True)
class MenuNode:
    """One menu row. `checked=None` draws no checkmark; `action=None` greys it out
    unless it opens a submenu."""

    label: str = ""
    action: Hashable | None = None
    checked: bool | None = None
    children: tuple[MenuNode, ...] = ()
    separator: bool = False


SEPARATOR = MenuNode(separator=True)


def escape_label(text: str) -> str:
    """Doubles the underscore of the first `_X` pair, and only that one.

    GNOME's AppIndicator extension (shell 45-50) strips exactly that underscore
    as a mnemonic marker, `.replace(/_([^_])/, '$1')` with no `g` flag
    (dbusMenu.js:742), so the row then shows `text` as given. The spec's rule,
    doubling every underscore, would show `a_b__c` there for `a_b_c`.
    """
    return re.sub(r"_(?=[^_])", "__", text, count=1)


class MenuLayout:
    """The menu as dbusmenu layouts, with ids that live as long as the process.

    A node with an action is keyed by that action; any other node by its path
    from the root, each step an index plus the row's shape, never its label.
    Each key gets its id once and no id is ever reused, so a rebuild that moves
    or relabels an action keeps its id, a relabel keeps any row's id, and the
    ids stay bounded.

    GNOME sets only the properties it is sent on an id it knows and keeps the
    widget it chose from `children-display` and `type` (dbusMenu.js:391-394,
    :590-592), so an id never passes between a separator, a submenu, a toggle
    and a plain row.
    """

    def __init__(self) -> None:
        self.revision = 0
        self._nodes: tuple[MenuNode, ...] = ()
        self._ids: dict[tuple, int] = {}
        self._items: dict[int, MenuNode] = {}
        self._children: dict[int, tuple[int, ...]] = {_ROOT_ID: ()}

    def set(self, nodes: Iterable[MenuNode]) -> bool:
        """Takes a new menu; True, with the revision one higher, if it changed."""
        nodes = tuple(nodes)
        if nodes == self._nodes:
            return False
        self._nodes = nodes
        self._items = {}
        self._children = {}
        self._children[_ROOT_ID] = self._place(nodes, ())
        self.revision += 1
        return True

    def _place(self, nodes: tuple[MenuNode, ...], parent: tuple) -> tuple[int, ...]:
        ids = []
        for index, node in enumerate(nodes):
            path = (
                *parent,
                (index, node.separator, bool(node.children), node.checked is not None),
            )
            key = ("a", node.action) if node.action is not None else ("p", path)
            item_id = self._ids.setdefault(key, len(self._ids) + 1)
            self._items[item_id] = node
            self._children[item_id] = self._place(node.children, path)
            ids.append(item_id)
        return tuple(ids)

    def knows(self, item_id: int) -> bool:
        return item_id == _ROOT_ID or item_id in self._items

    def layout(self, parent_id: int, depth: int) -> list:
        """The `(ia{sv}av)` tree under `parent_id`; a depth of -1 is the whole tree.

        Raises KeyError for an id the current menu does not have.
        """
        children = []
        if depth != 0:
            children = [
                Variant(_LAYOUT_SIG, self.layout(child, depth - 1))
                for child in self._children[parent_id]
            ]
        return [parent_id, self.props_of(parent_id), children]

    def props_of(self, item_id: int) -> dict[str, Variant]:
        """Every property of one item; raises KeyError for an unknown id."""
        if item_id == _ROOT_ID:
            return {"children-display": Variant("s", "submenu")}
        return self.props(self._items[item_id])

    @staticmethod
    def props(node: MenuNode) -> dict[str, Variant]:
        props = {
            "label": Variant("s", escape_label(node.label)),
            "enabled": Variant("b", node.action is not None or bool(node.children)),
        }
        if node.separator:
            props["type"] = Variant("s", "separator")
        if node.checked is not None:
            props["toggle-type"] = Variant("s", "checkmark")
            props["toggle-state"] = Variant("i", int(node.checked))
        if node.children:
            props["children-display"] = Variant("s", "submenu")
        return props

    def action_for(self, item_id: int) -> Hashable | None:
        node = self._items.get(item_id)
        return node.action if node is not None else None


class _ItemInterface(ServiceInterface):
    """`org.kde.StatusNotifierItem`. The icon stays Active in every state."""

    def __init__(self, tray: TrayItem) -> None:
        super().__init__(_ITEM_IFACE)
        self._tray = tray

    @dbus_property(access=PropertyAccess.READ)
    def Category(self) -> "s":  # noqa: N802, F821
        return "ApplicationStatus"

    @dbus_property(access=PropertyAccess.READ)
    def Id(self) -> "s":  # noqa: N802, F821
        return self._tray.item_id

    @dbus_property(access=PropertyAccess.READ)
    def Title(self) -> "s":  # noqa: N802, F821
        return self._tray.title

    @dbus_property(access=PropertyAccess.READ)
    def Status(self) -> "s":  # noqa: N802, F821
        return "Active"

    @dbus_property(access=PropertyAccess.READ)
    def IconName(self) -> "s":  # noqa: N802, F821
        return self._tray.icon_name

    @dbus_property(access=PropertyAccess.READ)
    def IconThemePath(self) -> "s":  # noqa: N802, F821
        return ""

    @dbus_property(access=PropertyAccess.READ)
    def ItemIsMenu(self) -> "b":  # noqa: N802, F821
        return True

    @dbus_property(access=PropertyAccess.READ)
    def Menu(self) -> "o":  # noqa: N802, F821
        return MENU_PATH

    @dbus_property(access=PropertyAccess.READ)
    def XAyatanaLabel(self) -> "s":  # noqa: N802, F821
        return self._tray.label

    @dbus_property(access=PropertyAccess.READ)
    def XAyatanaLabelGuide(self) -> "s":  # noqa: N802, F821
        return ""

    # The menu is the only interaction, so the pointer methods do nothing.
    @dbus_method()
    def Activate(self, x: "i", y: "i"):  # noqa: N802, F821
        pass

    @dbus_method()
    def SecondaryActivate(self, x: "i", y: "i"):  # noqa: N802, F821
        pass

    @dbus_method()
    def ContextMenu(self, x: "i", y: "i"):  # noqa: N802, F821
        pass

    @dbus_method()
    def Scroll(self, delta: "i", orientation: "s"):  # noqa: N802, F821
        pass

    @dbus_signal()
    def NewTitle(self):  # noqa: N802
        pass

    @dbus_signal()
    def NewIcon(self):  # noqa: N802
        pass

    @dbus_signal()
    def NewStatus(self, status) -> "s":  # noqa: N802, F821
        return status

    @dbus_signal()
    def XAyatanaNewLabel(self, label, guide) -> "ss":  # noqa: N802, F821
        return [label, guide]


class _MenuInterface(ServiceInterface):
    """`com.canonical.dbusmenu` over the tray's `MenuLayout`."""

    def __init__(self, tray: TrayItem) -> None:
        super().__init__(_MENU_IFACE)
        self._tray = tray

    @dbus_property(access=PropertyAccess.READ)
    def Version(self) -> "u":  # noqa: N802, F821
        return 3

    @dbus_property(access=PropertyAccess.READ)
    def TextDirection(self) -> "s":  # noqa: N802, F821
        return "ltr"

    @dbus_property(access=PropertyAccess.READ)
    def Status(self) -> "s":  # noqa: N802, F821
        return "normal"

    @dbus_property(access=PropertyAccess.READ)
    def IconThemePath(self) -> "as":  # noqa: N802, F821
        return []

    @dbus_method()
    def GetLayout(  # noqa: N802
        self, parent_id: "i", recursion_depth: "i", property_names: "as"  # noqa: F821
    ) -> "u(ia{sv}av)":  # noqa: F722
        # property_names is ignored on purpose: see the module docstring.
        menu = self._tray.menu
        if not menu.knows(parent_id):
            raise DBusError(ErrorType.INVALID_ARGS, f"unknown menu id {parent_id}")
        return [menu.revision, menu.layout(parent_id, recursion_depth)]

    @dbus_method()
    def GetGroupProperties(  # noqa: N802
        self, ids: "ai", property_names: "as"  # noqa: F821
    ) -> "a(ia{sv})":  # noqa: F722
        menu = self._tray.menu
        return [[i, menu.props_of(i)] for i in ids if menu.knows(i)]

    @dbus_method()
    def GetProperty(self, id: "i", name: "s") -> "v":  # noqa: N802, A002, F821
        menu = self._tray.menu
        props = menu.props_of(id) if menu.knows(id) else {}
        if name not in props:
            raise DBusError(ErrorType.INVALID_ARGS, f"no property {name} on id {id}")
        return props[name]

    @dbus_method()
    def Event(  # noqa: N802
        self, id: "i", event_id: "s", data: "v", timestamp: "u"  # noqa: A002, F821
    ):
        self._tray._event(id, event_id)

    @dbus_method()
    def EventGroup(self, events: "a(isvu)") -> "ai":  # noqa: N802, F722
        unknown = []
        for item_id, event_id, _data, _timestamp in events:
            if self._tray.menu.knows(item_id):
                self._tray._event(item_id, event_id)
            else:
                unknown.append(item_id)
        return unknown

    @dbus_method()
    def AboutToShow(self, id: "i") -> "b":  # noqa: N802, A002, F821
        return False

    @dbus_method()
    def AboutToShowGroup(self, ids: "ai") -> "aiai":  # noqa: N802, F821
        return [[], [i for i in ids if not self._tray.menu.knows(i)]]

    @dbus_signal()
    def LayoutUpdated(self, revision, parent) -> "ui":  # noqa: N802, F821
        return [revision, parent]

    @dbus_signal()
    def ItemsPropertiesUpdated(self, updated, removed) -> "a(ia{sv})a(ias)":  # noqa: N802, F722
        return [updated, removed]


class TrayItem:
    """The tray icon, its text label and its menu on the session bus.

    Call every method from the asyncio loop that ran `start()`.
    """

    def __init__(
        self,
        *,
        item_id: str,
        title: str,
        icon_name: str,
        on_click: Callable[[Hashable], Any],
        bus_address: str | None = None,
    ) -> None:
        self.item_id = item_id
        self.title = title
        self.icon_name = icon_name
        self.label = ""
        self.menu = MenuLayout()
        self._on_click = on_click
        self._bus_address = bus_address
        self._bus: MessageBus | None = None
        self._bus_name = f"org.kde.StatusNotifierItem-{os.getpid()}-1"
        self._item = _ItemInterface(self)
        self._menu = _MenuInterface(self)
        self._tasks: set[asyncio.Task] = set()

    async def start(self) -> None:
        """Connects, claims the single-instance name and registers with the host.

        A missing host is not an error: the item registers whenever
        `org.kde.StatusNotifierWatcher` gets an owner, so it also comes back
        after the host restarts.
        """
        try:
            bus = await MessageBus(bus_address=self._bus_address).connect()
        except (OSError, InvalidAddressError, AuthError) as exc:
            raise ClaudeSwitchError(
                f"No D-Bus session bus: {exc}. The tray needs a graphical login session."
            ) from exc
        reply = await bus.request_name(INSTANCE_NAME, NameFlag.DO_NOT_QUEUE)
        if reply is not RequestNameReply.PRIMARY_OWNER:
            bus.disconnect()
            raise ClaudeSwitchError(
                f"The tray is already running (another process owns {INSTANCE_NAME}). "
                "Quit it from its menu or run 'cswap menubar --uninstall-service'."
            )
        self._bus = bus
        await bus.request_name(self._bus_name)
        bus.export(ITEM_PATH, self._item)
        bus.export(MENU_PATH, self._menu)
        bus.add_message_handler(self._on_message)
        await self._call(_DBUS_NAME, _DBUS_PATH, _DBUS_NAME, "AddMatch", "s", [_WATCHER_OWNER_MATCH])
        await self._register()

    async def _call(
        self, destination: str, path: str, interface: str, member: str, signature: str, body: list
    ) -> Message:
        """One method call; an error reply raises DBusError."""
        reply = await self._bus.call(
            Message(
                destination=destination,
                path=path,
                interface=interface,
                member=member,
                signature=signature,
                body=body,
            )
        )
        if reply.message_type is MessageType.ERROR:
            text = reply.body[0] if reply.body else ""
            raise DBusError(reply.error_name or ErrorType.FAILED, text)
        return reply

    async def _register(self) -> None:
        try:
            await self._call(
                WATCHER_NAME, WATCHER_PATH, WATCHER_NAME,
                "RegisterStatusNotifierItem", "s", [self._bus_name],
            )
        except DBusError:
            _logger.info("no tray host on the session bus yet; waiting for one")

    def _on_message(self, msg: Message) -> None:
        if (
            msg.message_type is MessageType.SIGNAL
            and msg.interface == _DBUS_NAME
            and msg.member == "NameOwnerChanged"
            and msg.body[0] == WATCHER_NAME
            and msg.body[2]
        ):
            task = asyncio.get_running_loop().create_task(self._register())
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    def _event(self, item_id: int, event_id: str) -> None:
        if event_id != "clicked":
            return
        action = self.menu.action_for(item_id)
        if action is not None:
            self._on_click(action)

    def set_label(self, text: str) -> None:
        if text == self.label:
            return
        self.label = text
        self._item.XAyatanaNewLabel(text, "")

    def set_icon(self, name: str) -> None:
        if name == self.icon_name:
            return
        self.icon_name = name
        self._item.NewIcon()

    def set_menu(self, nodes: Iterable[MenuNode]) -> None:
        if self.menu.set(nodes):
            self._menu.LayoutUpdated(self.menu.revision, _ROOT_ID)

    async def notify(self, summary: str, body: str) -> None:
        """A desktop notification; a missing notification server is not an error."""
        try:
            await self._call(
                _NOTIFY_NAME, _NOTIFY_PATH, _NOTIFY_NAME, "Notify", "susssasa{sv}i",
                ["claude-swap", 0, "", summary, body, [], {}, -1],
            )
        except (DBusError, OSError) as exc:
            _logger.debug("desktop notification not shown: %s", exc)

    async def wait_disconnected(self) -> None:
        """Returns once the bus connection is gone, for whatever reason."""
        try:
            await self._bus.wait_for_disconnect()
        except Exception as exc:  # dbus-fast raises the reason the bus went away
            _logger.info("lost the D-Bus session bus: %s", exc)

    def close(self) -> None:
        for task in self._tasks:
            task.cancel()
        if self._bus is not None:
            self._bus.disconnect()
            self._bus = None
