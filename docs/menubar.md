# Menu bar app (macOS) and tray icon (Linux): how they run

Reference for `cswap menubar`. Installing it and everyday use are in the [README](../README.md#menu-bar-macos).

## Lifecycle

`cswap menubar` hands the menu bar to launchd and returns: it keeps running after you close the terminal, comes back at login and is restarted if it crashes. Running the command again only tells you it is already up. *Quit* in the menu stops it until the next login. *Settings → Start at login* turns the login start off, after which `cswap menubar` runs it for the current session only. `cswap menubar --uninstall-service` removes it altogether, and `cswap menubar --foreground` runs it attached to the terminal instead, for debugging.

```bash
cswap menubar --service-status      # running? pid? starts at login? auto-switch on?
cswap menubar --install-service     # register the login start again and restart it now
cswap menubar --uninstall-service   # stop it and remove the LaunchAgent
cswap menubar --foreground          # run attached to this terminal, for debugging
```

## Auto-switch

Enable *Settings → Auto-switch accounts* to run the same engine as [`cswap auto`](../README.md#automatic-switching) in the background; it shares the `autoswitch.*` settings, so the menu bar and CLI stay in sync. Off until you turn it on: `cswap menubar --auto-switch` turns it on from the terminal (`--no-auto-switch` off), and both that command and `--service-status` say which it is. The menu's first row says whether auto-switch is running, off, or stopped (click it to restart) and when usage was last refreshed; the title carries a ⚠ while a stopped engine waits for that click.

Open Claude Code sessions can pause after a switch until you answer Claude Code's account prompt; [Running alongside Claude Code](auto-switch.md#running-alongside-claude-code) has the setting that lets them carry on.

## The wrapper app

`cswap menubar` runs from a small wrapper app, `/Applications/claude-swap Menubar.app`, that it builds (and refreshes after upgrades) on every start. The wrapper gives it the bundle identifier `com.claude-swap.menubar`, which menu bar managers (Dimble, Ice, Bartender, SaneBar) need to list, hide and order the icon. If `/Applications` is not writable the bundle lands in the data directory with a one-line warning; there, the first time a manager hides anything the icon goes down with it. Set `CLAUDE_SWAP_NO_BUNDLE=1` to run in the plain interpreter instead.

## Files

The plist lives at `~/Library/LaunchAgents/com.cswap.menubar.plist` while Start at login is on and in the data directory while it is off; logs go to `~/Library/Logs/com.cswap.menubar.{log,err}`.

## Upgrades

`cswap upgrade` restarts a running menu bar when the build changed; after an upgrade made some other way, the next `cswap menubar` notices the old build and restarts it.

## Environment

The service follows the `CLAUDE_CONFIG_DIR`, `CLAUDE_SECURESTORAGE_CONFIG_DIR` and `XDG_DATA_HOME` of the shell that set it up, and `--install-service` from a shell in another profile says what moved.

## Login Items & Extensions

If you switched it off under System Settings → General → Login Items & Extensions → Allow in the Background, `cswap menubar` still starts it when you ask, but says that macOS will not start it at login until you turn that back on.

## Linux

On Linux, `cswap menubar` puts a tray icon with a text label in the top bar. It needs a StatusNotifierItem host, such as Ubuntu's AppIndicator extension, and the `menubar` extra, which brings `dbus-fast` instead of rumps.

- **Service.** The systemd user unit `cswap-menubar.service` runs it under `graphical-session.target`, so it starts with your desktop login. *Quit* stops it until the next login, and a crash restarts it. The service flags above work the same way.
- **Auto-switch** runs only while a Claude Code session is open, or while a session record cannot be read. Otherwise the label starts with `idle`, the icon shows pause, and usage is read from the local store only.
- **Menu.** The same as on macOS, without *Remove account* and *From setup-token*; use `cswap remove` and `cswap add --token` for those. *Sign in to another account…* opens your default terminal through `xdg-terminal-exec`.
- **First run.** Run the first `cswap menubar` from a plain terminal, not from a Claude Code shell: the unit keeps the proxy variables of the shell that set it up.
- **Purge and upgrade.** `cswap purge` removes the unit, and `cswap upgrade` restarts a running tray onto the new build.
- **Logs** are in `journalctl --user -u cswap-menubar` and `claude-swap.log`.
