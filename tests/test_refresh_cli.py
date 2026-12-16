"""`cswap refresh`: sign in again to every saved account, one at a time.

The walk is driven through `cli.main()`. The sign-in itself (`signin.run`)
and the person's answers (`input`) are replaced; the switcher, the slots and
the live login are real, under `temp_home`.
"""
from __future__ import annotations

import dataclasses
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from claude_swap import cli, signin
from claude_swap.models import Platform
from claude_swap.switcher import KEYRING_SERVICE, ClaudeAccountSwitcher
from tests.test_login_account import A, B, C, _creds, _sign_in, _switcher


@pytest.fixture(autouse=True)
def code_input(monkeypatch):
    """A terminal to paste the code into, whatever the test runner's own
    standard input is."""
    monkeypatch.setattr(signin, "require_code_input", lambda: None)


class _Terminal:
    """The person at the terminal: each prompt is shown, then the next answer
    is typed, as it would read on screen. An exception class as an answer is
    raised instead (Ctrl-C, Ctrl-D)."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.prompts: list[str] = []

    def __call__(self, prompt: str = "") -> str:
        self.prompts.append(prompt)
        print(prompt, end="")
        answer = self.answers.pop(0)
        if isinstance(answer, type) and issubclass(answer, BaseException):
            raise answer
        print(answer)
        return answer


def _refresh(capsys, answers, sign_in=None, argv=("refresh",)):
    """Run `cswap <argv>`; returns (exit code, stdout, stderr, run, terminal).

    ``sign_in`` is `signin.run`'s side effect: a list of results or a
    function."""
    terminal = _Terminal(answers)
    with patch("os.geteuid", return_value=1000, create=True), \
         patch.object(sys, "argv", ["claude-swap", *argv]), \
         patch("builtins.input", side_effect=terminal), \
         patch("claude_swap.signin.run", side_effect=sign_in) as run:
        code = 0
        try:
            cli.main()
        except SystemExit as e:
            code = e.code or 0
    captured = capsys.readouterr()
    return code, captured.out, captured.err, run, terminal


def _slot(s: ClaudeAccountSwitcher, num: str) -> str:
    email = s._get_sequence_data()["accounts"][num]["email"]
    return s._read_account_credentials(num, email)


def _creds_expiring(tag: str, seconds: float) -> str:
    data = json.loads(_creds(tag))
    data["claudeAiOauth"]["refreshTokenExpiresAt"] = int((time.time() + seconds) * 1000)
    return json.dumps(data)


def _three(temp_home: Path) -> ClaudeAccountSwitcher:
    s = _switcher(temp_home, stored=((1, A), (2, B), (3, C)))
    s._write_credentials(_creds("old1"))
    return s


def test_every_account_is_signed_in_again_in_slot_order(temp_home: Path, capsys):
    s = _three(temp_home)

    code, out, _, run, _ = _refresh(
        capsys, ["", "", ""],
        [_sign_in(*A, tag="n1"), _sign_in(*B, tag="n2"), _sign_in(*C, tag="n3")],
    )

    assert code == 0
    assert [c.kwargs["email"] for c in run.call_args_list] == [
        "a@example.com", "b@example.com", "c@example.com",
    ]
    for num in ("1", "2", "3"):
        assert _slot(s, num) == _creds(f"n{num}")
    assert s._read_active_credentials().value == _creds("n1")
    assert s._get_sequence_data()["activeAccountNumber"] == 1
    for header in ("[1/3]", "[2/3]", "[3/3]"):
        assert header in out
    assert out.count("Refreshed Account") == 3
    assert "Done: 3 refreshed." in out


def test_a_live_login_that_cannot_be_written_counts_as_refreshed_without_a_retry(
    temp_home: Path, capsys
):
    """The new login is in the slot; only Claude Code's own copy was not
    rewritten. The error says what to run, and a second sign-in would not
    help."""
    s = _switcher(temp_home, stored=((1, A), (2, B)))
    s._write_credentials(_creds("old1"))

    with patch.object(
        ClaudeAccountSwitcher, "_write_credentials", side_effect=OSError("disk full")
    ):
        code, out, err, run, terminal = _refresh(
            capsys, ["", "s"], [_sign_in(*A, tag="n1")]
        )

    assert code == 0
    assert run.call_count == 1
    assert _slot(s, "1") == _creds("n1")
    assert "disk full" in out + err
    assert "cswap switch 1 --force" in out + err
    assert len(terminal.prompts) == 2
    assert not any(p.startswith("Enter = try again") for p in terminal.prompts)
    assert "Done: 1 refreshed, 1 skipped." in out


def test_the_walk_makes_no_switch(temp_home: Path, capsys):
    s = _three(temp_home)
    live_config = s._get_claude_config_path().read_bytes()

    code, out, _, _, _ = _refresh(capsys, ["s", "", "s"], [_sign_in(*B, tag="n2")])

    assert code == 0
    assert _slot(s, "2") == _creds("n2")
    assert _slot(s, "1") == _creds("old1")
    assert _slot(s, "3") == _creds("old3")
    assert s._read_active_credentials().value == _creds("old1")
    assert s._get_claude_config_path().read_bytes() == live_config
    assert s._get_sequence_data()["activeAccountNumber"] == 1
    assert "Done: 1 refreshed, 2 skipped." in out


def test_q_stops_the_walk_and_counts_the_rest_as_not_reached(
    temp_home: Path, capsys
):
    s = _three(temp_home)

    code, out, _, run, _ = _refresh(capsys, ["s", "q"])

    assert code == 0
    run.assert_not_called()
    for num in ("1", "2", "3"):
        assert _slot(s, num) == _creds(f"old{num}")
    assert "Done: 1 skipped, 2 not reached." in out


def test_a_cancelled_sign_in_offers_a_retry(temp_home: Path, capsys):
    s = _switcher(temp_home, stored=((1, A), (2, B)))

    code, out, _, run, terminal = _refresh(
        capsys, ["s", "", ""], [None, _sign_in(*B, tag="n2")]
    )

    assert code == 0
    assert run.call_count == 2
    cancelled = out.index("Sign-in cancelled")
    assert out.index("Enter = try again", cancelled) > cancelled
    assert terminal.prompts[2].startswith("Enter = try again")
    assert _slot(s, "2") == _creds("n2")
    assert "Done: 1 refreshed, 1 skipped." in out


def test_a_sign_in_as_another_account_changes_nothing_and_offers_a_retry(
    temp_home: Path, capsys
):
    s = _switcher(temp_home, stored=((1, A), (2, B)))

    code, out, err, _, terminal = _refresh(capsys, ["s", "", "s"], [_sign_in(*C)])

    assert code == 0
    shown = out + err
    assert "but Account 2 is b@example.com" in shown
    assert "Nothing was changed" in shown
    assert terminal.prompts[2].startswith("Enter = try again")
    assert _slot(s, "2") == _creds("old2")
    assert "Done: 2 skipped." in out


def test_ctrl_c_at_the_prompt_stops_with_exit_130(temp_home: Path, capsys):
    s = _switcher(temp_home, stored=((1, A), (2, B)))

    code, out, _, run, _ = _refresh(capsys, [KeyboardInterrupt])

    assert code == 130
    run.assert_not_called()
    assert "Done: 2 not reached." in out
    assert "Operation cancelled" in out
    assert _slot(s, "1") == _creds("old1")
    assert _slot(s, "2") == _creds("old2")


def test_ctrl_c_during_the_browser_sign_in_cancels_only_that_sign_in(
    temp_home: Path, capsys
):
    """The real `signin.run`: Claude Code's child is interrupted."""
    s = _switcher(temp_home, stored=((1, A), (2, B)))
    terminal = _Terminal(["", "q"])

    with patch("os.geteuid", return_value=1000, create=True), \
         patch.object(sys, "argv", ["claude-swap", "refresh"]), \
         patch("builtins.input", side_effect=terminal), \
         patch.object(signin.shutil, "which", return_value="/opt/fake/claude"), \
         patch.object(signin.subprocess, "run", side_effect=KeyboardInterrupt):
        cli.main()

    out = capsys.readouterr().out
    cancelled = out.index("Sign-in cancelled. Nothing was changed.")
    assert out.index("Enter = try again", cancelled) > cancelled
    assert "Done: 2 not reached." in out
    assert _slot(s, "1") == _creds("old1")
    assert not signin.scratch_dir(s.backup_dir).exists()


def test_no_input_ends_the_walk_before_any_sign_in(temp_home: Path, capsys):
    _switcher(temp_home, stored=((1, A), (2, B)))

    code, out, _, run, _ = _refresh(capsys, [EOFError])

    assert code == 0
    run.assert_not_called()
    assert "Done: 2 not reached." in out


@pytest.mark.parametrize("initialized", [False, True])
def test_with_no_accounts_it_says_how_to_add_one(
    temp_home: Path, capsys, initialized
):
    if initialized:
        _switcher(temp_home, live=None, stored=())

    code, out, _, _, terminal = _refresh(capsys, [])

    assert code == 0
    assert "No accounts are saved yet. Add one with: cswap login" in out
    assert terminal.prompts == []


def test_a_slot_with_no_sign_in_is_named_and_passed_without_asking(
    temp_home: Path, capsys
):
    s = _switcher(temp_home, live=None, stored=())
    s.add_account_from_token("sk-ant-api03-key")
    s = _switcher(temp_home, live=None, stored=((2, B),))
    capsys.readouterr()

    code, out, _, _, terminal = _refresh(capsys, [""], [_sign_in(*B, tag="n2")])

    assert code == 0
    assert "no sign-in: Account 1 is an API key" in out
    assert len(terminal.prompts) == 1
    assert _slot(s, "2") == _creds("n2")
    assert "Done: 1 refreshed, 1 without sign-in." in out


def test_each_account_shows_its_login_expiry(temp_home: Path, capsys):
    s = _switcher(temp_home, stored=((1, A), (2, B)))
    expiring = _creds_expiring("old1", 3 * 86400)
    # Account 1 is the active one, whose login is read from the live store.
    s._write_account_credentials("1", "a@example.com", expiring)
    s._write_credentials(expiring)

    _, out, _, _, _ = _refresh(capsys, ["s", "s"])

    first, second = out.split("[2/2]")
    assert "login: expires" in first
    assert "in 2d" in first or "in 3d" in first
    assert "login: expiry unknown" in second


def test_a_refreshed_login_shows_its_new_expiry(temp_home: Path, capsys):
    _switcher(temp_home, stored=((1, A), (2, B)))
    new = dataclasses.replace(
        _sign_in(*A, tag="n1"), credentials=_creds_expiring("n1", 30 * 86400)
    )

    _, out, _, _, _ = _refresh(capsys, ["", "s"], [new])

    line = next(ln for ln in out.splitlines() if ln.startswith("Refreshed Account 1"))
    assert "Refreshed Account 1: login now expires" in line
    assert "in 29d" in line or "in 30d" in line


def test_a_disabled_account_is_included_and_marked(temp_home: Path, capsys):
    s = _switcher(temp_home, stored=((1, A), (2, B)))
    s.set_account_disabled("2", True)
    capsys.readouterr()

    _, out, _, _, _ = _refresh(capsys, ["s", ""], [_sign_in(*B, tag="n2")])

    header = next(ln for ln in out.splitlines() if ln.startswith("[2/2]"))
    assert "(disabled)" in header
    assert _slot(s, "2") == _creds("n2")


def test_an_unknown_answer_asks_again(temp_home: Path, capsys):
    _switcher(temp_home)

    _, out, _, run, _ = _refresh(capsys, ["x", "s"])

    assert out.count("Type Enter, s or q.") == 1
    run.assert_not_called()
    assert "Done: 1 skipped." in out


def test_a_switch_made_while_the_browser_is_open_is_respected(
    temp_home: Path, capsys
):
    """The tray switches to the account being signed in before the sign-in
    finishes: its slot and, now that it is live, the live login get the new
    login, and the switch stands."""
    s = _switcher(temp_home, stored=((1, A), (2, B)))
    s._write_credentials(_creds("old1"))

    def switch_then_return(*args, **kwargs):
        s.switch_to("2")
        return _sign_in(*B, tag="n2")

    code, out, _, _, _ = _refresh(capsys, ["s", ""], switch_then_return)

    assert code == 0
    assert _slot(s, "2") == _creds("n2")
    assert s._read_active_credentials().value == _creds("n2")
    assert s._get_sequence_data()["activeAccountNumber"] == 2
    assert "Refreshed Account 2" in out


def test_help_lists_refresh(temp_home: Path, capsys):
    code, out, _, _, _ = _refresh(capsys, [], argv=("help",))

    assert code == 0
    assert "refresh" in out


def test_refresh_takes_no_accounts(temp_home: Path, capsys):
    _switcher(temp_home, stored=((1, A), (2, B)))

    code, _, _, run, terminal = _refresh(capsys, [], argv=("refresh", "2"))

    assert code == 2
    assert terminal.prompts == []
    run.assert_not_called()


@pytest.mark.parametrize("at_terminal", [True, False])
@pytest.mark.parametrize("argv", [("login", "1"), ("refresh",)], ids=["login", "refresh"])
def test_on_macos_refresh_waits_for_the_keychain_window_as_login_does(
    temp_home: Path, capsys, monkeypatch, block_real_keychain, argv, at_terminal
):
    """A login saved by a version before 0.19 is moved out of the old Keychain
    service when the command starts. A person at a terminal is told macOS may
    ask for a password, and the read waits for the answer; anyone else is not
    told. Refresh follows the same rule as login."""
    monkeypatch.setattr(Platform, "detect", classmethod(lambda cls: Platform.MACOS))
    s = _switcher(temp_home)
    s._delete_account_credentials("1", "a@example.com")
    block_real_keychain.set_password(
        KEYRING_SERVICE, "account-1-a@example.com", _creds("old1")
    )
    for stream in (sys.stdin, sys.stderr):
        monkeypatch.setattr(stream, "isatty", lambda: at_terminal)

    _, _, err, _, _ = _refresh(capsys, ["q"], [None], argv=argv)

    assert ("Always Allow" in err) is at_terminal
    assert _slot(s, "1") == _creds("old1")
