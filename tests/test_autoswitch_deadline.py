"""Tests for the `deadline` auto-switch strategy (autoswitch.py).

Every reset offset counts from the fixed epoch `EPOCH` (the FakeClock start),
never from the current tick; time moves only through `h.clock.advance`.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from claude_swap import autoswitch, oauth, poll_policy
from claude_swap.autoswitch import NoSwitchEvent, PollEvent, SwitchEvent, TickOutcome
from claude_swap.json_output import USAGE_TOKEN_EXPIRED
from claude_swap.settings import AutoSwitchSettings
from claude_swap.usage_store import UsageEntry
from tests import test_autoswitch as base

EPOCH = 1_000_000.0
EMAILS = {1: "a@example.com", 2: "b@example.com", 3: "c@example.com"}


def _scoped(scoped: list[tuple[str, float, float]] | None) -> dict:
    if not scoped:
        return {}
    return {
        "scoped": [
            {"name": name, "pct": pct, "resets_at": base._iso_at(EPOCH + reset_in)}
            for name, pct, reset_in in scoped
        ]
    }


def _dlu(
    pct7: float,
    reset7_in: float,
    scoped: list[tuple[str, float, float]] | None = None,
) -> dict:
    """A row with no 5h window (an uncapped account, D-5)."""
    return {
        "seven_day": {"pct": pct7, "resets_at": base._iso_at(EPOCH + reset7_in)},
        **_scoped(scoped),
    }


def _dl(
    pct5: float,
    pct7: float,
    reset7_in: float,
    reset5_in: float | None = None,
    scoped: list[tuple[str, float, float]] | None = None,
) -> dict:
    """A row with a 5h window (a capped account); its reset only when given."""
    five: dict = {"pct": pct5}
    if reset5_in is not None:
        five["resets_at"] = base._iso_at(EPOCH + reset5_in)
    return {"five_hour": five, **_dlu(pct7, reset7_in, scoped)}


def _harness(
    temp_home: Path, n: int = 2, active: int = 1, **settings
) -> base.EngineHarness:
    h = base.EngineHarness(temp_home, **{"strategy": "deadline", **settings})
    # The first account seeded is the sequence's active one.
    for num in [active, *(k for k in range(1, n + 1) if k != active)]:
        h.seed(num, EMAILS[num])
    h.make_live(EMAILS[active], active)
    return h


def _holds(h: base.EngineHarness) -> list[NoSwitchEvent]:
    return [e for e in h.events if isinstance(e, NoSwitchEvent)]


def _reasons(h: base.EngineHarness) -> list[str]:
    return [e.reason for e in _holds(h)]


def _switches(h: base.EngineHarness) -> list[SwitchEvent]:
    return [e for e in h.events if isinstance(e, SwitchEvent)]


def _tick_switches_to(h: base.EngineHarness, usage: dict, num: int, trigger: str):
    h.events.clear()
    assert h.tick_with_usage(usage) is TickOutcome.SWITCHED, _reasons(h)
    assert h.active_number() == num
    assert [e.trigger for e in _switches(h)] == [trigger]


def _tick_holds(h: base.EngineHarness, usage: dict, num: int) -> list[str]:
    h.events.clear()
    assert h.tick_with_usage(usage) is TickOutcome.NO_ACTION, [
        (type(e).__name__, getattr(e, "reason", None)) for e in h.events
    ]
    assert h.active_number() == num
    return _reasons(h)


def _blind(age_s: float) -> UsageEntry:
    """Account 1's reading while a 429 keeps it from being refreshed."""
    return UsageEntry(
        last_good=_dl(10, 40, 72000),
        fetched_at=EPOCH - 900,
        age_s=age_s,
        consecutive_failures=3,
        last_error="http-429",
        backoff_until=EPOCH + 3000,
        trust_extended=True,
    )


def _recording_collector(h, stored: dict, fresh: dict, calls: list[set[str]]):
    """Serve `fresh` only to the two-phase refetch of accounts 1 and 2."""

    def collect(fetch=None, **_kwargs):
        calls.append(set(fetch or ()))
        view = fresh if set(fetch or ()) == {"1", "2"} else stored
        return {num: base._entry_for(v, h.clock.now) for num, v in view.items()}

    return collect


# -- pure helpers ---------------------------------------------------------------


class TestDeadlineHelpers:
    def test_u1_weekly_ceiling_is_derived_from_the_threshold(self):
        ceiling = autoswitch._weekly_deadline_ceiling
        assert ceiling(90.0) == 98.0
        assert ceiling(50.0) == 90.0
        assert ceiling(40.0) == 88.0
        assert ceiling(80.0) == 96.0

    def test_u2_an_account_without_a_5h_window_is_never_urgent(self):
        uncapped = _dlu(20, 3600)
        plan = autoswitch._deadline_plan(uncapped, 90.0, 98.0, EPOCH)
        assert plan.capped is False
        assert plan.must_start_by == plan.reset_7d
        assert plan.slack_s == 3600.0
        assert plan.urgent is False

        capped = autoswitch._deadline_plan(
            {**uncapped, "five_hour": {"pct": 0}}, 90.0, 98.0, EPOCH
        )
        assert capped.capped is True
        assert capped.rem_7d == 78.0
        assert capped.reset_7d - capped.must_start_by == 78000.0
        assert capped.urgent is True

    @pytest.mark.parametrize(
        ("pct5", "reset5_in", "burn_s"),
        [
            (0, None, 18000.0),
            (90, 10800, 28800.0),
            (45, 7200, 16200.0),
            (45, None, 27000.0),
        ],
    )
    def test_u3_capped_burn_follows_the_5h_cap(self, pct5, reset5_in, burn_s):
        plan = autoswitch._deadline_plan(
            _dl(pct5, 80, 518400, reset5_in), 90.0, 98.0, EPOCH
        )
        assert plan.reset_7d - plan.must_start_by == burn_s
        assert plan.urgent is False

    def test_u3_capped_plan_is_urgent_once_the_burn_outruns_the_reset(self):
        plan = autoswitch._deadline_plan(_dl(90, 80, 25200, 10800), 90.0, 98.0, EPOCH)
        assert plan.slack_s == 25200.0 - 28800.0
        assert plan.urgent is True

    @pytest.mark.parametrize(
        "row",
        [
            None,
            USAGE_TOKEN_EXPIRED,
            {"five_hour": {"pct": 0}},
            {"seven_day": {"pct": None, "resets_at": base._iso_at(EPOCH + 3600)}},
            {"seven_day": {"pct": "x", "resets_at": base._iso_at(EPOCH + 3600)}},
            {"seven_day": {"pct": 20}},
            {"seven_day": {"pct": 20, "resets_at": base._iso_at(EPOCH - 60)}},
        ],
        ids=["none", "sentinel", "no-7d", "pct-none", "pct-str", "no-reset", "past-reset"],
    )
    def test_u4_unplannable_rows_give_no_plan(self, row):
        assert autoswitch._deadline_plan(row, 90.0, 98.0, EPOCH) is None

    def test_u4_a_bool_weekly_pct_reads_as_one_point(self):
        row = {"seven_day": {"pct": True, "resets_at": base._iso_at(EPOCH + 3600)}}
        assert autoswitch._deadline_plan(row, 90.0, 98.0, EPOCH).rem_7d == 97.0

    @pytest.mark.parametrize(
        ("five_hour", "capped"),
        [
            ("absent", False),
            (None, False),
            ({"pct": None}, False),
            ({"pct": "x"}, False),
            ({"pct": True}, True),
            ({"pct": 0}, True),
        ],
    )
    def test_u4_capped_matches_the_window_view(self, five_hour, capped):
        row = _dlu(20, 3600)
        if five_hour != "absent":
            row["five_hour"] = five_hour
        plan = autoswitch._deadline_plan(row, 90.0, 98.0, EPOCH)
        assert plan.capped is capped
        assert plan.capped == any(
            label == "5h" for label, _, _ in oauth.relevant_windows(row)
        )

    @pytest.mark.parametrize(
        ("strategy", "weekly", "threshold", "expected"),
        [
            ("best", None, 90.0, None),
            ("best", 97.0, 90.0, 97.0),
            ("deadline", None, 90.0, 98.0),
            ("deadline", None, 80.0, 96.0),
            ("deadline", 95.0, 80.0, 95.0),
        ],
        ids=["best-unset", "best-set", "deadline-90", "deadline-80", "deadline-set"],
    )
    def test_u5_weekly_line(self, strategy, weekly, threshold, expected):
        settings = AutoSwitchSettings(strategy=strategy, weekly_threshold=weekly)
        assert autoswitch._weekly_line(settings, threshold) == expected

    @pytest.mark.parametrize(
        ("row", "over"),
        [
            (_dl(20, 95, 72000), False),
            (_dl(90, 93, 72000), True),
            (_dlu(98, 72000), True),
            (_dl(20, 50, 72000, scoped=[("Fable", 95, 72000)]), False),
            (_dl(20, 50, 72000, scoped=[("Fable", 98, 72000)]), True),
        ],
        ids=["7d-95", "5h-90", "uncapped-98", "fable-95", "fable-98"],
    )
    def test_u5_deadline_binding_reads_the_weekly_line(self, temp_home, row, over):
        h = base.EngineHarness(temp_home, strategy="deadline", model="Fable")
        assert h.engine._binding(row, h.settings, 90.0).over is over

    def test_u6_urgency_margin_is_one_movement_step_at_the_capped_rate(self):
        assert autoswitch._urgency_margin_s(90.0) == 1000.0
        assert autoswitch._urgency_margin_s(50.0) == 1800.0

    @pytest.mark.parametrize(
        ("row", "models", "expected"),
        [
            (_dl(0, 92, 72000), (), "release"),
            (_dl(0, 97, 72000), (), "release"),
            (_dl(87, 92, 72000), (), "release"),
            (_dl(88, 92, 72000), (), "hold"),
            (_dl(89.5, 92, 72000), (), "hold"),
            (_dl(10, 97.6, 72000), (), "hold"),
            (_dlu(97.6, 72000), (), "hold"),
            (_dlu(50, 72000), (), "legacy"),
            (_dlu(20, 72000, scoped=[("Fable", 89.5, 72000)]), ("Fable",), "legacy"),
            (_dlu(20, 72000, scoped=[("Fable", 89.5, 72000)]), (), "legacy"),
            (None, (), "legacy"),
            ("x", (), "legacy"),
            (_dlu(20, 72000, scoped=[("Fable", 97.5, 72000)]), ("Fable",), "hold"),
            (_dlu(20, 72000, scoped=[("Fable", 97.5, 72000)]), (), "legacy"),
            (_dlu(20, 72000, scoped=[("Fable", 97.0, 72000)]), ("Fable",), "legacy"),
        ],
        ids=[
            "5h-0", "7d-97", "5h-87", "5h-88", "5h-89.5", "7d-97.6",
            "uncapped-97.6", "uncapped-50", "fable-89.5", "fable-unconfigured",
            "none", "sentinel", "fable-97.5", "fable-97.5-unconfigured",
            "fable-97",
        ],
    )
    def test_u7_return_gate(self, row, models, expected):
        assert autoswitch._deadline_return_gate(row, 90.0, 98.0, models) == expected

    @pytest.mark.parametrize(
        ("row", "threshold", "room"),
        [
            (_dl(80, 95, 72000), 90.0, 10.0),
            (_dl(85, 50, 72000), 90.0, 5.0),
            (_dl(70, 50, 72000), 80.0, 10.0),
            (_dlu(95, 72000), 90.0, float("inf")),
            (None, 90.0, float("inf")),
        ],
        ids=["5h-80", "5h-85", "5h-70-at-80", "uncapped", "none"],
    )
    def test_u8_five_hour_room(self, row, threshold, room):
        assert autoswitch._five_hour_room(row, threshold) == room

    def test_p_u1_burn_uses_the_account_threshold(self):
        plan = autoswitch._deadline_plan(_dl(0, 40, 72000), 50.0, 90.0, EPOCH)
        assert plan.slack_s == -18000.0
        assert plan.urgent is True


# -- engine ---------------------------------------------------------------------


class TestDeadlineStrategy:
    @pytest.mark.parametrize("strategy", ["deadline", "consume-first"])
    def test_e1_weekly_window_runs_past_the_threshold(self, temp_home, strategy):
        h = _harness(temp_home, strategy=strategy)
        usage = {"1": _dl(30, 95, 72000), "2": _dl(10, 40, 360000)}
        if strategy == "consume-first":
            _tick_switches_to(h, usage, 2, "proactive")
            return
        assert _tick_holds(h, usage, 1) == ["already-consuming-soonest"]
        assert "98%" in _holds(h)[0].detail

    def test_e2_no_time_zone_gates_the_98_stop(self, temp_home):
        # Six days from reset, the weekly window still runs past 90. The peer
        # resets later still, so no nudge qualifies either.
        h = _harness(temp_home)
        usage = {"1": _dl(30, 95, 518400), "2": _dl(10, 40, 604800)}
        assert _tick_holds(h, usage, 1) == ["already-consuming-soonest"]

    def test_e3_weekly_98_leaves(self, temp_home):
        h = _harness(temp_home)
        _tick_switches_to(
            h, {"1": _dl(30, 98, 72000), "2": _dl(10, 40, 360000)}, 2, "proactive"
        )

    def test_e4_5h_keeps_the_threshold(self, temp_home):
        h = _harness(temp_home)
        _tick_switches_to(
            h, {"1": _dl(90, 93, 72000), "2": _dl(10, 40, 360000)}, 2, "proactive"
        )

    def test_e5_a_sooner_peer_above_90_is_a_valid_landing(self, temp_home):
        h = _harness(temp_home)
        _tick_switches_to(
            h, {"1": _dl(20, 40, 360000), "2": _dl(0, 95, 72000)}, 2, "consume-first"
        )

    def test_e6_a_sooner_peer_at_98_is_rejected(self, temp_home):
        h = _harness(temp_home)
        _tick_holds(h, {"1": _dl(20, 40, 360000), "2": _dl(0, 98, 72000)}, 1)

    def test_e7_uncapped_runs_to_98_and_is_not_pulled_back(self, temp_home):
        h = _harness(temp_home)
        peer = _dl(10, 40, 432000)
        _tick_holds(h, {"1": _dlu(95, 360000), "2": peer}, 1)
        h.clock.advance(600)
        _tick_switches_to(h, {"1": _dlu(98, 360000), "2": peer}, 2, "proactive")
        h.clock.advance(600)
        _tick_holds(h, {"1": _dlu(97.6, 360000), "2": peer}, 2)

    @pytest.mark.parametrize(("n", "via"), [(2, 2), (3, 3)])
    def test_e8_moves_back_after_a_5h_fill(self, temp_home, n, via):
        h = _harness(temp_home, n=n)
        peers = {"2": _dl(10, 40, 360000)}
        if n == 3:
            peers["3"] = _dl(10, 40, 108000)
        _tick_switches_to(h, {"1": _dl(90, 92, 72000), **peers}, via, "proactive")
        h.clock.advance(7260)
        _tick_switches_to(h, {"1": _dl(0, 92, 72000), **peers}, 1, "consume-first")

    @pytest.mark.parametrize(("n", "via"), [(2, 2), (3, 3)])
    def test_e9_5h_noise_does_not_move_back(self, temp_home, n, via):
        h = _harness(temp_home, n=n)
        peers = {"2": _dl(10, 40, 360000)}
        if n == 3:
            peers["3"] = _dl(10, 40, 108000)
        _tick_switches_to(h, {"1": _dl(90, 92, 72000), **peers}, via, "proactive")
        h.clock.advance(7260)
        _tick_holds(h, {"1": _dl(89.5, 92, 72000), **peers}, via)

    def test_e10_one_switch_at_98_over_a_steady_burn(self, temp_home):
        h = _harness(temp_home)
        peer = _dl(10, 40, 360000)
        switched_at = []
        for k in range(16):
            if k:
                h.clock.advance(600)
            h.events.clear()
            usage = {"1": _dl(30 + 2.5 * k, 92 + 0.5 * k, 72000), "2": peer}
            if h.tick_with_usage(usage) is TickOutcome.SWITCHED:
                switched_at.append(k)
        assert switched_at == [12]
        assert h.active_number() == 2

    def test_e11_a_reset_60s_sooner_does_not_nudge(self, temp_home):
        h = _harness(temp_home)
        _tick_holds(h, {"1": _dl(10, 40, 172800), "2": _dl(10, 40, 172740)}, 1)
        _tick_switches_to(
            h, {"1": _dl(10, 40, 172800), "2": _dl(10, 40, 169200)}, 2, "consume-first"
        )

    def test_e12_all_above_never_pulls_the_active_away(self, temp_home):
        h = _harness(temp_home)
        usage = {"1": _dl(20, 95, 72000), "2": _dl(92, 50, 360000, reset5_in=600)}
        _tick_holds(h, usage, 1)

    def test_e13_reset_unknown_names_the_strategy(self, temp_home):
        h = _harness(temp_home)
        usage = {
            "1": {"five_hour": {"pct": 20}, "seven_day": {"pct": 20}},
            "2": _dl(10, 10, 72000),
        }
        assert _tick_holds(h, usage, 1) == ["reset-unknown"]
        assert "deadline is idle" in _holds(h)[0].detail

    def test_e14_poll_pin_follows_the_deadline_weekly_line(self, temp_home):
        h = _harness(temp_home, n=1)
        assert h.switcher._poll_policy_inputs() == (90.0, 98.0, ())
        h.switcher.set_account_threshold("1", 80.0)
        h.tick_with_usage({"1": _dl(10, 40, 72000)})
        assert h.switcher._poll_policy_inputs() == (80.0, 96.0, ())

        other = base.EngineHarness(temp_home / "cf", strategy="consume-first")
        assert other.switcher._poll_policy_inputs() == (90.0, None, ())

    def test_e14_urgent_polls_across_75_to_98_fit_the_budget(self):
        def interval(prev: float, new: float) -> float:
            return poll_policy.plan_after_fetch(
                prev_interval_s=60.0,
                prev_usage={"seven_day": {"pct": prev}},
                new_usage={"seven_day": {"pct": new}},
                is_active=True,
                threshold=90.0,
                models=(),
                recent_429=False,
                now=EPOCH,
                weekly_threshold=98.0,
                rng=lambda: 0.5,
            )[1]

        urgent = [
            k for k in range(75, 99)
            if interval(k - 1, k) == poll_policy.URGENT_INTERVAL_S
        ]
        assert len(urgent) == 16 < 27
        assert interval(95, 95) == poll_policy.MIN_INTERVAL_S == 180.0

    def test_e15_an_urgent_capped_account_beats_a_nearer_reset(self, temp_home):
        h = _harness(temp_home)
        _tick_switches_to(
            h, {"1": _dl(0, 80, 43200), "2": _dl(0, 8, 86400)}, 2, "consume-first"
        )

    def test_e16_5h_use_makes_an_account_urgent(self, temp_home):
        h = _harness(temp_home)
        usage = {"1": _dl(0, 85, 36000), "2": _dl(80, 70, 39600, reset5_in=14400)}
        _tick_switches_to(h, usage, 2, "consume-first")

    def test_e17_capped_active_inside_the_margin_holds(self, temp_home):
        h = _harness(temp_home, active=2)
        peer = _dl(0, 94.4, 7200)
        _tick_holds(h, {"2": _dl(0, 87.7, 10800), "1": peer}, 2)
        h.clock.advance(600)
        _tick_switches_to(h, {"2": _dl(8, 89.3, 10800), "1": peer}, 1, "consume-first")

    def test_e17_both_urgent_ranks_by_reset(self, temp_home):
        h = _harness(temp_home, active=2)
        usage = {"2": _dl(0, 87.7, 10800), "1": _dl(0, 90.5, 7200)}
        _tick_switches_to(h, usage, 1, "consume-first")

    def test_e18_all_urgent_rotates_through_5h_lockouts(self, temp_home):
        h = _harness(temp_home)
        one = _dl(0, 20, 43200)
        _tick_switches_to(h, {"1": one, "2": _dl(0, 20, 21600)}, 2, "consume-first")
        h.clock.advance(600)
        _tick_holds(h, {"1": one, "2": _dl(10, 22, 21600)}, 2)
        h.clock.advance(600)
        _tick_switches_to(h, {"1": one, "2": _dl(90, 38, 21600)}, 1, "proactive")
        h.clock.advance(600)
        _tick_switches_to(h, {"1": one, "2": _dl(0, 38, 21600)}, 2, "consume-first")

    def test_e19_a_reset_tie_goes_to_most_headroom(self, temp_home):
        h = _harness(temp_home, n=3)
        usage = {
            "1": _dl(10, 40, 360000),
            "2": _dl(10, 50, 108000),
            "3": _dl(60, 30, 108000),
        }
        _tick_switches_to(h, usage, 2, "consume-first")

    def test_e20_uncapped_active_yields_to_an_urgent_capped_peer(self, temp_home):
        h = _harness(temp_home)
        _tick_switches_to(
            h, {"1": _dlu(40, 10800), "2": _dl(0, 8, 86400)}, 2, "consume-first"
        )

    def test_e21_uncapped_peer_ranks_by_reset_in_tier_1(self, temp_home):
        h = _harness(temp_home, n=3)
        usage = {
            "1": _dl(10, 40, 360000),
            "2": _dlu(50, 108000),
            "3": _dl(10, 40, 180000),
        }
        _tick_switches_to(h, usage, 2, "consume-first")

    def test_e22a_weekly_noise_does_not_move_back(self, temp_home):
        h = _harness(temp_home)
        peer = _dl(10, 40, 360000)
        _tick_switches_to(h, {"1": _dl(10, 98, 72000), "2": peer}, 2, "proactive")
        h.clock.advance(600)
        _tick_holds(h, {"1": _dl(10, 97.6, 72000), "2": peer}, 2)

    def test_e22b_a_full_movement_step_below_98_moves_back(self, temp_home):
        h = _harness(temp_home)
        peer = _dl(10, 40, 360000)
        _tick_switches_to(h, {"1": _dl(90, 97, 72000), "2": peer}, 2, "proactive")
        h.clock.advance(7260)
        _tick_switches_to(h, {"1": _dl(0, 97, 72000), "2": peer}, 1, "consume-first")

    def test_e23_uncapped_weekly_noise_holds_despite_low_scoped(self, temp_home):
        h = _harness(temp_home, model="Fable")
        peer = _dl(10, 40, 360000, scoped=[("Fable", 20, 360000)])
        fable = [("Fable", 20, 72000)]
        _tick_switches_to(
            h, {"1": _dlu(98, 72000, scoped=fable), "2": peer}, 2, "proactive"
        )
        h.clock.advance(600)
        _tick_holds(h, {"1": _dlu(97.6, 72000, scoped=fable), "2": peer}, 2)

    def test_e24_scoped_window_shares_the_weekly_line(self, temp_home):
        h = _harness(temp_home, model="Fable")
        peer = _dl(10, 40, 360000, scoped=[("Fable", 20, 360000)])

        def one(pct5: float, fable: float) -> dict:
            return _dl(pct5, 50, 72000, scoped=[("Fable", fable, 72000)])

        _tick_switches_to(h, {"1": one(10, 98), "2": peer}, 2, "proactive")
        h.clock.advance(600)
        _tick_holds(h, {"1": one(10, 97.5), "2": peer}, 2)
        h.clock.advance(600)
        _tick_switches_to(h, {"1": one(0, 97.0), "2": peer}, 1, "consume-first")

    def test_e25a_uncapped_active_in_its_final_seconds_yields(self, temp_home):
        h = _harness(temp_home)
        _tick_switches_to(
            h, {"1": _dlu(90, 900), "2": _dl(0, 97.75, 500)}, 2, "consume-first"
        )

    def test_e25b_capped_active_inside_the_margin_holds(self, temp_home):
        h = _harness(temp_home)
        usage = {"1": _dl(0, 97.5, 900), "2": _dl(0, 97.75, 500)}
        assert _tick_holds(h, usage, 1) == ["already-consuming-soonest"]

    @pytest.mark.parametrize(
        ("left", "back"),
        [
            (_dl(10, 98, 72000), _dl(10, 97.6, 71400)),
            (_dlu(98, 72000), _dlu(97.6, 71400)),
        ],
        ids=["capped", "uncapped"],
    )
    def test_e26_a_held_account_is_not_retried(self, temp_home, left, back):
        h = _harness(temp_home)
        peer = _dl(10, 40, 360000)
        _tick_switches_to(h, {"1": left, "2": peer}, 2, "proactive")
        assert h.state()["leftHeadroom"] == 2.0
        assert h.state()["leftRecoveryAt"] == EPOCH + 72000
        h.clock.advance(600)
        assert _tick_holds(h, {"1": back, "2": peer}, 2) == ["already-consuming-soonest"]
        assert str(h.state()["lastSwitchTo"]) == "2"


class TestDeadlineProactiveReturn:
    """The account left is a valid return once the active is at its ceiling."""

    def _tick_blocked(self, h, usage: dict, num: int) -> list[str]:
        h.events.clear()
        assert h.tick_with_usage(usage) is TickOutcome.BLOCKED, _reasons(h)
        assert h.active_number() == num
        return _reasons(h)

    def test_fu_e1_proactive_return_to_a_clear_capped_account(self, temp_home):
        h = _harness(temp_home, active=2)
        _tick_switches_to(
            h, {"2": _dl(0, 96.0, 10800), "1": _dl(0, 97.0, 7200)}, 1, "consume-first"
        )
        h.clock.advance(600)
        _tick_switches_to(
            h, {"1": _dl(20, 98.0, 7200), "2": _dl(0, 96.0, 10800)}, 2, "proactive"
        )

    def test_fu_e2_proactive_return_to_a_clear_uncapped_account(self, temp_home):
        h = _harness(temp_home, active=2)
        _tick_switches_to(
            h, {"2": _dlu(96.0, 10800), "1": _dlu(97.0, 7200)}, 1, "consume-first"
        )
        h.clock.advance(600)
        _tick_switches_to(
            h, {"1": _dlu(98.0, 7200), "2": _dlu(96.0, 10800)}, 2, "proactive"
        )

    def test_fu_e3_left_account_in_the_noise_band_stays_barred(self, temp_home):
        h = _harness(temp_home, active=2)
        _tick_switches_to(
            h, {"2": _dl(0, 97.5, 10800), "1": _dl(0, 97.0, 7200)}, 1, "consume-first"
        )
        h.clock.advance(600)
        reasons = self._tick_blocked(
            h, {"1": _dl(20, 98.0, 7200), "2": _dl(0, 97.5, 10800)}, 1
        )
        assert reasons == ["no-qualifying-candidate"]

    def test_fu_e4_5h_rollover_return_on_the_proactive_path(self, temp_home):
        h = _harness(temp_home)
        _tick_switches_to(
            h, {"1": _dl(90, 92, 72000), "2": _dl(10, 40, 360000)}, 2, "proactive"
        )
        h.clock.advance(7260)
        _tick_switches_to(
            h, {"1": _dl(0, 92, 72000), "2": _dl(90, 50, 360000)}, 1, "proactive"
        )

    def test_fu_e5_urgent_tier_beats_a_sooner_reset(self, temp_home):
        h = _harness(temp_home, n=3)
        usage = {
            "1": _dl(0, 40, 500000),
            "2": _dl(0, 8, 86400),    # urgent
            "3": _dl(0, 90, 43200),   # sooner reset, not urgent
        }
        _tick_switches_to(h, usage, 2, "consume-first")

    @pytest.mark.parametrize(
        ("row", "burn_s"),
        [
            (_dl(95, 80, 518400), 36000.0),
            (_dl(50, 62, 518400, reset5_in=-600), 46000.0),
        ],
        ids=["5h-over-threshold", "5h-reset-past"],
    )
    def test_fu_u1_plan_edge_rows(self, row, burn_s):
        plan = autoswitch._deadline_plan(row, 90.0, 98.0, EPOCH)
        assert plan.must_start_by == plan.reset_7d - burn_s

    def test_fu_e6_nudge_departure_does_not_bar_the_return(self, temp_home):
        h = _harness(temp_home)
        _tick_switches_to(
            h, {"1": _dlu(40, 10800), "2": _dl(0, 8, 86400)}, 2, "consume-first"
        )
        h.clock.advance(600)
        _tick_switches_to(
            h, {"1": _dlu(40, 10800), "2": _dl(0, 50, 86400)}, 1, "consume-first"
        )

    def test_fu_e7_fresh_active_at_its_ceiling_is_not_urgent(self, temp_home):
        h = _harness(temp_home)
        stored = {"1": _dl(0, 50, 360000), "2": _dl(0, 8, 86400)}
        fresh = {"1": _dl(0, 98, 500), "2": _dl(0, 8, 86400)}
        calls: list[set[str]] = []
        collect = _recording_collector(h, stored, fresh, calls)
        with patch.object(h.switcher, "usage_entries_by_account", side_effect=collect):
            assert h.engine.tick() is TickOutcome.SWITCHED, _reasons(h)
        assert h.active_number() == 2
        assert calls.count({"1", "2"}) == 1

    def test_fu_e7b_the_refetch_rechecks_5h_room(self, temp_home):
        h = _harness(temp_home)
        stored = {"1": _dl(0, 50, 360000), "2": _dl(80, 40, 86400)}
        fresh = {"1": _dl(0, 50, 360000), "2": _dl(80.1, 40, 86400)}
        calls: list[set[str]] = []
        collect = _recording_collector(h, stored, fresh, calls)
        with patch.object(h.switcher, "usage_entries_by_account", side_effect=collect):
            assert h.engine.tick() is TickOutcome.NO_ACTION, _reasons(h)
        assert _reasons(h) == ["already-consuming-soonest"]
        assert h.active_number() == 1
        assert calls.count({"1", "2"}) == 1

    def test_fu_e8_unreadable_weekly_pct_holds_as_reset_unknown(self, temp_home):
        h = _harness(temp_home)
        usage = {
            "1": {
                "five_hour": {"pct": 20},
                "seven_day": {"pct": None, "resets_at": base._iso_at(EPOCH + 72000)},
            },
            "2": _dl(10, 10, 3600),
        }
        assert _tick_holds(h, usage, 1) == ["reset-unknown"]

    def test_fu_e9_a_recovered_noise_band_account_is_returned_to(self, temp_home):
        h = _harness(temp_home)
        _tick_switches_to(
            h, {"1": _dl(95, 50, 360000), "2": _dl(10, 40, 400000)}, 2, "proactive"
        )
        h.clock.advance(7260)
        _tick_switches_to(
            h, {"1": _dl(88, 50, 360000), "2": _dl(91, 40, 400000)}, 1, "proactive"
        )

    def test_fu_e10_a_noise_band_account_is_not_nudged_back_to(self, temp_home):
        h = _harness(temp_home, hysteresis_pct=0.0)
        _tick_switches_to(
            h, {"1": _dl(10, 98, 3600), "2": _dl(10, 60, 700000)}, 2, "proactive"
        )
        h.clock.advance(7200)
        usage = {"1": _dl(88, 5, 608400), "2": _dl(10, 95, 700000)}
        assert _tick_holds(h, usage, 2) == ["already-consuming-soonest"]

    def test_fu_e10b_a_noise_band_account_is_not_a_forced_landing(self, temp_home):
        h = _harness(temp_home, n=3)
        _tick_switches_to(
            h,
            {
                "1": _dl(95, 97.6, 360000),
                "2": _dl(10, 40, 400000),
                "3": _dl(10, 40, 500000),
            },
            2,
            "proactive",
        )
        h.clock.advance(7260)
        _tick_switches_to(
            h,
            {
                "1": _dl(10, 97.6, 360000),
                "2": _dl(10, 99, 400000),
                "3": _dl(10, 40, 500000),
            },
            3,
            "proactive",
        )

    def _fu_e11_fleet(self, temp_home, third_on_tick_2: dict):
        h = _harness(temp_home, n=3)
        _tick_switches_to(
            h,
            {
                "1": _dl(95, 50, 360000),
                "2": _dl(10, 40, 400000),
                "3": _dl(10, 40, 500000),
            },
            2,
            "proactive",
        )
        h.clock.advance(7260)
        return h, {
            "1": _dl(88, 50, 360000),
            "2": _dl(10, 98, 400000),
            "3": third_on_tick_2,
        }

    def test_fu_e11_proactive_move_skips_a_noise_band_account(self, temp_home):
        h, usage = self._fu_e11_fleet(temp_home, _dl(10, 40, 500000))
        _tick_switches_to(h, usage, 3, "proactive")

    def test_fu_e12_retry_returns_when_nothing_else_qualifies(self, temp_home):
        h, usage = self._fu_e11_fleet(temp_home, _dl(95, 40, 500000))
        _tick_switches_to(h, usage, 1, "proactive")


class TestDeadlineOnUpstreamLines:
    """The port onto 1.6.0: per-account lines, 5h landing room, escapes."""

    @pytest.mark.parametrize("override", [None, 80.0], ids=["global", "override-80"])
    def test_p_e2_weekly_threshold_wins_over_the_derived_line(self, temp_home, override):
        h = _harness(temp_home, weekly_threshold=95.0)
        if override is not None:
            h.switcher.set_account_threshold("1", override)
        peer = _dl(10, 40, 360000)
        assert _tick_holds(h, {"1": _dl(10, 94.9, 72000), "2": peer}, 1) == [
            "already-consuming-soonest"
        ]
        assert "95%" in _holds(h)[0].detail
        h.clock.advance(600)
        _tick_switches_to(h, {"1": _dl(10, 95.0, 72000), "2": peer}, 2, "proactive")

    def test_p_e1_an_override_derives_its_own_weekly_line(self, temp_home):
        h = _harness(temp_home)
        h.switcher.set_account_threshold("1", 80.0)
        peer = _dl(10, 40, 360000)
        assert _tick_holds(h, {"1": _dl(10, 95.9, 72000), "2": peer}, 1) == [
            "already-consuming-soonest"
        ]
        assert "96%" in _holds(h)[0].detail
        h.clock.advance(600)
        _tick_switches_to(h, {"1": _dl(10, 96.0, 72000), "2": peer}, 2, "proactive")

    def test_p_e3_burn_and_urgency_use_the_peer_threshold(self, temp_home):
        h = _harness(temp_home)
        h.switcher.set_account_threshold("2", 50.0)
        _tick_switches_to(
            h, {"1": _dl(0, 80, 43200), "2": _dl(0, 40, 72000)}, 2, "consume-first"
        )

    def test_p_e4_poll_event_carries_the_deadline_weekly_line(self, temp_home):
        h = _harness(temp_home)
        h.tick_with_usage({"1": _dl(10, 95, 72000), "2": _dl(10, 40, 360000)})
        polls = [e for e in h.events if isinstance(e, PollEvent)]
        assert polls[0].weekly_threshold == 98.0
        assert polls[0].to_json()["weeklyThreshold"] == 98.0
        assert "(switch at 98%)" in polls[0].human()

    def test_p_e5_a_nudge_needs_5h_room(self, temp_home):
        h = _harness(temp_home)
        usage = {"1": _dl(20, 40, 360000), "2": _dl(85, 40, 72000)}
        assert _tick_holds(h, usage, 1) == ["already-consuming-soonest"]

    def test_p_e6_a_forced_move_prefers_5h_room(self, temp_home):
        h = _harness(temp_home, n=3)
        usage = {
            "1": _dl(10, 98, 360000),
            "2": _dl(85, 40, 108000),
            "3": _dl(0, 40, 180000),
        }
        _tick_switches_to(h, usage, 3, "proactive")

    def test_p_e6b_urgency_ranks_ahead_of_5h_room(self, temp_home):
        h = _harness(temp_home, n=3)
        usage = {
            "1": _dl(10, 98, 360000),
            "2": _dl(85, 8, 86400),
            "3": _dl(0, 40, 108000),
        }
        _tick_switches_to(h, usage, 2, "proactive")

    @pytest.mark.parametrize("strategy", ["consume-first", "deadline"])
    def test_p_e7_consume_first_room_stays_every_window(self, temp_home, strategy):
        h = _harness(temp_home, strategy=strategy)
        usage = {"1": _dl(20, 40, 360000), "2": _dl(0, 85, 72000)}
        if strategy == "consume-first":
            assert _tick_holds(h, usage, 1) == ["already-consuming-soonest"]
            return
        _tick_switches_to(h, usage, 2, "consume-first")

    def test_p_e8_at_limit_takes_the_most_room(self, temp_home):
        h = _harness(temp_home, n=3)
        usage = {
            "1": _dl(100, 50, 360000),
            "2": _dl(10, 40, 72000),
            "3": _dl(0, 10, 300000),
        }
        _tick_switches_to(h, usage, 3, "at-limit")

    def test_p_e9_at_limit_keeps_the_room_groups(self, temp_home):
        h = _harness(temp_home, n=3)
        usage = {
            "1": _dl(100, 50, 360000),
            "2": _dl(10, 97.5, 72000),
            "3": _dlu(40, 180000),
        }
        _tick_switches_to(h, usage, 3, "at-limit")

    def test_p_e9b_room_group_beats_raw_headroom(self, temp_home):
        h = _harness(temp_home, n=3)
        usage = {
            "1": _dl(100, 50, 360000),
            "2": _dl(82, 0, 72000),
            "3": _dl(0, 85, 300000),
        }
        _tick_switches_to(h, usage, 3, "at-limit")

    def test_p_e9c_escape_room_counts_every_window(self, temp_home):
        h = _harness(temp_home, n=3)
        usage = {
            "1": _dl(100, 50, 360000),
            "2": _dl(10, 97.5, 72000),
            "3": _dl(82, 0, 300000),
        }
        _tick_switches_to(h, usage, 3, "at-limit")

    def test_p_e10_all_above_takes_the_most_room(self, temp_home):
        h = _harness(temp_home, n=3)
        usage = {
            "1": _dl(10, 98.5, 360000),
            "2": _dl(92, 50, 360000),
            "3": _dl(95, 30, 36000),
        }
        _tick_switches_to(h, usage, 2, "proactive")

    def _p_e11_fleet(self, temp_home) -> base.EngineHarness:
        h = _harness(temp_home)
        _tick_switches_to(
            h, {"1": _dl(90, 92, 72000), "2": _dl(10, 40, 360000)}, 2, "proactive"
        )
        h.clock.advance(7260)
        return h

    def test_p_e11a_a_return_needs_5h_room(self, temp_home):
        h = self._p_e11_fleet(temp_home)
        _tick_holds(h, {"1": _dl(85, 92, 72000), "2": _dl(10, 40, 360000)}, 2)

    def test_p_e11b_a_return_with_exactly_the_room_moves_back(self, temp_home):
        h = self._p_e11_fleet(temp_home)
        _tick_switches_to(
            h, {"1": _dl(80, 92, 72000), "2": _dl(10, 40, 360000)}, 1, "consume-first"
        )

    def test_p_e12_an_active_stale_departure_stays_barred(self, temp_home):
        h = _harness(temp_home, n=3, unhealthy_ticks=1)
        h.events.clear()
        outcome = h.tick_with_entries({
            "1": _blind(900.0),
            "2": base._entry_for(_dl(10, 40, 360000), h.clock.now),
            "3": base._entry_for(_dl(50, 50, 500000), h.clock.now),
        })
        assert outcome is TickOutcome.SWITCHED, _reasons(h)
        assert h.active_number() == 2
        assert [e.trigger for e in _switches(h)] == ["active-stale"]
        assert h.state()["leftTrigger"] == "active-stale"

        h.clock.advance(600)
        h.events.clear()
        outcome = h.tick_with_entries({
            "1": _blind(1500.0),
            "2": base._entry_for(_dl(10, 98, 360000), h.clock.now),
            "3": base._entry_for(_dl(50, 50, 500000), h.clock.now),
        })
        assert outcome is TickOutcome.SWITCHED, _reasons(h)
        assert h.active_number() == 3
        assert [e.trigger for e in _switches(h)] == ["proactive"]

    def test_p_e13_an_active_stale_landing_reads_the_deadline_lines(self, temp_home):
        h = _harness(temp_home, unhealthy_ticks=1)
        h.events.clear()
        outcome = h.tick_with_entries({
            "1": _blind(900.0),
            "2": base._entry_for(_dl(10, 85, 360000), h.clock.now),
        })
        assert outcome is TickOutcome.SWITCHED, _reasons(h)
        assert h.active_number() == 2
        assert [e.trigger for e in _switches(h)] == ["active-stale"]

    def test_p_e14_an_exact_reset_tie_breaks_on_raw_headroom(self, temp_home):
        h = _harness(temp_home, n=3)
        h.switcher.set_account_threshold("2", 50.0)
        usage = {
            "1": _dl(10, 40, 500000),
            "2": _dl(40, 30, 250000),
            "3": _dl(60, 20, 250000),
        }
        _tick_switches_to(h, usage, 2, "consume-first")


# -- parity -----------------------------------------------------------------------


class TestDeadlineMatchesConsumeFirst(base.TestConsumeFirstStrategy):
    """Every consume-first behavior holds under `deadline`; the `best` pin stays `best`."""

    @pytest.fixture(autouse=True)
    def _as_deadline(self, monkeypatch, request):
        seen: set[str] = set()
        original = base.EngineHarness

        class _DeadlineHarness(original):
            def __init__(self, temp_home: Path, **settings_kwargs):
                if settings_kwargs.get("strategy") == "consume-first":
                    settings_kwargs["strategy"] = "deadline"
                super().__init__(temp_home, **settings_kwargs)
                seen.add(self.settings.strategy)

        monkeypatch.setattr(base, "EngineHarness", _DeadlineHarness)
        yield
        pin = request.node.name == "test_best_strategy_unaffected_below_threshold"
        assert seen == ({"best"} if pin else {"deadline"})
