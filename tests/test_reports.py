"""Scouting reports (scout/reports.py): the facts a report is written from,
and the checks that refuse a report going beyond them."""
import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scout import reports
from scout.engine_fixture import synthetic_index

SEASONS = {"seasons": ["2425", "2526"], "buckets": ["passing_volume", "defending"],
           "window": {"min_minutes": 900, "min_starts": 10}, "players": {}}


@pytest.fixture(scope="module")
def index():
    return synthetic_index()


@pytest.fixture(scope="module")
def facts(index):
    return reports.facts(index, 1000, zones=[10.4, 50.2, 39.4, 20.0, 60.0, 20.0], through="2026-09-20")


def faithful(f: dict) -> dict:
    """A report that says only what the facts say."""
    name = f["player"]["name"]
    high, low = f["standouts"]["high"], f["standouts"]["low"]
    other = f["closest"][0]
    return {
        "headline": f"{name} is a {f['player']['role_name']} at {f['player']['club']}.",
        "style": f"He has {f['touches_pct']['final_third']}% of his touches in the final third.",
        "stands_out": [{"trait": t["trait"], "text": f"{t['label']}: {t['percentile']}th percentile in his role."}
                       for t in high[:2]],
        "does_little": [{"trait": low[0]["trait"], "text": f"Among the fewest at {low[0]['percentile']}."}] if low else [],
        "plays_like": [{"player_id": other["player_id"],
                        "text": f"{other['name']} of {other['club']} plays like him ({other['similarity']})."}],
        "level": f"He produces {f['output']['npxg_plus_xa_per90']} npxG+xA per 90.",
        "trend": None, "set_pieces": None, "caveat": None,
    }


def test_standouts_are_the_extremes_most_extreme_first(facts):
    high = [t["percentile"] for t in facts["standouts"]["high"]]
    low = [t["percentile"] for t in facts["standouts"]["low"]]
    assert high and all(p >= reports.HIGH for p in high) and high == sorted(high, reverse=True)
    assert low and all(p <= reports.LOW for p in low) and low == sorted(low)
    assert len(high) <= reports.STANDOUTS and len(low) <= reports.STANDOUTS


def test_facts_carry_his_list_with_contrasts_for_the_first_five(facts):
    assert len(facts["closest"]) == reports.CLOSEST
    assert all("differs" in p for p in facts["closest"][:reports.CONTRAST])
    assert not any("differs" in p for p in facts["closest"][reports.CONTRAST:])
    assert list(facts["touches_pct"].values()) == [10, 50, 39, 20, 60, 20]   # as the page rounds them
    assert len(facts["trait_groups"]) == 9


def test_a_hybrid_says_which_other_roles(index):
    # Player 42 is CM + DM + CB in the synthetic league
    f = reports.facts(index, 1042)
    assert f["player"]["role"] == "CM"
    assert f["player"]["also_plays"] == ["DM (defensive midfielder)", "CB (centre-back)"]


def test_seasons_are_labelled_and_unprofiled_seasons_marked(index):
    doc = copy.deepcopy(SEASONS)
    doc["players"]["1000"] = [["2425", "Team 0", "L", 400, 6, None, None, None, None, None, None],
                              ["2526", "Team 0", "L", 2000, 25, "CB", [61.0, 72.0], 0.05, 0.02,
                               ["Player 03", 1003, 0.8123], [3, 120]]]
    s = reports.facts(index, 1000, seasons=doc)["seasons"]
    assert s[0] == {"season": "2024/25", "club": "Team 0", "league": "L", "minutes": 400,
                    "appearances": 6, "profile": None}
    assert s[1]["trait_groups"] == {"Passing": 61.0, "Defending": 72.0}
    assert s[1]["played_most_like"] == {"name": "Player 03", "similarity": 0.81}
    assert s[1]["previous_season_self_rank"] == {"rank": 3, "of": 120}


def test_a_faithful_report_passes(facts):
    assert reports.check(faithful(facts), facts) == []


def test_numbers_written_differently_still_match(facts):
    r = faithful(facts)
    r["style"] = f"Over {facts['window']['minutes']:,} minutes up to 20 September 2026, in the 2024/25 way."
    assert reports.check(r, {**facts, "seasons": [{"season": "2024/25", "profile": None}]}) == []


def test_an_invented_number_fails(facts):
    r = faithful(facts)
    r["level"] = "He scores 0.93 goals per 90."
    assert any("0.93 is not in the facts" in p for p in reports.check(r, facts))


def test_a_trait_item_may_only_quote_its_own_numbers(facts):
    first, second = facts["standouts"]["high"][:2]
    r = faithful(facts)
    r["stands_out"][0]["text"] = f"{first['label']}, at the {second['percentile']}th percentile."
    if second["percentile"] != first["percentile"]:
        assert any("not the number of a trait it names" in p for p in reports.check(r, facts))


def test_a_trait_must_come_from_the_right_list(facts):
    r = faithful(facts)
    r["stands_out"][0]["trait"] = facts["standouts"]["low"][0]["trait"]
    r["stands_out"][0]["text"] = "He does a lot of it."
    assert any("is not in standouts.high" in p for p in reports.check(r, facts))


def test_an_invented_player_fails(facts):
    r = faithful(facts)
    r["plays_like"][0] = {"player_id": 999, "text": "He plays like Lionel Messi."}
    problems = reports.check(r, facts)
    assert any("player 999 is not in his lists" in p for p in problems)
    assert any("'Lionel'" in p for p in problems) and any("'Messi'" in p for p in problems)


def test_a_comparison_must_name_its_player(facts):
    r = faithful(facts)
    r["plays_like"][0]["text"] = "They play alike."
    assert any("doesn't name" in p for p in reports.check(r, facts))


def test_names_skip_sentence_starts_and_possessives():
    assert reports.names("Strong in the air. He plays like Désiré Doué's PSG side.") == ["Désiré", "Doué", "PSG"]


def test_writing_beyond_the_facts_fails(facts):
    r = faithful(facts)
    r["trend"] = "He has grown into the role."
    r["set_pieces"] = "He takes the corners."
    problems = reports.check(r, {**facts, "set_pieces": None})
    assert any(p.startswith("trend is written") for p in problems)
    assert any(p.startswith("set_pieces is written") for p in problems)


def test_a_thin_window_needs_a_caveat(facts):
    thin = {**facts, "window": {**facts["window"], "minutes": 300}}
    assert any("no caveat" in p for p in reports.check(faithful(thin), thin))
    r = faithful(thin)
    r["caveat"] = "A small sample."
    assert reports.check(r, thin) == []


def _objects(schema):
    if isinstance(schema, dict):
        if schema.get("type") == "object":
            yield schema
        for v in schema.values():
            yield from _objects(v)
    elif isinstance(schema, list):
        for v in schema:
            yield from _objects(v)


@pytest.mark.parametrize("schema", [reports.SCHEMA, reports.JUDGE_SCHEMA])
def test_schemas_are_strict(schema):
    # structured outputs need every object closed and every property required
    for obj in _objects(schema):
        assert obj["additionalProperties"] is False
        assert set(obj["required"]) == set(obj["properties"])


def test_requests_keep_the_cached_prefix_identical(facts):
    a, b = reports.request(facts), reports.request(copy.deepcopy(facts))
    assert a == b
    assert a["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert reports.request(facts, ttl="1h")["system"][0]["cache_control"]["ttl"] == "1h"
    assert reports.render(facts) in a["messages"][0]["content"]   # facts after the breakpoint
    assert "draft failed" in reports.request(facts, ["x"])["messages"][0]["content"]


def test_the_key_ignores_drift_but_not_what_the_report_rests_on(facts):
    drift = copy.deepcopy(facts)
    drift["output"]["npxg_per90"] = 0.99
    drift["standouts"]["high"][0]["percentile"] -= 1
    assert reports.key(drift) == reports.key(facts)
    moved = copy.deepcopy(facts)
    moved["closest"][0], moved["closest"][1] = moved["closest"][1], moved["closest"][0]
    assert reports.key(moved) != reports.key(facts)
    assert reports.key(facts, "understat") != reports.key(facts, "own")     # npxG and xA all change


def test_cost_halves_in_a_batch_and_cache_reads_are_cheap():
    u = {"input_tokens": 1_000_000, "output_tokens": 0}
    assert reports.cost(u) == pytest.approx(4.0)
    assert reports.cost(u, batch=True) == pytest.approx(2.0)
    assert reports.cost({"cache_read_input_tokens": 1_000_000}) == pytest.approx(0.2)
    assert reports.cost({"cache_creation_input_tokens": 1_000_000}, ttl="1h") == pytest.approx(8.0)


@pytest.fixture(scope="module")
def script():
    path = Path(__file__).resolve().parent.parent / "scripts" / "scouting_reports.py"
    spec = importlib.util.spec_from_file_location("scouting_reports", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _message(stop: str, text: str | None):
    content = [SimpleNamespace(type="thinking", thinking="")]
    if text is not None:
        content.append(SimpleNamespace(type="text", text=text))
    return SimpleNamespace(stop_reason=stop, content=content)


def test_a_declined_or_cut_off_response_is_no_report(script):
    assert script.parse(_message("refusal", None)) == (None, "declined")
    assert script.parse(_message("max_tokens", '{"headline": "')) == (None, "ran out of tokens")
    assert script.parse(_message("end_turn", json.dumps({"a": 1}))) == ({"a": 1}, None)


def test_only_checked_and_judged_reports_are_published():
    ok = {"report": {}, "problems": [], "judge": {"problems": [{"quote": "q", "issue": "i", "severity": "minor"}]}}
    assert reports.published(ok)
    assert not reports.published({**ok, "judge": None})
    assert not reports.published({**ok, "problems": ["x"]})
    assert not reports.published({**ok, "judge": {"problems": [{"quote": "q", "issue": "i", "severity": "error"}]}})


def test_the_site_gets_published_reports_ready_to_show(facts):
    r = faithful(facts)
    passed = {"report": r, "facts": facts, "problems": [], "judge": {"problems": []},
              "written_at": "2026-10-03", "data_through": "2026-09-20"}
    store = {"1000": passed, "1001": {**passed, "judge": None}, "1002": {**passed, "report": None}}
    site = reports.site_reports(store)
    assert list(site) == ["1000"]
    out = site["1000"]
    assert out["stands_out"][0]["label"] == facts["standouts"]["high"][0]["label"]
    assert out["plays_like"][0]["name"] == facts["closest"][0]["name"]
    assert (out["written"], out["through"]) == ("2026-10-03", "2026-09-20")


def test_the_subscription_route_reads_claude_cli_output(script, facts, monkeypatch):
    sent = {}

    def run(cmd, input, **kw):
        sent["cmd"], sent["input"] = cmd, input
        doc = {"is_error": False, "subtype": "success", "total_cost_usd": 0.0421,
               "usage": {"input_tokens": 5, "output_tokens": 700, "cache_creation_input_tokens": 3000,
                         "cache_read_input_tokens": 0},
               "modelUsage": {"claude-opus-5-5": {}}, "structured_output": {"headline": "h"}}
        return SimpleNamespace(returncode=0, stdout=json.dumps(doc), stderr="")

    monkeypatch.setattr(script.subprocess, "run", run)
    reply = script.Cli().send(reports.request(facts))
    assert (reply.data, reply.why, reply.model, reply.cost) == ({"headline": "h"}, None, "claude-opus-5-5", 0.0421)
    assert reply.usage["output_tokens"] == 700
    cmd = sent["cmd"]
    assert "--safe-mode" in cmd and cmd[cmd.index("--tools") + 1] == ""          # nothing but the prompt
    assert json.loads(cmd[cmd.index("--json-schema") + 1]) == reports.SCHEMA
    assert cmd[cmd.index("--system-prompt") + 1] == reports.SYSTEM
    assert reports.render(facts) in sent["input"]


def test_a_failed_cli_call_is_no_report(script, facts, monkeypatch):
    monkeypatch.setattr(script.subprocess, "run",
                        lambda cmd, input, **kw: SimpleNamespace(returncode=1, stdout="", stderr="not logged in"))
    reply = script.Cli().send(reports.request(facts))
    assert reply.data is None and "not logged in" in reply.why


def test_words_of_degree_must_fit_the_percentile(facts):
    low = facts["standouts"]["low"][0]
    r = faithful(facts)
    r["does_little"] = [{"trait": low["trait"], "text": "He does it less than most."}]
    assert reports.check(r, facts) == []                     # anything at the 20th or below is "less than most"
    if low["percentile"] > 10:
        r["does_little"][0]["text"] = "He is among the fewest in his role."
        assert any("doesn't fit" in p for p in reports.check(r, facts))
    high = facts["standouts"]["high"][0]
    r = faithful(facts)
    r["stands_out"][0] = {"trait": high["trait"], "text": "He does it among the most in his role."}
    assert (reports.check(r, facts) == []) == (high["percentile"] >= 90)


def test_writer_and_judge_read_the_same_account_of_the_facts():
    assert reports.GUIDE in reports.SYSTEM and reports.GUIDE in reports.JUDGE_SYSTEM
    assert "penalties excepted" in reports.GUIDE      # npxG keeps set-piece shots


def test_a_trait_item_may_quote_another_standout_it_names(facts):
    first, second = facts["standouts"]["high"][:2]
    r = faithful(facts)
    r["stands_out"][0]["text"] = (f"{first['label']} at the {first['percentile']}th, and "
                                  f"{second['label'].lower()} at the {second['percentile']}th.")
    assert reports.check(r, facts) == []


@pytest.mark.parametrize("phrase", ["The side's attacks run through him.", "He is the main route forward.",
                                    "He wins his duels at a high rate.", "A lot of his team's possession.",
                                    "So a large amount of his passing goes forward."])
def test_overreaching_phrases_are_sent_back(facts, phrase):
    r = faithful(facts)
    r["style"] = phrase
    assert any(" claims " in p for p in reports.check(r, facts))


def test_every_list_entry_says_when_it_was_matched_in_another_role(index):
    f = reports.facts(index, 1042, season_index=index)    # CM + DM + CB
    entries = f["closest"] + f["closest_at_his_level"]["players"] + f["closest_over_last_38_matches"]
    assert any("compared_as" in p for p in entries)
    assert all(p.get("compared_as") != "CM" for p in entries)   # never his own role


def test_a_real_share_of_touches_is_not_overreach(facts):
    r = faithful(facts)
    r["style"] = f"Most of his touches come in the middle third ({facts['touches_pct']['middle_third']}%)."
    assert reports.check(r, facts) == []


@pytest.mark.parametrize("phrase", ["A large share of his play happens in the air.",
                                    "His passing into the box feeds his xA.",
                                    "That comes with a low completion rate."])
def test_shares_of_his_play_and_causes_are_sent_back(facts, phrase):
    r = faithful(facts)
    r["style"] = phrase
    assert any(" claims " in p for p in reports.check(r, facts))


def test_the_key_ignores_the_instructions(facts, monkeypatch):
    before = reports.key(facts)
    monkeypatch.setattr(reports, "PROMPT_VERSION", "changed")
    assert reports.key(facts) == before        # a published report stays published


def test_a_report_the_judge_failed_gets_one_more_round_with_its_errors(script, facts):
    judged = {"facts": facts, "report": {}, "problems": [], "rounds": 1, "xg": script.XG_SOURCE,
              "judge": {"problems": [{"quote": "q", "issue": "a rank read as a rate", "severity": "error"},
                                     {"quote": "m", "issue": "loose", "severity": "minor"}]}}
    assert script.problems_of(judged) == ['"q": a rank read as a rate']
    ctx = SimpleNamespace(index=SimpleNamespace(players={"player_id": __import__("pandas").Series([1000])}),
                          facts=lambda pid: facts)
    assert script.stale(ctx, {"1000": judged}) == {1000: (facts, ['"q": a rank read as a rate'])}
    assert script.stale(ctx, {"1000": {**judged, "rounds": 2}}) == {}          # no third round
    published = {**judged, "judge": {"problems": []}}
    assert script.stale(ctx, {"1000": published}) == {}
    # written on another source's xG (or before the record said: Understat's), it's rewritten
    assert script.stale(ctx, {"1000": {**published, "xg": "elsewhere"}}) == {1000: (facts, None)}


def test_set_pieces_are_named_only_in_their_own_section(facts):
    r = faithful(facts)
    r["style"] = "He gets into the box at set plays."
    assert any(" claims where" in p for p in reports.check(r, facts))
    r = faithful(facts)
    r["set_pieces"] = "No big chances from set pieces."
    facts_sp = {**facts, "set_pieces": {"deliveries_per90": 2.0}}
    assert not any(" claims " in p for p in reports.check(r, facts_sp))


def test_an_expired_login_stops_the_run_and_records_nothing(script, facts, monkeypatch):
    doc = {"is_error": True, "subtype": "success",
           "result": "Failed to authenticate: OAuth session expired and could not be refreshed",
           "usage": {"input_tokens": 0, "output_tokens": 0}, "total_cost_usd": 0}
    monkeypatch.setattr(script.subprocess, "run",
                        lambda cmd, input, **kw: SimpleNamespace(returncode=1, stdout=json.dumps(doc), stderr=""))
    reply = script.Cli().send(reports.request(facts))
    assert reply.transport and "OAuth" in reply.why
    with pytest.raises(script.TransportError):
        script.write_now(script.Cli(), facts, reports.MODEL)


def test_a_failed_rewrite_keeps_the_published_report(script, facts):
    old = {"facts": facts, "report": {}, "problems": [], "judge": {"problems": []}, "rounds": 1}
    new = {"facts": facts, "report": None, "problems": ["x"], "judge": None, "rounds": 2,
           "written_at": "2026-10-29"}
    store = {"1000": old}
    script.keep(store, "1000", new)
    assert store["1000"] is old and store["1000"]["rewrite"]["rounds"] == 2
    store = {"1000": {**old, "judge": None, "problems": ["y"]}}            # not published: replaced
    script.keep(store, "1000", new)
    assert store["1000"] is new
