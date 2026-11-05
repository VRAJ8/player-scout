#!/usr/bin/env python3
"""Write scouting reports with Claude, check them, keep the ones that pass.

    python scripts/scouting_reports.py --dry-run "Michael Olise"     # his facts and the request; nothing sent
    python scripts/scouting_reports.py "Michael Olise" "Declan Rice"  # write, check and judge them now
    python scripts/scouting_reports.py --all                          # who needs a report, and what it would cost
    python scripts/scouting_reports.py --all --limit 50               # write the 50 most-played of those, one by one
    python scripts/scouting_reports.py --all --retry --limit 50       # only the unpublished, rewritten with their problems
    python scripts/scouting_reports.py --all --limit 50 --jobs 3      # three at a time (each its own claude -p call)
    python scripts/scouting_reports.py --all --existing --limit 60 --jobs 3   # rewrite the out-of-date ones
    python scripts/scouting_reports.py --all --submit                 # or send them all as one API batch, half price
    python scripts/scouting_reports.py --judge --submit               # send the checked ones to be judged
    python scripts/scouting_reports.py --collect [--wait]             # fetch a batch's results and check them

Two ways to reach Claude (--via). "cli", the default, runs the Claude Code
CLI (`claude -p`) on your Claude subscription: no API key, no bill, but it
counts against the plan's usage limits, so it suits samples and a few dozen
at a time. "api" uses the Anthropic API with ANTHROPIC_API_KEY (your shell,
or .env at the repo root, gitignored) and is billed; batches (--submit,
--collect) are API only. Either way the same instructions, schema, checks
and judge apply, and each report records what its tokens cost (or would
have cost) at API prices.

A report is published (scripts/export_site.py -> reports.json) only when it
passes the checks in code (scout.reports.check) and the judge finds no
error (scout.reports.published). One that fails the code checks is written
again with its problems attached, once.

Reports are kept in data/processed/reports.json with the facts each was
written from. A report stands until what it rests on changes
(scout.reports.key) -- then --all picks it up again.
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from api.main import LAST_N, MIN_MINUTES, MIN_STARTS, SEASON_MINUTES, SEASON_N, SEASON_STARTS, load
from scout import reports
from scout.config import DATA_PROCESSED
from scout.features_events import build
from scout.pipeline_events import XG_SOURCE, load_matches

SITE = ROOT / "web" / "public" / "data"
STORE = DATA_PROCESSED / "reports.json"
PENDING = DATA_PROCESSED / "reports_batch.json"
ATTEMPTS = 2       # drafts per round: a draft the code checks send back is rewritten once
ROUNDS = 2         # an unpublished report gets one more round, its problems attached
# Server-side fallback: if a request is declined, the API re-runs it on the
# model Anthropic recommends for that case, in the same call. Not available
# on the Batches API, where a refusal is just a failed report.
FALLBACK_BETA = "server-side-fallback-2026-07-01"


def load_env() -> None:
    """ANTHROPIC_API_KEY from .env if the shell doesn't set it. Never printed."""
    path = ROOT / ".env"
    if os.environ.get("ANTHROPIC_API_KEY") or not path.exists():
        return
    for line in path.read_text().splitlines():
        k, sep, v = line.partition("=")
        if sep and k.strip().removeprefix("export ").strip() == "ANTHROPIC_API_KEY":
            os.environ["ANTHROPIC_API_KEY"] = v.strip().strip("'\"")


def client():
    import anthropic
    load_env()
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("No ANTHROPIC_API_KEY: export it in your shell or put it in .env "
                 "(ANTHROPIC_API_KEY=...). .env is gitignored.")
    return anthropic.Anthropic()


def read(path: Path, default):
    return json.loads(path.read_text()) if path.exists() else default


def write(path: Path, doc) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False))
    os.replace(tmp, path)


class Context:
    """The index and site data the facts come from -- the same as the page's."""

    def __init__(self):
        matches = load_matches(None)
        self.index, self.meta = load(matches=matches)
        self.season_index, _ = load(SEASON_N, SEASON_MINUTES, SEASON_STARTS, matches=matches)
        self.raw = build(matches, last_n=LAST_N, min_minutes=MIN_MINUTES,
                         min_starts=MIN_STARTS).set_index("player_id")
        site = read(SITE / "meta.json", {})
        if (site.get("latest_match"), site.get("players")) != (self.meta["latest_match"], self.meta["players"]):
            sys.exit("web/public/data was exported from other data: run scripts/export_site.py first.")
        self.touches = read(SITE / "touches.json", {"players": {}})["players"]
        self.seasons = read(SITE / "seasons.json", None)

    def facts(self, pid: int) -> dict:
        t = self.touches.get(str(pid))
        return reports.facts(self.index, pid, raw=self.raw, zones=t[2] if t else None,
                             seasons=self.seasons, season_index=self.season_index,
                             through=self.meta["latest_match"])


@dataclass
class Reply:
    data: dict | None        # the JSON the model returned
    why: str | None          # why there is none
    usage: dict | None
    model: str | None
    cost: float              # what its tokens cost at API prices (billed or not)
    transport: bool = False  # the call itself failed (login, network): no report was written


class TransportError(RuntimeError):
    """The model couldn't be reached. Not a report's fault, so nothing is
    recorded: on 29 Oct 2026 an expired CLI login was stored as 41 failed
    reports, and each marked "tried at these facts"."""


USAGE = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")


def parse(message) -> tuple[dict | None, str | None]:
    """The JSON an API response carries, or why there is none."""
    if message.stop_reason == "refusal":
        return None, "declined"
    if message.stop_reason == "max_tokens":
        return None, "ran out of tokens"
    text = next((b.text for b in message.content if b.type == "text"), None)
    if text is None:
        return None, "no text in the response"
    try:
        return json.loads(text), None
    except json.JSONDecodeError as e:
        return None, f"invalid JSON: {e}"


def from_message(message, *, batch: bool, ttl: str | None) -> Reply:
    usage = {k: getattr(message.usage, k, 0) or 0 for k in USAGE}
    model = message.model if message.model in reports.PRICES else reports.MODEL
    data, why = parse(message)
    return Reply(data, why, usage, message.model, reports.cost(usage, model, batch=batch, ttl=ttl))


class Api:
    """The Anthropic API, one request at a time. Billed."""
    name, billed = "api", True

    def __init__(self):
        self.client = client()

    def send(self, params: dict) -> Reply:
        message = self.client.beta.messages.create(**params, betas=[FALLBACK_BETA], fallbacks="default")
        return from_message(message, batch=False, ttl=None)


class Cli:
    """The Claude Code CLI on your subscription: no key, no bill, plan limits.

    --safe-mode leaves out CLAUDE.md, skills, plugins, hooks and MCP servers
    but keeps the subscription login (--bare would demand an API key); no
    tools; a neutral working directory; nothing saved to the session list.
    So the model sees the report's instructions and facts, and nothing else.
    """
    name, billed = "cli", False

    def send(self, params: dict) -> Reply:
        cmd = ["claude", "-p", "--safe-mode", "--tools", "", "--no-session-persistence",
               "--output-format", "json", "--model", params["model"],
               "--effort", params["output_config"]["effort"],
               "--system-prompt", params["system"][0]["text"],
               "--json-schema", json.dumps(params["output_config"]["format"]["schema"])]
        try:
            out = subprocess.run(cmd, input=params["messages"][0]["content"], capture_output=True,
                                 text=True, cwd=tempfile.gettempdir(), timeout=900)
        except subprocess.TimeoutExpired:
            return Reply(None, "claude -p timed out", None, None, 0.0, transport=True)
        try:
            doc = json.loads(out.stdout)
        except json.JSONDecodeError:
            return Reply(None, f"claude -p exited {out.returncode}: {(out.stderr or out.stdout)[-300:]}",
                         None, None, 0.0, transport=True)
        usage = {k: doc.get("usage", {}).get(k, 0) or 0 for k in USAGE}
        model = next(iter(doc.get("modelUsage") or {}), params["model"])
        cost = float(doc.get("total_cost_usd") or 0.0)     # the CLI prices its tokens at list
        if doc.get("is_error") or doc.get("structured_output") is None:
            # Nothing generated (no output tokens) means the call failed, not the report.
            return Reply(None, f"claude -p: {doc.get('subtype')}: {str(doc.get('result'))[:300]}",
                         usage, model, cost, transport=not usage["output_tokens"])
        return Reply(doc["structured_output"], None, usage, model, cost)


def record(f: dict, report, problems: list[str], reply: Reply | None, *, attempts: int, cost: float,
           via: str, batch: bool = False) -> dict:
    return {"player": f["player"]["name"], "key": reports.key(f), "xg": XG_SOURCE, "prompt": reports.PROMPT_VERSION,
            "facts": f, "report": report, "problems": problems, "judge": None,
            "attempts": attempts, "model": reply.model if reply else None,
            "usage": reply.usage if reply else None, "cost": round(cost, 5),
            "via": via, "batch": batch, "written_at": date.today().isoformat(),
            "data_through": f["window"]["data_through"]}


# ----------------------------------------------------------------------------
# Now: one request at a time, for a few players

def write_now(sender, f: dict, model: str, feedback: list[str] | None = None, rounds: int = 1) -> dict:
    spent, reply, problems, rejected = 0.0, None, [], []
    for attempt in range(1, ATTEMPTS + 1):
        reply = sender.send(reports.request(f, feedback, model=model))
        if reply.transport:
            raise TransportError(reply.why)
        spent += reply.cost
        problems = [reply.why] if reply.why else reports.check(reply.data, f)
        if not problems:
            break
        feedback = problems
        rejected.append(problems)
    rec = record(f, reply.data, problems, reply, attempts=attempt, cost=spent, via=sender.name)
    rec["rejected"] = rejected[:-1] if problems else rejected   # drafts the checks sent back
    rec["rounds"] = rounds
    if reply.data is not None and not problems:
        judged = sender.send(reports.judge_request(f, reply.data, model=model))
        if judged.transport:
            raise TransportError(judged.why)
        rec["judge"] = judged.data if judged.data else {
            "problems": [{"quote": "", "issue": judged.why, "severity": "error"}]}
        rec["judge_cost"], rec["judge_batch"] = round(judged.cost, 5), False
    return rec


def show(rec: dict) -> None:
    f, r = rec["facts"], rec["report"]
    labels = {t["trait"]: t["label"] for side in ("high", "low") for t in f["standouts"][side]}
    names = {p["player_id"]: p["name"] for p in f["closest"] + f["closest_at_his_level"]["players"]
             + f.get("closest_over_last_38_matches", [])}
    print(f"\n{'=' * 78}\n{rec['player']} ({f['player']['club']}, {f['player']['role_name']})")
    if r is None:
        print(f"  no report: {rec['problems']}")
        return
    print(f"\n{r['headline']}\n\n{r['style']}\n")
    for part, title in (("stands_out", "Stands out"), ("does_little", "Does little")):
        if r[part]:
            print(f"{title}:")
            for item in r[part]:
                print(f"  - [{labels.get(item['trait'], item['trait'])}] {item['text']}")
    print("Plays like:")
    for item in r["plays_like"]:
        print(f"  - [{names.get(item['player_id'], item['player_id'])}] {item['text']}")
    for part in ("level", "trend", "set_pieces", "caveat"):
        if r[part]:
            print(f"{part.replace('_', ' ').capitalize()}: {r[part]}")
    print(f"\nchecks in code: {'passed' if not rec['problems'] else ''}")
    for p in rec["problems"]:
        print(f"  x {p}")
    if rec["judge"] is not None:
        probs = rec["judge"]["problems"]
        print(f"judge: {'no problems' if not probs else ''}")
        for p in probs:
            print(f"  {'x' if p['severity'] == 'error' else '~'} \"{p['quote']}\": {p['issue']}")
    u = rec["usage"] or dict.fromkeys(USAGE, 0)
    billed = "billed" if rec["via"] != "cli" else "not billed: your subscription"
    print(f"attempts {rec['attempts']}, model {rec['model']}, {u['input_tokens']} in + "
          f"{u['cache_read_input_tokens']} cached + {u['cache_creation_input_tokens']} cache-written, "
          f"{u['output_tokens']} out; ${rec['cost']:.4f} + judge ${rec.get('judge_cost', 0):.4f} "
          f"at API prices ({billed}) -> {'publishable' if reports.published(rec) else 'not published'}")


# ----------------------------------------------------------------------------
# Batches: everyone at once, at half price

def problems_of(rec: dict) -> list[str]:
    """Why a report isn't published, as feedback for its next round."""
    if rec["problems"]:
        return rec["problems"]
    return [f'"{p["quote"]}": {p["issue"]}' for p in (rec.get("judge") or {}).get("problems", [])
            if p["severity"] == "error"]


def write_rounds(sender, f: dict, model: str, feedback: list[str] | None = None, rounds: int = 1) -> dict:
    """write_now, then -- if that isn't published -- the rounds left, each
    rewritten with the last one's problems. The cost covers every round."""
    rec = write_now(sender, f, model, feedback, rounds)
    while not reports.published(rec) and rec["rounds"] < ROUNDS:
        nxt = write_now(sender, f, model, problems_of(rec), rec["rounds"] + 1)
        nxt["cost"] = round(nxt["cost"] + rec["cost"], 5)
        nxt["judge_cost"] = round(nxt.get("judge_cost", 0) + rec.get("judge_cost", 0), 5)
        rec = nxt
    return rec


def keep(store: dict, pid: str, new: dict) -> None:
    """Store `new` -- unless it failed and the report it replaces was
    published: an older, dated report beats none. The failed rewrite is noted
    so the same facts aren't tried again."""
    old = store.get(pid)
    if old and reports.published(old) and not reports.published(new):
        old["rewrite"] = {"key": reports.key(new["facts"]), "written_at": new["written_at"],
                          "rounds": new["rounds"], "problems": problems_of(new)}
    else:
        store[pid] = new


def stale(ctx: Context, store: dict) -> dict[int, tuple[dict, list[str] | None]]:
    """Players whose report is missing, rests on facts that have changed, or
    isn't published and has a round left (rewritten with its problems)."""
    out = {}
    for pid in ctx.index.players["player_id"].astype(int):
        f = ctx.facts(pid)
        rec = store.get(str(pid))
        if rec is not None and (rec.get("rewrite") or {}).get("key") == reports.key(f):
            continue          # a rewrite at these very facts already failed; the old report stands
        # a report that doesn't say was written on Understat's xG (all before the switch)
        if rec is None or reports.key(rec["facts"], rec.get("xg", "understat")) != reports.key(f):
            out[pid] = (f, None)
        elif not reports.published(rec) and rec.get("rounds", 1) < ROUNDS:
            out[pid] = (rec["facts"], problems_of(rec))
    return out


def each(store: dict, kind: str) -> tuple[float, int] | None:
    """Mean cost of one request of `kind` at batch prices, and how many it's measured on."""
    cost, flag = ("cost", "batch") if kind == "report" else ("judge_cost", "judge_batch")
    paid = [r[cost] / (1 if r.get(flag) else 2) for r in store.values() if r.get(cost)]
    return (sum(paid) / len(paid), len(paid)) if paid else None


def estimate(store: dict, n: int, kind: str = "report") -> str:
    m = each(store, kind)
    if m is None:
        return "cost unknown: write a few reports by name first to measure it"
    return f"~${m[0] * n:.2f} at batch prices (${m[0]:.4f} each, measured on {m[1]})"


def submit(api, kind: str, requests: dict[int, dict], keep: dict, budget: float, store: dict) -> None:
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    if PENDING.exists():
        sys.exit(f"A batch is already out ({read(PENDING, {})['batch_id']}): --collect it first.")
    if not requests:
        print("Nothing to send.")
        return
    m = each(store, kind)
    if m is None:
        sys.exit(f"No {kind} cost measured yet: write a few reports by name first.")
    if m[0] * len(requests) > budget:
        sys.exit(f"{len(requests)} {kind} requests would cost about ${m[0] * len(requests):.2f}, "
                 f"over --budget ${budget:.2f}.")
    batch = api.messages.batches.create(requests=[
        Request(custom_id=f"{kind}-{pid}", params=MessageCreateParamsNonStreaming(**params))
        for pid, params in requests.items()])
    write(PENDING, {"batch_id": batch.id, "kind": kind, "submitted": date.today().isoformat(), "keep": keep})
    print(f"Sent {len(requests)} {kind} requests as batch {batch.id}. "
          "Most finish within the hour: run --collect.")


def collect(api, store: dict, wait: bool) -> None:
    state = read(PENDING, None)
    if state is None:
        sys.exit("No batch is out.")
    while True:
        batch = api.messages.batches.retrieve(state["batch_id"])
        c = batch.request_counts
        print(f"batch {batch.id}: {batch.processing_status}, {c.processing} processing, "
              f"{c.succeeded} succeeded, {c.errored} errored")
        if batch.processing_status == "ended":
            break
        if not wait:
            return
        time.sleep(60)

    kind, keep = state["kind"], state["keep"]
    done = failed = 0
    for result in api.messages.batches.results(batch.id):
        pid = result.custom_id.split("-", 1)[1]
        reply = (from_message(result.result.message, batch=True, ttl="1h") if result.result.type == "succeeded"
                 else Reply(None, result.result.type, None, None, 0.0))
        if kind == "report":
            f, attempts = keep[pid]["facts"], keep[pid]["attempts"]
            problems = [reply.why] if reply.why else reports.check(reply.data, f)
            store[pid] = record(f, reply.data, problems, reply, attempts=attempts, cost=reply.cost,
                                via="api", batch=True)
            store[pid]["rounds"] = keep[pid].get("rounds", 1)
            ok = not problems
        else:
            rec = store[pid]
            rec["judge"] = reply.data if reply.data else {
                "problems": [{"quote": "", "issue": reply.why, "severity": "error"}]}
            rec["judge_cost"], rec["judge_batch"] = round(reply.cost, 5), True
            ok = reports.published(rec)
        done += ok
        failed += not ok
    write(STORE, store)
    PENDING.unlink()
    print(f"{kind}: {done} passed, {failed} failed. "
          f"{sum(reports.published(r) for r in store.values())} reports publishable.")


# ----------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("players", nargs="*", help="names or WhoScored ids: write their reports now")
    ap.add_argument("--dry-run", action="store_true", help="print the facts and the request; send nothing")
    ap.add_argument("--all", action="store_true", help="every player whose report is missing or out of date")
    ap.add_argument("--judge", action="store_true", help="with --submit: judge the reports that passed the checks")
    ap.add_argument("--submit", action="store_true", help="send as a batch")
    ap.add_argument("--collect", action="store_true", help="fetch the batch that is out")
    ap.add_argument("--wait", action="store_true", help="with --collect: wait until the batch ends")
    ap.add_argument("--limit", type=int, help="with --all: write this many now, most-played first")
    ap.add_argument("--jobs", type=int, default=1,
                    help="with --limit: write this many at once (each a separate claude -p or API call)")
    ap.add_argument("--existing", action="store_true",
                    help="with --all: only players who already have a report (rewrite the out-of-date ones)")
    ap.add_argument("--retry", action="store_true",
                    help="with --all: only reports that aren't published, rewritten with their problems")
    ap.add_argument("--via", choices=["cli", "api"], default="cli",
                    help="cli: your Claude subscription (default); api: ANTHROPIC_API_KEY, billed")
    ap.add_argument("--budget", type=float, default=20.0, help="refuse a batch estimated above this ($)")
    ap.add_argument("--model", default=reports.MODEL)
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    store = read(STORE, {})

    if args.collect:
        collect(client(), store, args.wait)
        return
    if args.judge:
        todo = {int(pid): r for pid, r in store.items()
                if r["report"] is not None and not r["problems"] and r["judge"] is None}
        print(f"{len(todo)} checked reports await the judge; {estimate(store, len(todo), 'judge')}")
        if args.submit:
            submit(client(), "judge", {pid: reports.judge_request(r["facts"], r["report"], model=args.model, ttl="1h")
                                       for pid, r in todo.items()}, {}, args.budget, store)
        return

    ctx = Context()
    if args.all:
        todo = stale(ctx, store)
        if args.retry:
            todo = {pid: v for pid, v in todo.items() if v[1] is not None}
        if args.existing:
            todo = {pid: v for pid, v in todo.items() if str(pid) in store}
        retry = sum(fb is not None for _, fb in todo.values())
        print(f"{len(todo)} of {len(ctx.index.players)} players need a report "
              f"({retry} rewrites of failed ones); {estimate(store, len(todo))}")
        if args.limit:
            minutes = ctx.index.players.set_index("player_id")["minutes"]
            first = sorted(todo, key=lambda pid: -minutes[pid])[:args.limit]
            sender = Cli() if args.via == "cli" else Api()
            # The calls wait on the network, so threads overlap them; only this
            # thread touches the store, saving it as each report lands.
            with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
                jobs = {}
                for pid in first:
                    f, feedback = todo[pid]
                    rounds = store[str(pid)].get("rounds", 1) + 1 if feedback else 1
                    jobs[pool.submit(write_rounds, sender, f, args.model, feedback, rounds)] = pid
                for done in as_completed(jobs):
                    try:
                        pid, new = str(jobs[done]), done.result()
                    except TransportError as e:
                        for j in jobs:
                            j.cancel()
                        sys.exit(f"Stopped: the model couldn't be reached ({e}). Nothing was recorded "
                                 "for the rest. If the CLI's login expired, run `claude auth login` "
                                 "in a terminal, then rerun.")
                    keep(store, pid, new)
                    write(STORE, store)
                    show(new)
            return
        if args.submit:
            rounds = {pid: (store[str(pid)].get("rounds", 1) + 1 if fb else 1) for pid, (_, fb) in todo.items()}
            submit(client(), "report",
                   {pid: reports.request(f, fb, model=args.model, ttl="1h") for pid, (f, fb) in todo.items()},
                   {str(pid): {"facts": f, "attempts": 1, "rounds": rounds[pid]} for pid, (f, _) in todo.items()},
                   args.budget, store)
        return

    if not args.players:
        ap.error("name some players, or use --all / --judge / --collect")
    pids = [int(ctx.index.lookup(int(p) if p.isdigit() else p)["player_id"]) for p in args.players]
    if args.dry_run:
        for pid in pids:
            f = ctx.facts(pid)
            params = reports.request(f, model=args.model)
            print(json.dumps(f, ensure_ascii=False, indent=1))
            print(f"\n{len(reports.SYSTEM):,} characters of instructions (cached), "
                  f"{len(params['messages'][0]['content']):,} of facts; key {reports.key(f)}")
        return
    sender = Cli() if args.via == "cli" else Api()
    for pid in pids:
        rec = write_now(sender, ctx.facts(pid), args.model)
        store[str(pid)] = rec
        write(STORE, store)
        show(rec)


if __name__ == "__main__":
    main()
