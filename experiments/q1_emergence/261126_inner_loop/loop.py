"""Inner loop: one order, a ladder of steps, a gate after each step, result rows with a tag.

The outer loop (the owner) writes an order: orders/<id>.json. This file runs the order's steps in their fixed
sequence. It adds no test code. Each step runs commands of experiment code that already exists, then a gate reads
the files that those commands wrote.

Rules that this file enforces:
- Frozen code. The order pins files by SHA-256. A step refuses to start when a pinned file differs.
- Approved order. After approval the order text is pinned too. A changed order needs a new approval.
- Ladder. A step starts only when every earlier step has a passed gate or an owner override.
- Go for each paid step. A step of kind "gpu" or "paid" needs the owner's words for that step (--go).
- One session. A lock file stops a second session from running the same step.
- Tags. A row is "confirmed", "exploratory" or "no reading". An override puts every row at "exploratory" or lower.

  python -I loop.py status   orders/<id>.json
  python -I loop.py check    orders/<id>.json
  python -I loop.py approve  orders/<id>.json --words "<the owner's words>"
  python -I loop.py run      orders/<id>.json <step> [--go "<the owner's words for this step>"]
  python -I loop.py gate     orders/<id>.json <step> [--owner-read "<the owner's words>"]
  python -I loop.py override orders/<id>.json <step> --words "<the owner's words>" --reason "<why>"
  python -I loop.py rows     orders/<id>.json
"""
import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
STATE = HERE / "state"
KINDS = ("free", "gpu", "paid", "owner")
PAID_KINDS = ("gpu", "paid")
REQUIRED = ("id", "question", "claim", "arms", "measure", "precondition", "positive_control", "power",
            "decision_rule", "budget", "approval", "frozen", "steps", "rows")
TAGS = ("confirmed", "exploratory", "no reading")
OPS = {"==": lambda a, b: a == b, "!=": lambda a, b: a != b, ">=": lambda a, b: a >= b, "<=": lambda a, b: a <= b,
       ">": lambda a, b: a > b, "<": lambda a, b: a < b, "in": lambda a, b: a in b,
       "exists": lambda a, b: a is not None}
PENDING = "PENDING"


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def write_json(path, obj):
    """Atomic write: a crash leaves the old file or the new file, never a part of one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text())


# ---------- the order

def load_order(path):
    order = read_json(path)
    missing = [k for k in REQUIRED if k not in order]
    if missing:
        raise SystemExit(f"order {path}: missing fields {missing}")
    names = [s.get("name") for s in order["steps"]]
    if len(set(names)) != len(names) or not all(names):
        raise SystemExit("order: every step needs its own name")
    for s in order["steps"]:
        if s.get("kind") not in KINDS:
            raise SystemExit(f"step {s['name']}: kind must be one of {KINDS}")
        if not isinstance(s.get("commands", []), list) or "gate" not in s:
            raise SystemExit(f"step {s['name']}: needs a list of commands and a gate")
        for c in s["gate"].get("checks", []):
            if c.get("op") not in OPS or "file" not in c:
                raise SystemExit(f"step {s['name']}: a gate check needs a file and an op from {sorted(OPS)}")
    for r in order["rows"]:
        if r.get("kind") not in ("confirmatory", "report_only") or "file" not in r or "value" not in r:
            raise SystemExit("order: each row needs kind (confirmatory or report_only), file and value")
    return order


def order_sha256(order):
    """Hash of the order text without its approval field: what the owner approved."""
    body = {k: v for k, v in order.items() if k != "approval"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def approved(order):
    words = (order["approval"].get("words") or "").strip()
    return bool(words) and not words.startswith(PENDING)


def check_order(order, repo=REPO):
    """Stop when a pinned file changed, or when the order changed after its approval."""
    bad = []
    for rel, want in order["frozen"].items():
        p = Path(repo) / rel
        got = sha256_file(p) if p.exists() else "missing"
        if got != want:
            bad.append(f"{rel}: {got[:12]} (pinned {want[:12]})")
    if bad:
        raise SystemExit("frozen files changed; no step starts:\n  " + "\n  ".join(bad))
    if approved(order) and order["approval"].get("order_sha256") != order_sha256(order):
        raise SystemExit("the order changed after its approval; it needs a new approval")


def state_dir(order, state=STATE):
    return Path(state) / order["id"]


def step_of(order, name):
    for i, s in enumerate(order["steps"]):
        if s["name"] == name:
            return i, s
    raise SystemExit(f"no step {name!r}; steps are {[s['name'] for s in order['steps']]}")


def fill(text, order, repo, state):
    return text.replace("{repo}", str(repo)).replace("{state}", str(state_dir(order, state)))


# ---------- records

def record(order, state, step, what):
    p = state_dir(order, state) / f"{step}.{what}.json"
    return read_json(p) if p.exists() else None


def step_cleared(order, state, step):
    """A step is cleared when its gate passed or the owner overrode it."""
    g = record(order, state, step, "gate")
    return bool(g and g["passed"]) or record(order, state, step, "override") is not None


def overrides(order, state):
    return [s["name"] for s in order["steps"] if record(order, state, s["name"], "override")]


# ---------- run

def run_step(order, name, go=None, repo=REPO, state=STATE, runner=None):
    i, step = step_of(order, name)
    check_order(order, repo)
    for earlier in order["steps"][:i]:
        if not step_cleared(order, state, earlier["name"]):
            raise SystemExit(f"step {earlier['name']} has no passed gate and no override; {name} does not start")
    if step["kind"] in PAID_KINDS:
        if not approved(order):
            raise SystemExit(f"the order is not approved; step {name} ({step['kind']}) does not start")
        if not (go or "").strip():
            raise SystemExit(f"step {name} costs money ({step['kind']}); it needs the owner's words: --go \"...\"")
    sd = state_dir(order, state)
    sd.mkdir(parents=True, exist_ok=True)
    lock = sd / f"{name}.LOCK"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f"{lock} exists: another session runs this step, or a run crashed. Check, then remove it.")
    os.write(fd, f"{now()} pid {os.getpid()}\n".encode())
    os.close(fd)
    rec = dict(order=order["id"], step=name, kind=step["kind"], go=go, started=now(),
               order_sha256=order_sha256(order), frozen=dict(order["frozen"]), commands=[])
    log = sd / f"{name}.log"
    ok = True
    try:
        for cmd in step.get("commands", []):
            cmd = fill(cmd, order, repo, state)
            t0 = time.time()
            code = (runner or shell)(cmd, repo, log)
            rec["commands"].append(dict(cmd=cmd, exit=code, seconds=round(time.time() - t0, 1)))
            if code != 0:
                ok = False
                break
    finally:
        rec.update(finished=now(), ok=ok)
        write_json(sd / f"{name}.run.json", rec)
        lock.unlink(missing_ok=True)
    if not ok:
        raise SystemExit(f"step {name}: a command failed; see {log}")
    return rec


def shell(cmd, repo, log):
    """Run one command in the repo root. Its output goes to the terminal and to the step log."""
    with open(log, "a") as f:
        f.write(f"$ {cmd}\n")
        p = subprocess.Popen(shlex.split(cmd), cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            sys.stdout.write(line)
            f.write(line)
        return p.wait()


# ---------- gate

def pointer(obj, path):
    """Value at a dotted path ("checks.G8.A.passed", "stages.0.n"). None when a part is absent."""
    for part in [x for x in path.split(".") if x != ""]:
        if isinstance(obj, list):
            try:
                obj = obj[int(part)]
            except (ValueError, IndexError):
                return None
        elif isinstance(obj, dict) and part in obj:
            obj = obj[part]
        else:
            return None
    return obj


def read_value(file, path, order, repo, state):
    p = Path(fill(file, order, repo, state))
    p = p if p.is_absolute() else Path(repo) / p
    if not p.exists():
        return None, str(p)
    if path is None:
        return True, str(p)
    return pointer(read_json(p), path), str(p)


def gate_step(order, name, owner_read=None, repo=REPO, state=STATE):
    _, step = step_of(order, name)
    check_order(order, repo)
    run = record(order, state, name, "run")
    if step.get("commands") and not (run and run["ok"]):
        raise SystemExit(f"step {name} has no finished run; the gate reads nothing")
    results = []
    for c in step["gate"].get("checks", []):
        actual, where = read_value(c["file"], c.get("path"), order, repo, state)
        try:
            ok = actual is not None and bool(OPS[c["op"]](actual, c.get("value")))
        except TypeError:
            ok = False
        results.append(dict(c, actual=actual, file_read=where, passed=ok))
    need_read = bool(step["gate"].get("owner_read"))
    read_ok = bool((owner_read or "").strip()) if need_read else True
    rec = dict(order=order["id"], step=name, time=now(), checks=results, owner_read_needed=need_read,
               owner_read=owner_read, question=step["gate"].get("question"),
               passed=all(r["passed"] for r in results) and read_ok, order_sha256=order_sha256(order))
    write_json(state_dir(order, state) / f"{name}.gate.json", rec)
    return rec


def override_step(order, name, words, reason, state=STATE):
    step_of(order, name)
    if not (words or "").strip() or not (reason or "").strip():
        raise SystemExit("an override needs the owner's words and a reason")
    rec = dict(order=order["id"], step=name, time=now(), words=words, reason=reason,
               gate_before=record(order, state, name, "gate"),
               effect="every row of this order is 'exploratory' or 'no reading'")
    write_json(state_dir(order, state) / f"{name}.override.json", rec)
    return rec


# ---------- rows

def tag_of(row, value, status, overridden):
    if value is None or (status is not None and status in row.get("no_reading_values", [])):
        return "no reading"
    if overridden or row["kind"] == "report_only":
        return "exploratory"
    return "confirmed"


def make_rows(order, repo=REPO, state=STATE):
    check_order(order, repo)
    for s in order["steps"]:
        if not step_cleared(order, state, s["name"]):
            raise SystemExit(f"step {s['name']} is not cleared; no row is written")
    over = overrides(order, state)
    gates = {s["name"]: (record(order, state, s["name"], "gate") or {}).get("passed") for s in order["steps"]}
    out = []
    for r in order["rows"]:
        value, where = read_value(r["file"], r["value"], order, repo, state)
        interval = read_value(r["file"], r["interval"], order, repo, state)[0] if r.get("interval") else None
        status = read_value(r["file"], r["status"], order, repo, state)[0] if r.get("status") else None
        out.append(dict(order=order["id"], row=r["name"], arm=r.get("arm"), value=value, interval=interval,
                        status=status, tag=tag_of(r, value, status, bool(over)), kind=r["kind"], gates=gates,
                        overrides=over, proof=[where] + [fill(p, order, repo, state) for p in r.get("proof", [])],
                        order_sha256=order_sha256(order), time=now()))
    path = state_dir(order, state) / "rows.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(x, sort_keys=True) + "\n" for x in out))
    os.replace(tmp, path)
    return out


# ---------- status

def status(order, state=STATE):
    lines = [f"order {order['id']}: {order['question']}",
             f"approved: {order['approval'].get('words')!r}"]
    for s in order["steps"]:
        run, gate, over = (record(order, state, s["name"], w) for w in ("run", "gate", "override"))
        r = "not run" if not run else ("run ok" if run["ok"] else "run FAILED")
        if not s.get("commands"):
            r = "no commands"
        g = "no gate record" if not gate else ("gate PASSED" if gate["passed"] else "gate FAILED")
        lines.append(f"  {s['name']:<8} {s['kind']:<5} {r:<11} {g:<15} {'OVERRIDDEN' if over else ''}".rstrip())
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["status", "check", "approve", "run", "gate", "override", "rows"])
    ap.add_argument("order")
    ap.add_argument("step", nargs="?")
    ap.add_argument("--go")
    ap.add_argument("--owner-read")
    ap.add_argument("--words")
    ap.add_argument("--reason")
    a = ap.parse_args(argv)
    order = load_order(a.order)
    if a.cmd in ("run", "gate", "override") and not a.step:
        raise SystemExit(f"{a.cmd} needs a step name")
    if a.cmd == "status":
        print(status(order))
    elif a.cmd == "check":
        check_order(order)
        print(f"order {order['id']}: {len(order['frozen'])} pinned files match; approved: {approved(order)}")
    elif a.cmd == "approve":
        if not (a.words or "").strip() or a.words.startswith(PENDING):
            raise SystemExit("approve needs the owner's words: --words \"...\"")
        check_order(dict(order, approval=dict(words=PENDING)))
        order["approval"] = dict(words=a.words, time=now(), order_sha256=order_sha256(order))
        write_json(a.order, order)
        print(f"approved with the words {a.words!r}; order hash {order['approval']['order_sha256'][:12]}")
    elif a.cmd == "run":
        rec = run_step(order, a.step, go=a.go)
        print(f"step {a.step}: {len(rec['commands'])} commands, ok. Next: loop.py gate {a.order} {a.step}")
    elif a.cmd == "gate":
        rec = gate_step(order, a.step, owner_read=a.owner_read)
        for c in rec["checks"]:
            print(f"  {'pass' if c['passed'] else 'FAIL'}  {c.get('note') or c['file']}: {c['actual']!r} "
                  f"{c['op']} {c.get('value')!r}")
        if rec["owner_read_needed"]:
            print(f"  {'pass' if rec['owner_read'] else 'FAIL'}  owner read: {rec['owner_read']!r}")
        if not rec["passed"]:
            print(f"gate of {a.step} FAILED. STOP. The order goes back to the owner.")
            raise SystemExit(3)
        print(f"gate of {a.step} passed")
    elif a.cmd == "override":
        override_step(order, a.step, a.words, a.reason)
        print(f"override of {a.step} recorded; every row of this order is now 'exploratory' or 'no reading'")
    else:
        for r in make_rows(order):
            print(f"  {r['tag']:<12} {r['row']}: {r['value']!r} {r['interval'] or ''}")


if __name__ == "__main__":
    main()
