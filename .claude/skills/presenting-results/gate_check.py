"""Deterministic gates for a mentor report. Exit 1 if any FAIL.

  G1 tropes      regex hits from the tropes list (mechanical ones only)
  G2 length      prose words <= --max-words
  G3 structure   template headings per experiment; every "### Result" has <!-- inv: id[, id] -->
  G4 coverage    every inventory row has a status; every `in` id is tagged in the report; every tag is in the inventory
  G5 sourced     every decimal or percent in a result section appears (rounded) in that section's inventory sources
  G6 repeats     numbers that also appear in the prior-report ledger must sit in a sentence that labels them as earlier
G5 and G6 print WARN lines for the reviewer; they fail only on G3/G4-style breakage.

Run from the repo root:
  .venv/bin/python .claude/skills/presenting-results/gate_check.py \
      output/results_2026-09/writeup/REPORT_persona_stages.md \
      --inventory output/results_2026-09/writeup/gate/INVENTORY.md \
      --sources output/results_2026-09 --ledger output/results_2026-09/writeup/gate/prior --max-words 2200
"""
import argparse, re, sys
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path

TEMPLATE = ["TLDR", "Background / Motivation", "Concrete question we are answering", "Methodology",
            "Results", "Global takeaways", "Next steps", "Questions"]
I = re.I
TROPES = [
    (r"[–—]", "em/en dash", 0), (r"[←-⇿]", "unicode arrow", 0), (r"°", "degree sign", 0),
    (r"[“”‘’]", "curly quote", 0),
    (r"\b(?:[Ww]e|[Oo]ur|[Uu]s|WE|OUR)\b", "collaborative we", 0),   # case-sensitive: "US" is a country
    (r"\bnot (?:just|only|merely)\b|n't just\b", "negative parallelism", I),
    (r"\b(?:two|three|four|five|six|seven)\s+(?:things|results|reasons|points|corrections|ways|lessons|takeaways)\b", "compulsive counting", I),
    (r"\b(?:notably|importantly|interestingly|crucially|fundamentally|remarkably|arguably|quietly|deeply)\b", "magic adverb / filler", I),
    (r"it'?s worth noting|it bears mentioning|here'?s the (?:thing|kicker|catch)|let'?s (?:dive|unpack|break)", "filler transition", I),
    (r"\b(?:delve|leverage|tapestry|landscape|paradigm|synergy|load-bearing|serves as|stands as)\b", "AI vocabulary", I),
    (r"\b(?:in conclusion|to sum up|in summary)\b", "signposted conclusion", I),
    (r"^#+\s*(?:[A-Za-z]+ \d+:\s*)?(?:What|Where|Why|How|When|Which|Whether)\b", "Wh-header", I),
    (r"\bthe [a-z]+ (?:paradox|trap|creep|divide|vacuum)\b", "invented label", I),
]
ALLOW_WE = "Concrete question we are answering"
LABEL = re.compile(r"\b(?:earlier|reported|corrections?|from my|before|as I|previous(?:ly)?|rechecks?)\b|\b\d{2}/\d{2}\b", re.I)
# A number after "-" or "/" counts only as the end of a range ("0.3-0.5", "3-5%"), not in "Llama-3.1".
NUM = re.compile(r"(?:(?<![\w.\-/])[-+]?|(?<=[\d%][-/]))(?:\d+\.\d+%?|\d+%)")
SRC_NUM = re.compile(r"(?<![\w.])-?\d+\.\d+(?:[eE][-+]?\d+)?%?|(?<![\w.])-?\d+%")
MAGNITUDE = re.compile(r"\|[^\s|]{1,10}\|\s*(?:[=≈~<>]|of|is|was)?\s*$")   # "|r| = 0.66"
SKIP = {("pct", 95.0), ("pct", 95)}
ARXIV = re.compile(r"\d{4}\.\d{4,5}")
SOURCE_SUFFIXES = {".json", ".jsonl", ".csv", ".tsv", ".txt", ".md", ".log"}   # read inside a source folder
BINARY_SUFFIXES = {".png", ".jpg", ".jpeg", ".pdf", ".parquet", ".npy", ".npz", ".docx", ".pt", ".safetensors"}


def mask(md):
    """Blank fenced code blocks and HTML comments; line numbers stay the same."""
    blank = lambda m: re.sub(r"[^\n]", "", m.group(0))
    md = re.sub(r"^```.*?^```[^\n]*$", blank, md, flags=re.S | re.M)
    return re.sub(r"<!--.*?-->", blank, md, flags=re.S)


def prose(md):
    md = re.sub(r"```.*?```", "", md, flags=re.S)
    md = re.sub(r"<!--.*?-->", "", md, flags=re.S)
    return re.sub(r"!\[[^\]]*\]\([^)]*\)(\{[^}]*\})?", "", md)


def rounded_forms(tok):
    """Signed rounded forms of a source number, plus ("abs", ...) magnitude forms.

    A report number must match with its sign; only a number written as a
    magnitude (e.g. "|r| = 0.66") may match on absolute value. A source number
    counts as a fraction (0.554 -> 55.4%) and as a percent (55.4 -> 55.4%).
    """
    pct_only = tok.endswith("%")
    x = Decimal(tok.rstrip("%"))
    out = set()

    def add(key, v, d):
        for mode in (ROUND_HALF_UP, ROUND_HALF_EVEN):
            for y in (float(v.quantize(Decimal(1).scaleb(-d), mode)), round(float(v), d)):
                out.add(key(y)); out.add(("abs", key(abs(y))))
    if not pct_only:
        for d in range(1, 7):
            add(lambda y: y, x, d)
        for d in range(0, 4):
            add(lambda y: ("pct", y), 100 * x, d)
    for d in range(0, 4):
        add(lambda y: ("pct", y), x, d)
    return out


def source_files(path):
    """Text files behind one inventory source cell: a file, a folder or a glob pattern."""
    if any(c in str(path) for c in "*?["):
        root = Path(path.anchor) if path.is_absolute() else Path(".")
        found = [p for p in root.glob(str(path.relative_to(root))) if p.is_file()]
    elif path.is_dir():
        found = [p for p in path.rglob("*") if p.is_file() and p.suffix in SOURCE_SUFFIXES]
    else:
        found = [path] if path.is_file() else []
    return sorted(p for p in found if p.suffix not in BINARY_SUFFIXES)


def file_numbers(paths):
    """Returns (number forms, source cells that gave no text file)."""
    s, missing = set(), []
    for p in paths:
        files = source_files(p)
        if not files:
            missing.append(str(p))
        for f in files:
            for tok in SRC_NUM.findall(f.read_text(errors="ignore").replace("−", "-")):
                try:
                    s |= rounded_forms(tok)
                except (InvalidOperation, ValueError, OverflowError):
                    pass
    return s, missing


def report_number_key(tok, magnitude=False):
    t = tok.lstrip("+")
    if t.endswith("%"):
        v = float(t[:-1]); d = len(t[:-1].split(".")[1]) if "." in t else 0
        return ("abs", ("pct", round(abs(v), d))) if magnitude else ("pct", round(v, d))
    v = float(t); d = len(t.split(".")[1])
    return ("abs", round(abs(v), d)) if magnitude else round(v, d)


def parse_inventory(path):
    """Returns (rows by id, problems). A row of the id table with fewer than 12 cells is a problem."""
    rows, problems, in_table = {}, [], False
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip().startswith("|"):
            in_table = False
            continue
        safe = re.sub(r"`[^`]*`", lambda m: m.group(0).replace("|", "\x00"), line.strip()).replace("\\|", "\x00")
        cells = [c.strip().replace("\x00", "|") for c in safe.strip("|").split("|")]
        if cells[0] == "id":
            in_table = True
            continue
        if not in_table or (cells[0] and set(cells[0]) <= set("-: ")):
            continue
        if len(cells) < 12:
            problems.append(f"inventory L{n} ('{cells[0][:30]}'): {len(cells)} cells, need 12")
            continue
        if cells[0] in rows:
            problems.append(f"inventory L{n}: id '{cells[0]}' is used twice")
            continue
        rows[cells[0]] = {"sources": [s.strip() for s in cells[2].split(";") if s.strip()],
                          "status": cells[10], "reason": cells[11]}
    return rows, problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("report"); ap.add_argument("--inventory", required=True)
    ap.add_argument("--sources", required=True); ap.add_argument("--ledger", required=True)
    ap.add_argument("--max-words", type=int, default=2200)
    a = ap.parse_args()
    md = Path(a.report).read_text().replace("−", "-")
    masked = mask(md); lines = masked.splitlines()
    fails, warns = {}, {}
    add = lambda d, g, m: d.setdefault(g, []).append(m)

    for i, ln in enumerate(lines, 1):  # G1
        if ln.startswith("!["):
            continue
        for pat, name, flags in TROPES:
            for m in re.finditer(pat, ln, flags=flags | re.M):
                if name == "collaborative we" and ALLOW_WE in ln:
                    continue
                add(fails, "G1 tropes", f"L{i} {name}: '{m.group(0)}'")

    n = len([w for w in prose(md).split() if re.search(r"\w", w)])  # G2: markup-only tokens are not words
    if n > a.max_words:
        add(fails, "G2 length", f"{n} prose words > {a.max_words}")

    exps = [e for e in re.split(r"(?:^|\n)(?=# )", masked) if e.startswith("# ")]  # G3
    if not exps:
        add(fails, "G3 structure", "no '# ' experiment heading in the report")
    tags = []
    for e in exps:
        title = e.splitlines()[0]
        heads = re.findall(r"^## (.+)$", e, flags=re.M)
        for h in TEMPLATE:
            if not any(x.startswith(h) for x in heads):
                add(fails, "G3 structure", f"{title[:50]}: missing '## {h}'")
    # The inv tag is an HTML comment, so read the result sections from the text with comments kept.
    code_free = re.sub(r"^```.*?^```[^\n]*$", lambda m: re.sub(r"[^\n]", "", m.group(0)), md, flags=re.S | re.M)
    for sec in re.split(r"\n(?=### )", code_free)[1:]:
        head = sec.splitlines()[0]
        if not head.startswith("### Result"):
            continue
        m = re.search(r"<!--\s*inv:\s*([^>]+?)\s*-->", sec)
        if not m:
            add(fails, "G3 structure", f"{head[:60]}: no <!-- inv: id --> tag")
            continue
        body = re.split(r"\n(?=#{1,2} )", sec)[0]
        tags.append((head, body, [t.strip() for t in m.group(1).split(",")]))

    inv, problems = parse_inventory(a.inventory)  # G4
    for p in problems:
        add(fails, "G4 coverage", p)
    tagged = {t for _, _, ids in tags for t in ids}
    for rid, r in inv.items():
        if r["status"] not in ("in", "out", "context"):
            add(fails, "G4 coverage", f"{rid}: status '{r['status']}'")
        if r["status"] == "out" and not r["reason"]:
            add(fails, "G4 coverage", f"{rid}: out with no reason")
        if r["status"] == "out" and rid in tagged:
            add(fails, "G4 coverage", f"{rid}: status out, but a result is tagged with it")
        if r["status"] == "in" and rid not in tagged and "methods" not in r["reason"]:
            add(fails, "G4 coverage", f"{rid}: status in, but no result is tagged with it")
    for t in sorted(tagged - set(inv)):
        add(fails, "G4 coverage", f"tag '{t}' is not in the inventory")

    src = Path(a.sources)  # G5
    for head, sec, ids in tags:
        pool, missing = file_numbers([src / s for rid in ids for s in inv.get(rid, {}).get("sources", [])])
        for p in missing:
            add(warns, "G5 sourced", f"{head[:45]}: source '{p}' gives no text file; not checked")
        body = "\n".join(l for l in prose(sec).splitlines() if not l.startswith("Plot:"))
        seen = set()
        for m in NUM.finditer(body):
            tok = m.group(0)
            if ARXIV.fullmatch(tok):  # arXiv ids are citations, not measurements
                continue
            line_start = body.rfind("\n", 0, m.start()) + 1
            before = body[line_start:m.start()]
            mag = not before.lstrip().startswith("|") and bool(MAGNITUDE.search(before))  # not a table cell
            k = report_number_key(tok, magnitude=mag)
            if (tok, mag) in seen:
                continue
            seen.add((tok, mag))
            if k not in pool and report_number_key(tok) not in SKIP:
                add(warns, "G5 sourced", f"{head[:45]}: '{tok}' not found in its sources"
                    + (" (with this sign)" if not mag else ""))

    ledger_files = sorted(Path(a.ledger).glob("*.txt"))  # G6
    if not ledger_files:
        add(warns, "G6 repeats", f"no .txt file in the ledger folder '{a.ledger}'; nothing was checked")
    ledger, _ = file_numbers(ledger_files)
    for i, ln in enumerate(lines, 1):
        if ln.startswith(("#", "![", "Plot:")):
            continue
        for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z(\[*`])", ln):  # the label must be in the number's sentence
            if LABEL.search(sent):
                continue
            for tok in NUM.findall(sent):
                if ARXIV.fullmatch(tok):
                    continue
                k = report_number_key(tok)
                if k in ledger and k not in (0.5, 1.0, ("pct", 0.0)):
                    add(warns, "G6 repeats", f"L{i} '{tok}' is in an earlier report; label it or drop it")

    print(f"{'gate':<16}{'result':<8}count")
    for g in ["G1 tropes", "G2 length", "G3 structure", "G4 coverage"]:
        print(f"{g:<16}{'FAIL' if g in fails else 'PASS':<8}{len(fails.get(g, []))}")
    for g in ["G5 sourced", "G6 repeats"]:
        print(f"{g:<16}{'WARN' if g in warns else 'PASS':<8}{len(warns.get(g, []))}")
    for d in (fails, warns):
        for g, ms in d.items():
            print(f"\n[{g}]"); [print("  " + m) for m in ms]
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
