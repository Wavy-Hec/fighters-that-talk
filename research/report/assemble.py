"""Assemble the report page from section fragments, validate them, and build the sources list.

Usage: python3 assemble.py [--out PATH] [--bare]
Writes a standalone page (with its own <!doctype html> skeleton) to ../fighters-that-talk.html
by default. --bare writes only the page body, the form an Artifact host wraps itself.
Prints a validation report. Missing writer sections are replaced by a visible placeholder.
"""
import html
import json
import os
import re
import sys
from html.parser import HTMLParser

R = os.path.dirname(os.path.abspath(__file__))
OUT_DEFAULT = os.path.normpath(os.path.join(R, "..", "fighters-that-talk.html"))

W = json.load(open(os.path.join(R, "all_works.json")))
B = json.load(open(os.path.join(R, "bib_fixes.json"))) if os.path.exists(os.path.join(R, "bib_fixes.json")) else {}
for k, f in B.items():
    if k not in W:
        continue
    for fld in ("title", "authors", "year", "venue"):
        if f.get(fld):
            W[k][fld] = f[fld]
    if f.get("url"):
        W[k]["cite_url"] = f["url"]
    W[k]["author_short"] = f.get("author_short") or W[k]["authors"]
for k, w in W.items():
    w.setdefault("author_short", w["authors"])

SKELETON_OPEN = (
    '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
    '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
    "<style>:root{color-scheme:light;padding-top:env(safe-area-inset-top);padding-bottom:env(safe-area-inset-bottom)}"
    "body{margin:0;font:14px system-ui}img{max-width:100%}[hidden]{display:none!important}</style>\n"
    "</head>\n<body>\n"
)
SKELETON_CLOSE = "\n</body>\n</html>\n"

SECTIONS = [
    ("s1", "1", "What I'd build", "editor/s1.html", False),
    ("s2", "2", "Fighting games and duels", "sections_out/s2.html", True),
    ("s3", "3", "Training agents against each other", "sections_out/s3.html", True),
    ("s4", "4", "3D physics fighters", "sections_out/s4.html", True),
    ("s5", "5", "Communication", "editor/s5-intro.html", False),
    ("s5-1", "5.1", "How agents learn to talk", "sections_out/s5-1.html", True),
    ("s5-2", "5.2", "Talking to rivals", "sections_out/s5-2.html", True),
    ("s5-3", "5.3", "Teammates in 2v2", "sections_out/s5-3.html", True),
    ("s5-4", "5.4", "Feints and bluffs", "sections_out/s5-4.html", True),
    ("s5-5", "5.5", "Language models", "sections_out/s5-5.html", True),
    ("s6", "6", "Games where players train fighters", "sections_out/s6.html", True),
    ("s7", "7", "Stack and compute budget", "sections_out/s7.html", True),
    ("s8", "8", "Open problems you could own", "editor/s8.html", False),
    ("s9", "9", "How this review was made", "editor/s9.html", False),
    ("s10", "10", "Sources", None, False),
]

ALLOWED = {
    "section": set(), "h2": set(), "h3": set(), "h4": set(), "p": {"aside-title"}, "ul": set(), "ol": set(), "li": set(),
    "strong": set(), "em": set(), "code": set(), "a": {"cite"}, "table": {"t"}, "thead": set(), "tbody": set(),
    "tr": set(), "th": set(), "td": set(), "div": {"table-wrap"}, "aside": {"implications", "open", "note"},
    "span": {"flag"}, "br": set(),
}
ALLOWED_ATTRS = {"href", "class", "data-src", "id"}
BANNED = [r"groundbreaking", r"revolutionar", r"game-changer", r"cutting-edge", r"unprecedented", r"worth noting",
          r"honest caveat", r"it'?s important to note", r"—", r"\bnone exists\b", r"\bnobody has\b", r"\bno one has\b"]


class Checker(HTMLParser):
    def __init__(self, strict):
        super().__init__(convert_charrefs=True)
        self.strict = strict
        self.problems = []
        self.cites = []  # (id, href)
        self.stack = []
        self.counts = {"implications": 0, "open": 0}
        self.rows_in_table = 0
        self.in_tbody = False
        self.text = []
        self.ids = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag not in ("br",):
            self.stack.append(tag)
        if a.get("id"):
            self.ids.append(a["id"])
        if self.strict:
            if tag not in ALLOWED:
                self.problems.append(f"disallowed tag <{tag}>")
            else:
                for k in a:
                    if k not in ALLOWED_ATTRS:
                        self.problems.append(f"disallowed attribute {k} on <{tag}>")
                for c in (a.get("class") or "").split():
                    if c not in ALLOWED[tag]:
                        self.problems.append(f"disallowed class {c!r} on <{tag}>")
        cls = (a.get("class") or "").split()
        if tag == "aside":
            for c in ("implications", "open"):
                if c in cls:
                    self.counts[c] += 1
        if tag == "tbody":
            self.in_tbody = True
            self.rows_in_table = 0
        if tag == "tr" and self.in_tbody:
            self.rows_in_table += 1
        if tag == "a" and "cite" in cls:
            self.cites.append((a.get("data-src"), a.get("href")))

    def handle_endtag(self, tag):
        if tag == "tbody":
            self.in_tbody = False
            if self.strict and self.rows_in_table > 8:
                self.problems.append(f"table with {self.rows_in_table} rows (max 8)")
        if self.stack and self.stack[-1] == tag:
            self.stack.pop()
        elif tag in self.stack:
            self.problems.append(f"mis-nested </{tag}>")
            while self.stack and self.stack.pop() != tag:
                pass
        else:
            self.problems.append(f"stray </{tag}>")

    def handle_data(self, data):
        self.text.append(data)


def norm_url(u):
    u = (u or "").strip().lower()
    u = re.sub(r"^https?://", "", u)
    u = re.sub(r"^www\.", "", u)
    m = re.search(r"arxiv\.org/(?:abs|html|pdf)/(\d{4}\.\d{4,5})", u)
    if m:
        return "arxiv:" + m.group(1)
    u = u.replace("raw.githubusercontent.com/vladfi1/slippi-ai/main/readme.md", "github.com/vladfi1/slippi-ai")
    u = re.sub(r"[#?].*$", "", u) if "plos" not in u and "ijcai" not in u else u
    return u.rstrip("/")


def norm_title(t):
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()[:70]


# canonical ids: group entries describing the same work
canon = {}
key_to_canon = {}
for wid in W:  # insertion order follows thread order
    w = W[wid]
    keys = ["u:" + norm_url(w["cite_url"]), "t:" + norm_title(w["title"])]
    found = next((key_to_canon[k] for k in keys if k in key_to_canon), None)
    c = found or wid
    canon[wid] = c
    for k in keys:
        key_to_canon.setdefault(k, c)

STATUS_RANK = {"corrected": 2, "confirmed": 1}


def status_of(cid):
    members = [k for k, c in canon.items() if c == cid]
    sts = [W[k]["check_status"] for k in members]
    if "corrected" in sts:
        return "corrected"
    if "confirmed" in sts:
        return "confirmed"
    return "added"


def main():
    out = OUT_DEFAULT
    if "--out" in sys.argv:
        out = sys.argv[sys.argv.index("--out") + 1]
    report = []
    all_problems = 0
    frags = {}
    for sid, num, title, path, strict in SECTIONS:
        if path is None:
            continue
        p = os.path.join(R, path)
        if not os.path.exists(p):
            report.append(f"[{sid}] MISSING {path}")
            all_problems += 1
            frags[sid] = f'<section id="{sid}"><h{3 if sid.startswith("s5-") else 2}>{num} {html.escape(title)}</h{3 if sid.startswith("s5-") else 2}><p><em>This section is not ready yet.</em></p></section>'
            continue
        frags[sid] = open(p, encoding="utf-8").read().strip()

    cited_order = []  # (section id, canonical id)
    for sid, num, title, path, strict in SECTIONS:
        if sid not in frags:
            continue
        frag = frags[sid].replace("{{S5_SUBSECTIONS}}", "")
        chk = Checker(strict)
        chk.feed(frag)
        chk.close()
        probs = list(chk.problems)
        if chk.stack:
            probs.append(f"unclosed tags: {chk.stack}")
        exp_open = f'<section id="{sid}">'
        if not frag.startswith(exp_open):
            probs.append(f"does not start with {exp_open}")
        if strict:
            for c in ("implications", "open"):
                if chk.counts[c] != 1:
                    probs.append(f"{chk.counts[c]} aside.{c} (expected 1)")
            for i in chk.ids:
                if i != sid and not i.startswith(sid + "-"):
                    probs.append(f"id {i!r} not prefixed with {sid}")
        text = " ".join(chk.text)
        for b in BANNED:
            for m in re.finditer(b, text, flags=re.I):
                ctx = text[max(0, m.start() - 60): m.end() + 60].replace("\n", " ")
                probs.append(f"style: /{b}/ in ...{ctx}...")
        for did, href in chk.cites:
            if did not in W:
                probs.append(f"cite with unknown data-src {did!r} ({href})")
                continue
            if href != W[did]["cite_url"]:
                probs.append(f"cite {did}: href {href!r} != cite_url {W[did]['cite_url']!r}")
            cited_order.append((sid, canon[did]))
        words = len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]*", text))
        report.append(f"[{sid}] words~{words} cites={len(chk.cites)} problems={len(probs)}")
        for pr in probs:
            report.append(f"    - {pr}")
        all_problems += len(probs)

    # numbering of sources by first citation
    numbered = {}
    groups = []  # (section label, [canonical ids])
    label_of = {sid: (num, title) for sid, num, title, _, _ in SECTIONS}
    for sid, cid in cited_order:
        if cid in numbered:
            continue
        numbered[cid] = len(numbered) + 1
        if not groups or groups[-1][0] != sid:
            groups.append((sid, []))
        groups[-1][1].append(cid)

    def entry(cid, n=None):
        w = W[cid]
        st = status_of(cid)
        badge = {"confirmed": '<span class="badge b-ok">checked</span>',
                 "corrected": '<span class="badge b-corr">checked, corrected</span>',
                 "added": '<span class="badge b-added">added by checker</span>'}[st]
        venue = w.get("venue") or ""
        venue_html = f' <span class="src-venue">{html.escape(venue)}.</span>' if venue else ""
        num_html = f'<span class="src-n">[{n}]</span>' if n else ""
        return (f'<li id="src-{n or cid}">{num_html}{html.escape(w["author_short"])} ({html.escape(str(w["year"]))}). '
                f'<a class="src-title" href="{html.escape(w["cite_url"], quote=True)}">{html.escape(w["title"])}</a>.'
                f'{venue_html} {badge}</li>')

    src = ['<section id="s10"><h2>10. Sources</h2>',
           '<p class="src-legend">Sources are numbered in order of first citation and grouped by the section that first cites them. '
           '<span class="badge b-ok">checked</span> means a checker opened the source and confirmed what the research said about it. '
           '<span class="badge b-corr">checked, corrected</span> means the checker corrected some detail, and the text above uses the corrected version. '
           '<span class="badge b-added">added by checker</span> means a checker found the work missing from the research and checked it.</p>']
    for sid, cids in groups:
        num, title = label_of[sid]
        src.append(f'<div class="src-group"><h3>{num} {html.escape(title)}</h3><ol class="src">')
        src.extend(entry(c, numbered[c]) for c in cids)
        src.append("</ol></div>")
    uncited = []
    seen = set()
    for wid in W:
        c = canon[wid]
        if c in numbered or c in seen:
            continue
        seen.add(c)
        uncited.append(c)
    src.append(f'<details class="more"><summary>Also checked, not cited above ({len(uncited)})</summary><ol class="src">')
    src.extend(entry(c) for c in uncited)
    src.append("</ol></details></section>")
    frags["s10"] = "\n".join(src)

    # build main
    s5_subs = "\n".join(frags[s] for s in ("s5-1", "s5-2", "s5-3", "s5-4", "s5-5"))
    main_parts = []
    for sid, *_ in SECTIONS:
        if sid.startswith("s5-"):
            continue
        f = frags[sid]
        if sid == "s5":
            f = f.replace("{{S5_SUBSECTIONS}}", s5_subs)
        main_parts.append(f)
    main_html = "\n\n".join(main_parts)

    toc = ['<ol>']
    for sid, num, title, _, _ in SECTIONS:
        sub = ' class="sub"' if sid.startswith("s5-") else ""
        toc.append(f'<li{sub}><a href="#{sid}"><span class="toc-n">{num}</span><span>{html.escape(title)}</span></a></li>')
    toc.append("</ol>")

    n_entries = len(W)
    n_distinct = len(set(canon.values()))
    stc = {}
    for w in W.values():
        stc[w["check_status"]] = stc.get(w["check_status"], 0) + 1
    subs = {
        "{{N_ENTRIES}}": str(n_entries), "{{N_DISTINCT}}": str(n_distinct),
        "{{N_CONFIRMED}}": str(stc.get("confirmed", 0)), "{{N_CORRECTED}}": str(stc.get("corrected", 0)),
        "{{N_ADDED}}": str(stc.get("added_by_checker", 0)), "{{N_CITED}}": str(len(numbered)),
    }
    shell = open(os.path.join(R, "shell.html"), encoding="utf-8").read()
    page = shell.replace("{{TOC}}", "\n".join(toc)).replace("{{MAIN}}", main_html)
    for k, v in subs.items():
        page = page.replace(k, v)
    leftover = re.findall(r"\{\{[A-Z0-9_]+\}\}", page)
    if leftover:
        report.append(f"leftover placeholders: {sorted(set(leftover))}")
        all_problems += 1
    ids = set(re.findall(r'\bid="([^"]+)"', page))
    for target in sorted(set(re.findall(r'href="#([^"]+)"', page)) - ids):
        report.append(f"link to a section that does not exist: #{target}")
        all_problems += 1
    if "--bare" not in sys.argv:
        page = SKELETON_OPEN + page + SKELETON_CLOSE
    open(out, "w", encoding="utf-8").write(page)
    report.append(f"entries={n_entries} distinct={n_distinct} cited={len(numbered)} uncited={len(uncited)} statuses={stc}")
    report.append(f"total problems={all_problems}; wrote {out} ({len(page)} bytes)")
    print("\n".join(report))
    return 1 if all_problems else 0  # so that a script or CI can tell that the page is broken


if __name__ == "__main__":
    sys.exit(main())
