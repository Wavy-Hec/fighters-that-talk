"""Convert the assembled report HTML into a markdown-like text file for reviewers.

Usage: python3 to_text.py IN.html OUT.md
Keeps headings, paragraphs, lists, tables (as pipe rows) and links as [text](url){data-src}.
Drops the style, script and the sources section's long tail (the 'Also checked' list).
"""
import re
import sys
from html.parser import HTMLParser


class T(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out = []
        self.skip = 0
        self.href = None
        self.dsrc = None
        self.link_text = []
        self.in_link = False
        self.row = None
        self.cell = None
        self.list_depth = 0

    def w(self, s):
        if self.cell is not None:
            self.cell.append(s)
        elif self.in_link:
            self.link_text.append(s)
        else:
            self.out.append(s)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in ("style", "script") or (tag == "details" and "more" in (a.get("class") or "")):
            self.skip += 1
            return
        if self.skip:
            return
        if a.get("id") and tag in ("section",):
            self.w(f"\n\n<!-- section {a['id']} -->\n")
        if tag in ("h1", "h2", "h3", "h4"):
            self.w("\n\n" + "#" * int(tag[1]) + " ")
        elif tag == "p":
            self.w("\n\n")
        elif tag in ("ul", "ol"):
            self.list_depth += 1
        elif tag == "li":
            self.w("\n" + "  " * (self.list_depth - 1) + "- ")
        elif tag == "tr":
            self.row = []
        elif tag in ("td", "th"):
            self.cell = []
        elif tag == "br":
            self.w(" ")
        elif tag == "a":
            self.href = a.get("href")
            self.dsrc = a.get("data-src")
            self.in_link = True
            self.link_text = []
        elif tag == "aside":
            self.w(f"\n\n[{(a.get('class') or 'aside').upper()} BOX]")
        elif tag == "span" and "flag" in (a.get("class") or ""):
            self.w(" [flag: ")
        elif tag == "figure":
            self.w("\n\n[FIGURE]")

    def handle_endtag(self, tag):
        if tag in ("style", "script"):
            self.skip = max(0, self.skip - 1)
            return
        if tag == "details" and self.skip:
            self.skip -= 1
            return
        if self.skip:
            return
        if tag == "a" and self.in_link:
            self.in_link = False
            text = "".join(self.link_text).strip()
            ref = f"]({self.href})" + (f"{{{self.dsrc}}}" if self.dsrc else "")
            self.w(f"[{text}{ref}")
        elif tag in ("td", "th") and self.cell is not None:
            self.row.append(re.sub(r"\s+", " ", "".join(self.cell)).strip())
            self.cell = None
        elif tag == "tr" and self.row is not None:
            self.out.append("\n| " + " | ".join(self.row) + " |")
            self.row = None
        elif tag in ("ul", "ol"):
            self.list_depth = max(0, self.list_depth - 1)
        elif tag == "span":
            pass
        elif tag == "aside":
            self.w("\n[END BOX]")

    def handle_data(self, data):
        if self.skip:
            return
        if self.out and self.out[-1].endswith(" [flag: "):
            self.w(data.strip() + "]")
            return
        self.w(re.sub(r"\s+", " ", data))


def main():
    src, dst = sys.argv[1], sys.argv[2]
    t = T()
    t.feed(open(src, encoding="utf-8").read())
    text = "".join(t.out)
    text = re.sub(r"\n{3,}", "\n\n", text)
    open(dst, "w", encoding="utf-8").write(text.strip() + "\n")
    print(f"wrote {dst}: {len(text)} chars")


if __name__ == "__main__":
    main()
