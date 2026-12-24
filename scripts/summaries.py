"""The chapter summaries in docs/summaries/, checked and rendered for the study site.

The summaries are Markdown written to read well on GitHub. This module converts the small part of Markdown they use
into the HTML of site/book.html, "the book as a scroll", and makes their links work from the site: notebooks and
other repository files open on GitHub in a new tab, links between summaries jump within the page, and figures load
from the site's figures/ folder.

    python scripts/summaries.py     # check every summary; prints the problems, if any

build_study_assets.py calls write_book() to produce site/book.html.
"""
from __future__ import annotations

import html
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUMMARIES = ROOT / "docs" / "summaries"
REPO = "https://github.com/rouaaguesmi1/undrestanding-llms"
SITE = "https://rouaaguesmi1.github.io/undrestanding-llms/"

# key (as in study/kb.py), summary file, notebook (None for "beyond the book"), what the stop is
STOPS = [
    ("A", "A-pytorch.md", "00_pytorch_primer", "Appendix A"),
    ("1", "1-understanding-llms.md", "01_understanding_llms", "Chapter 1"),
    ("2", "2-working-with-text.md", "02_working_with_text", "Chapter 2"),
    ("3", "3-attention.md", "03_attention", "Chapter 3"),
    ("4", "4-gpt-model.md", "04_gpt_model", "Chapter 4"),
    ("5", "5-pretraining.md", "05_pretraining", "Chapter 5"),
    ("6", "6-classification.md", "06_finetune_classification", "Chapter 6"),
    ("7", "7-instructions.md", "07_finetune_instructions", "Chapter 7"),
    ("D", "D-training-loop.md", "08_training_loop_extras", "Appendix D"),
    ("E", "E-lora.md", "09_lora", "Appendix E"),
    ("X", "X-beyond-gpt2.md", None, "Beyond the book"),
]
FILE_KEY = {f: k for k, f, _, _ in STOPS}
# the level-2 headings every summary has, in this order ("the story of the chapter / appendix / stop")
SECTIONS = ["The story", "in one picture", "Numbers to remember", "Easy to get wrong", "Check yourself", "Go further"]
SECTION_IDS = ["story", "picture", "numbers", "pitfalls", "check", "further"]
# the interactive figures the site draws where a summary says <!-- viz: name -->
VIZ = {"autograd": "A", "datamix": "1", "embed": "2", "attnsteps": "3", "layernorm": "4", "shortcut": "4",
       "xent": "5", "lasttoken": "6", "template": "7", "clip": "D"}
# a demo on the hub that goes with each stop
HUB_DEMO = {"A": None, "1": None, "2": ("#text", "the sliding window and BPE"),
            "3": ("#attention", "the attention explorer"), "4": ("#sizes", "the sizes and shapes explorer"),
            "5": ("#training", "the training curves"), "6": ("#finetune", "the fine-tuning comparison"),
            "7": ("#finetune", "the collate demo"), "D": ("#training", "the learning-rate schedule"),
            "E": ("#finetune", "the LoRA rank explorer"), "X": None}


def notebook_url(stem: str) -> str:
    return f"{REPO}/blob/main/notebooks/{stem}.ipynb"


def esc(s: str) -> str:
    return html.escape(s, quote=False)


def attr(s: str) -> str:
    return html.escape(s, quote=True)


# ---------------------------------------------------------------------------------------------- reading the Markdown
LIST_ITEM = re.compile(r"^(\s*)([-*]|\d+\.) (.*)$")
HEADING = re.compile(r"^(#{1,4}) (.*)$")
VIZ_MARK = re.compile(r"^<!-- viz: ([a-z0-9]+) -->$")
DETAILS = re.compile(r"^<details><summary>(.*)</summary>$")
IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)\)")


def starts_block(line: str) -> bool:
    s = line.strip()
    return bool(HEADING.match(line) or LIST_ITEM.match(line) or s.startswith(("|", ">", "```", "<details", "</details"))
                or VIZ_MARK.match(s))


def split_row(line: str) -> list[str]:
    """Cells of a table row; a pipe written as \\| belongs to the cell."""
    s = line.strip()
    s = s[1:] if s.startswith("|") else s
    s = s[:-1] if s.endswith("|") and not s.endswith("\\|") else s
    return [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", s)]


def parse_list(lines: list[str], i: int) -> tuple[tuple, int]:
    first = LIST_ITEM.match(lines[i])
    indent, kind = len(first.group(1)), "ol" if first.group(2)[0].isdigit() else "ul"
    items: list[list] = []
    while i < len(lines):
        m = LIST_ITEM.match(lines[i])
        if m and len(m.group(1)) == indent:
            items.append([m.group(3).strip(), None])
            i += 1
        elif m and len(m.group(1)) > indent and items:
            items[-1][1], i = parse_list(lines, i)
        else:
            break
    return (kind, items), i


def parse(lines: list[str], i: int = 0, stop: str | None = None) -> tuple[list[tuple], int]:
    """Blocks: ('h', level, text) · ('p', text) · ('img', alt, src) · ('quote', text) · ('table', head, rows)
    · ('ul' or 'ol', items) · ('code', lang, text) · ('viz', name) · ('details', summary_html, blocks)."""
    out: list[tuple] = []
    while i < len(lines):
        line, s = lines[i], lines[i].strip()
        if stop is not None and s == stop:
            return out, i + 1
        if not s:
            i += 1
        elif m := HEADING.match(line):
            out.append(("h", len(m.group(1)), m.group(2).strip()))
            i += 1
        elif s.startswith("```"):
            lang, j = s[3:].strip(), i + 1
            while j < len(lines) and not lines[j].strip().startswith("```"):
                j += 1
            out.append(("code", lang, "\n".join(lines[i + 1:j])))
            i = j + 1
        elif m := VIZ_MARK.match(s):
            out.append(("viz", m.group(1)))
            i += 1
        elif m := DETAILS.match(s):
            inner, i = parse(lines, i + 1, stop="</details>")
            out.append(("details", m.group(1), inner))
        elif s.startswith(">"):
            buf = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                buf.append(lines[i].strip()[1:].strip())
                i += 1
            out.append(("quote", " ".join(buf)))
        elif s.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(split_row(lines[i]))
                i += 1
            out.append(("table", rows[0], rows[2:]))
        elif LIST_ITEM.match(line):
            block, i = parse_list(lines, i)
            out.append(block)
        else:
            buf = []
            while i < len(lines) and lines[i].strip() and not starts_block(lines[i]):
                buf.append(lines[i].strip())
                i += 1
            text = " ".join(buf)
            m = IMAGE.fullmatch(text)
            out.append(("img", m.group(1), m.group(2)) if m else ("p", text))
    return out, i


def read(file: str) -> tuple[str, list[tuple]]:
    """The summary's H1 title and its blocks."""
    lines = (SUMMARIES / file).read_text(encoding="utf-8").split("\n")
    blocks, _ = parse(lines)
    if not blocks or blocks[0][:2] != ("h", 1):
        raise ValueError(f"{file} must start with a '# ' title")
    return blocks[0][2], blocks[1:]


# ------------------------------------------------------------------------------------------------ links and inline
def link_target(url: str) -> tuple[str, bool]:
    """Where a summary link points from site/book.html, and whether it opens in a new tab."""
    if url.startswith(SITE):
        rest = url[len(SITE):]
        return ("index.html" + rest if rest.startswith("#") else rest or "index.html"), False
    if url.startswith(("http://", "https://", "mailto:")):
        return url, True
    if url.startswith("#"):
        return url, False
    path, _, frag = url.partition("#")
    if path in FILE_KEY:
        return f"#ch-{FILE_KEY[path]}", False
    if path == "README.md":
        return "#contents", False
    rel = (SUMMARIES / path).resolve().relative_to(ROOT).as_posix()
    return f"{REPO}/blob/main/{rel}" + (f"#{frag}" if frag else ""), True


def anchor(url: str, inner_html: str) -> str:
    href, new_tab = link_target(url)
    extra = ' target="_blank" rel="noopener"' if new_tab else ""
    return f'<a href="{attr(href)}"{extra}>{inner_html}</a>'


def figure_src(src: str) -> str:
    """figures/x.png for the published site; book.html falls back to ../figures/ when opened from a clone."""
    rel = (SUMMARIES / src).resolve().relative_to(ROOT).as_posix()
    if not rel.startswith("figures/"):
        raise ValueError(f"images must live in figures/: {src}")
    return rel


def inline(text: str) -> str:
    """Code spans, links, bold and italics; everything else is escaped."""
    slots: list[str] = []

    def keep(s: str) -> str:
        slots.append(s)
        return f"\x00{len(slots) - 1}\x00"

    def fmt(t: str) -> str:
        t = re.sub(r"`([^`]+)`", lambda m: keep(f"<code>{esc(m.group(1))}</code>"), t)
        t = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", lambda m: keep(anchor(m.group(2), fmt(m.group(1)))), t)
        t = esc(t)
        t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
        return re.sub(r"(?<![\w*])\*(?![\s*])(.+?)(?<![\s*])\*(?![\w*])", r"<em>\1</em>", t)

    out = fmt(text)
    while "\x00" in out:
        out = re.sub(r"\x00(\d+)\x00", lambda m: slots[int(m.group(1))], out)
    return out


# ---------------------------------------------------------------------------------------------------- blocks to HTML
def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def section_id(key: str, heading: str) -> str:
    """'3.4 · Self-attention…' → s-3-4; other headings → their slug, prefixed with the chapter."""
    m = re.match(r"^([0-9A-Z]+)\.(\d+) ", heading)
    return f"s-{m.group(1).lower()}-{m.group(2)}" if m else f"ch-{key.lower()}-{slug(heading)}"


def heading_html(text: str, fmt=None) -> str:
    """'3.4 · Self-attention…' → the section number in its own span, then the title; other headings as written.
    The contents pass fmt=esc: a link inside their own links would not be valid HTML."""
    fmt = fmt or inline
    m = re.match(r"^([0-9A-Z]+\.\d+) · (.+)$", text)
    return f'<span class="sn">{m.group(1)}</span> {fmt(m.group(2))}' if m else fmt(text)


def list_html(kind: str, items: list) -> str:
    lis = "".join(f"<li>{inline(text)}{list_html(*sub) if sub else ''}</li>" for text, sub in items)
    return f"<{kind}>{lis}</{kind}>"


def table_html(head: list[str], rows: list[list[str]]) -> str:
    th = "".join(f"<th>{inline(c)}</th>" for c in head)
    body = "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="scroll"><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def flow_html(mermaid: str) -> str:
    nodes = re.findall(r'\w+\["([^"]+)"\]', mermaid)
    if not nodes:
        raise ValueError("a mermaid block needs quoted nodes: a[\"…\"] --> b[\"…\"]")
    return '<ol class="flow">' + "".join(f"<li>{esc(n)}</li>" for n in nodes) + "</ol>"


def cards_html(head: list[str], row: list[str]) -> str:
    names = ["before", "now", "next"]
    return '<div class="bnn">' + "".join(
        f'<div class="{names[i]}"><b>{esc(h)}</b>{inline(c)}</div>' for i, (h, c) in enumerate(zip(head, row))) + "</div>"


def blocks_html(key: str, blocks: list[tuple]) -> str:
    out, i = [], 0
    while i < len(blocks):
        b = blocks[i]
        kind = b[0]
        if kind == "h":
            level, text = b[1], b[2]
            tag = {2: "h3", 3: "h4", 4: "h5"}[level]
            hid = (f"ch-{key.lower()}-{SECTION_IDS[next(j for j, s in enumerate(SECTIONS) if s in text)]}"
                   if level == 2 and any(s in text for s in SECTIONS) else section_id(key, text))
            out.append(f'<{tag} id="{hid}">{heading_html(text)}</{tag}>')
        elif kind == "p":
            out.append(f"<p>{inline(b[1])}</p>")
        elif kind == "img":
            alt, src = b[1], figure_src(b[2])
            cap = ""
            if i + 1 < len(blocks) and blocks[i + 1][0] == "p" and re.fullmatch(r"\*[^*].*[^*]\*", blocks[i + 1][1]):
                cap = f"<figcaption>{inline(blocks[i + 1][1][1:-1])}</figcaption>"
                i += 1
            out.append(f'<figure class="fig"><img src="{attr(src)}" alt="{attr(alt)}" loading="lazy" '
                       f'onerror="this.onerror=null;this.src=\'../{attr(src)}\'">{cap}</figure>')
        elif kind == "quote":
            text = re.sub(r"^\*\*In one sentence:\*\*\s*", "", b[1])
            out.append(f'<p class="one"><span class="sr">In one sentence: </span>{inline(text)}</p>')
        elif kind == "table":
            head, rows = b[1], b[2]
            if head[0] == "Before" and head[-1] == "Next" and len(rows) == 1:
                out.append(cards_html(head, rows[0]))
            else:
                out.append(table_html(head, rows))
        elif kind in ("ul", "ol"):
            out.append(list_html(kind, b[1]))
        elif kind == "code":
            out.append(flow_html(b[2]) if b[1] == "mermaid" else f"<pre><code>{esc(b[2])}</code></pre>")
        elif kind == "viz":
            out.append(f'<div class="viz" data-viz="{attr(b[1])}"></div>')
        elif kind == "details":
            out.append(f'<details class="cx"><summary>{b[1]}</summary><div class="body">{blocks_html(key, b[2])}</div></details>')
        i += 1
    return "\n".join(out)


# ---------------------------------------------------------------------------------------------------- the whole page
def chapter_parts(title: str) -> tuple[str, str]:
    """'Chapter 3 · Coding attention mechanisms' → ('Chapter 3', 'Coding attention mechanisms')."""
    kicker, _, name = title.partition(" · ")
    return kicker, name


def chapter_html(key: str, file: str, notebook: str | None, what: str) -> tuple[str, str, list[tuple[str, str]]]:
    """The <section> of one stop, its short title for the contents, and its numbered sections."""
    title, blocks = read(file)
    kicker, name = chapter_parts(title)
    body = blocks_html(key, blocks)
    nb = (f'<a class="nb" href="{attr(notebook_url(notebook))}" target="_blank" rel="noopener">Notebook {esc(notebook)}'
          f'<span class="ext" aria-hidden="true">↗</span><span class="sr"> (opens in a new tab)</span></a>') if notebook else ""
    demo = HUB_DEMO.get(key)
    links = [f'<a class="btn" href="{attr(notebook_url(notebook))}" target="_blank" rel="noopener">Open the notebook'
             f'<span aria-hidden="true">↗</span></a>'] if notebook else []
    if demo:
        links.append(f'<a class="btn" href="index.html{demo[0]}">Try {esc(demo[1])}</a>')
    links.append(f'<a class="btn" href="index.html?quiz={attr(key)}#quiz">Quiz this '
                 f'{"stop" if key == "X" else what.split()[0].lower()}</a>')
    subs = [(section_id(key, b[2]), b[2]) for b in blocks if b[0] == "h" and b[1] == 3 and re.match(r"^[0-9A-Z]+\.\d+ ", b[2])]
    html_ = (f'<section class="chap" id="ch-{key}" data-key="{attr(key)}" aria-labelledby="ch-{key}-t">\n'
             f'<p class="k"><span>{esc(kicker)}</span>{nb}</p>\n<h2 id="ch-{key}-t">{esc(name)}</h2>\n{body}\n'
             f'<div class="row go">{"".join(links)}</div>\n</section>')
    return html_, name, subs


def toc_html(entries: list[tuple[str, str, str, list[tuple[str, str]]]]) -> str:
    items = []
    for key, what, name, subs in entries:
        short = {"Beyond the book": "Beyond"}.get(what, what.replace("Chapter ", "Ch ").replace("Appendix ", "App "))
        sub = "".join(f'<li><a href="#{sid}">{heading_html(t, esc)}</a></li>' for sid, t in subs)
        sub = f'<ol class="sub">{sub}</ol>' if sub else ""
        mark = "+" if key == "X" else key
        items.append(f'<li data-key="{attr(key)}"><a href="#ch-{key}"><span class="no" aria-hidden="true">{esc(mark)}</span>'
                     f'<span class="tk">{esc(short)}</span> <span class="tn">{esc(name)}</span></a>{sub}</li>')
    return '<ol class="top">' + "".join(items) + "</ol>"


def write_book(template: Path, shared_css_from: Path, out: Path) -> None:
    """site/book.html: every summary, in reading order, inside site/book_template.html."""
    page = template.read_text(encoding="utf-8")
    css = re.search(r"<style>\n?(.*?)</style>", shared_css_from.read_text(encoding="utf-8"), re.S).group(1)
    entries, chapters = [], []
    for key, file, notebook, what in STOPS:
        sec, name, subs = chapter_html(key, file, notebook, what)
        chapters.append(sec)
        entries.append((key, what, name, subs))
    for marker, value in (("/*__SHARED_CSS__*/", css), ("<!--__TOC__-->", toc_html(entries)),
                          ("<!--__CHAPTERS__-->", "\n".join(chapters))):
        if page.count(marker) != 1:
            raise SystemExit(f"{template} must contain {marker} exactly once")
        page = page.replace(marker, value)
    out.write_text(page, encoding="utf-8")


# ------------------------------------------------------------------------------------------- notebooks and checking
def problems() -> list[str]:
    """Everything that would break the site or the GitHub view of the summaries."""
    out = []
    files = {p.name for p in SUMMARIES.glob("*.md")} - {"README.md"}
    if files != set(FILE_KEY):
        out.append(f"summary files {sorted(files)} do not match STOPS {sorted(FILE_KEY)}")
    for key, file, notebook, what in STOPS:
        if file not in files:
            continue
        text = (SUMMARIES / file).read_text(encoding="utf-8")
        try:
            title, blocks = read(file)
        except ValueError as e:
            out.append(str(e))
            continue
        if not title.startswith(what + " · "):
            out.append(f"{file}: the title should start with '{what} · '")
        h2 = [b[2] for b in blocks if b[0] == "h" and b[1] == 2]
        found = [next((s for s in SECTIONS if s in h), None) for h in h2]
        if found != SECTIONS:
            out.append(f"{file}: level-2 sections are {h2}, expected one per {SECTIONS}, in order")
        if not blocks or blocks[0][0] != "quote" or not blocks[0][1].startswith("**In one sentence:**"):
            out.append(f"{file}: the first block must be '> **In one sentence:** …'")
        if len(blocks) < 2 or blocks[1][0] != "table" or blocks[1][1][0] != "Before":
            out.append(f"{file}: the second block must be the Before | … | Next table")
        if notebook and f"../../notebooks/{notebook}.ipynb" not in text:
            out.append(f"{file}: no link to its notebook {notebook}")
        for name in re.findall(r"<!-- viz: ([a-z0-9]+) -->", text):
            if VIZ.get(name) != key:
                out.append(f"{file}: unknown interactive figure '{name}'")
        for url in re.findall(r"\]\(([^)\s]+)\)", text):
            if url.startswith(("http://", "https://", "#")):
                continue
            path = url.partition("#")[0]
            if not (SUMMARIES / path).resolve().exists():
                out.append(f"{file}: broken link {url}")
        if "$" in text:
            out.append(f"{file}: '$' can start maths on GitHub; write 'dollars'")
        lines = text.split("\n")
        for n, (a, b) in enumerate(zip(lines, lines[1:]), 2):
            if LIST_ITEM.match(a) and b.strip() and not LIST_ITEM.match(b):
                out.append(f"{file}:{n}: a list must end with a blank line")
            if a.startswith("<details>") and b.strip():
                out.append(f"{file}:{n}: leave a blank line after <summary> so GitHub renders the answer")
    return out


if __name__ == "__main__":
    found = problems()
    print("\n".join(found) if found else f"{len(STOPS)} summaries OK")
    sys.exit(1 if found else 0)
