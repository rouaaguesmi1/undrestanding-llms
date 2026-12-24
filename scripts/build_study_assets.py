"""Generate the study assets from the single knowledge base in study/kb.py.

    python scripts/build_study_assets.py

writes
    docs/GLOSSARY.md        every concept, A to Z, with its chapter and where to study it
    study/flashcards.csv    the cards as an Anki deck (File → Import; fields: Front, Back, Tags)
    site/index.html         the interactive study site, from site/template.html with the knowledge base inlined
    site/kb.json            the same knowledge base as a file, for a hosted copy of site/template.html
    site/book.html          "the book as a scroll": every chapter summary in docs/summaries/, from site/book_template.html
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from study.kb import CARDS, CHAPTER_ORDER, CHAPTERS, CONCEPTS, card_id, validate  # noqa: E402


def notebook_link(where: str, prefix: str) -> str:
    if not where:
        return f"[PAPER §8]({prefix}docs/PAPER.md#8-what-changed-after-gpt-2)"
    nb, _, section = where.partition(" ")
    stem = next(v[1] for v in CHAPTERS.values() if v[1] and v[1].startswith(nb))
    return f"[{stem} {section}]({prefix}notebooks/{stem}.ipynb)"


def write_glossary(path: Path) -> None:
    by_id = {c["id"]: c for c in CONCEPTS}
    lines = ["# Glossary", "",
             "Every concept from the book in plain words, A to Z. Generated from `study/kb.py` by "
             "`scripts/build_study_assets.py`: edit the knowledge base, not this file.", "",
             "Chapter tags: 1–7 = chapters, A/D/E = appendices, X = beyond the book. For a guided view of one "
             "concept, run `python study/search.py --explain <term>`.", ""]
    letters = sorted({c["term"][0].upper() for c in CONCEPTS if c["term"][0].isalpha()})
    lines.append(" · ".join(f"[{L}](#{L.lower()})" for L in letters))
    lines.append("")
    current = None
    for c in sorted(CONCEPTS, key=lambda c: c["term"].lower()):
        first = c["term"][0].upper()
        if first != current and first.isalpha():
            current = first
            lines += [f"## {first}", ""]
        aka = f" *(also: {', '.join(c['aka'])})*" if c["aka"] else ""
        lines.append(f"**{c['term']}**{aka} · `{c['ch']}` · {notebook_link(c['where'], '../')}  ")
        lines.append(f"{c['short']} {c['explain']}")
        if c["why"]:
            lines.append(f"*Why it matters:* {c['why']}")
        if c["see"]:
            lines.append("*See also:* " + ", ".join(by_id[s]["term"] for s in c["see"]))
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_flashcards(path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        f.write("#separator:Comma\n#html:false\n#columns:Front,Back,Tags\n#tags column:3\n")
        writer = csv.writer(f)
        for ch, kind, q, a in CARDS:
            tag = "ch" + ch if ch.isdigit() else {"A": "appA", "D": "appD", "E": "appE", "X": "beyond"}[ch]
            writer.writerow([q, a, f"llm-from-scratch {tag} {kind}"])


def site_records() -> list[dict]:
    """The knowledge base as one flat list: chapters (in reading order), then concepts, then cards."""
    return ([{"type": "chapter", "key": k, "title": CHAPTERS[k][0], "notebook": CHAPTERS[k][1]} for k in CHAPTER_ORDER]
            + [{"type": "concept", **c} for c in CONCEPTS]
            + [{"type": "card", "id": card_id(c), "ch": c[0], "kind": c[1], "q": c[2], "a": c[3]} for c in CARDS])


def write_site(template: Path, out: Path, kb_json: Path) -> None:
    """site/kb.json: one record per line, fetched by the published page.
    site/index.html: the template with the same records inlined, so it also works when opened from disk."""
    records = site_records()
    kb_json.write_text("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n]\n",
                       encoding="utf-8")
    inline = json.dumps(records, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = template.read_text(encoding="utf-8")
    marker = "/*__KB_JSON__*/null"
    if html.count(marker) != 1:
        raise SystemExit(f"{template} must contain the {marker} placeholder exactly once")
    out.write_text(html.replace(marker, inline), encoding="utf-8")


def main() -> None:
    problems = validate()
    if problems:
        raise SystemExit("knowledge base problems:\n  " + "\n  ".join(problems))
    write_glossary(ROOT / "docs" / "GLOSSARY.md")
    write_flashcards(ROOT / "study" / "flashcards.csv")
    print(f"wrote docs/GLOSSARY.md ({len(CONCEPTS)} concepts) and study/flashcards.csv ({len(CARDS)} cards)")
    template = ROOT / "site" / "template.html"
    if template.exists():
        write_site(template, ROOT / "site" / "index.html", ROOT / "site" / "kb.json")
        print("wrote site/index.html (knowledge base inlined) and site/kb.json")
    book = ROOT / "site" / "book_template.html"
    if book.exists() and template.exists():
        import summaries
        found = summaries.problems()
        if found:
            raise SystemExit("chapter summary problems:\n  " + "\n  ".join(found))
        summaries.write_book(book, template, ROOT / "site" / "book.html")
        print(f"wrote site/book.html ({len(summaries.STOPS)} chapter summaries)")


if __name__ == "__main__":
    main()
