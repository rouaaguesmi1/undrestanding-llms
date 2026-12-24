"""The chapter summaries (docs/summaries/) and the page built from them (site/book.html)."""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import summaries as sm  # noqa: E402
from study import search  # noqa: E402

BOOK_TEMPLATE = ROOT / "site" / "book_template.html"
HUB_TEMPLATE = ROOT / "site" / "template.html"
NOTEBOOK_STOPS = [(key, file, nb) for key, file, nb, _ in sm.STOPS if nb]


def test_the_summaries_pass_their_own_checks():
    assert sm.problems() == []


# ----------------------------------------------------------------------------------- Markdown to HTML, piece by piece
def test_inline_escapes_text_and_keeps_code_literal():
    assert sm.inline("a < b & **bold** `x<y>` *it*") == \
        "a &lt; b &amp; <strong>bold</strong> <code>x&lt;y&gt;</code> <em>it</em>"
    assert sm.inline("`**not bold**`") == "<code>**not bold**</code>"


def test_links_go_where_a_reader_expects():
    notebook = f"{sm.REPO}/blob/main/notebooks/03_attention.ipynb"
    assert sm.link_target("../../notebooks/03_attention.ipynb") == (notebook, True)      # a new tab on GitHub
    assert sm.link_target("4-gpt-model.md#numbers") == ("#ch-4", False)                   # another summary: same page
    assert sm.link_target("README.md") == ("#contents", False)
    assert sm.link_target(sm.SITE + "#attention") == ("index.html#attention", False)      # the hub, same tab
    assert sm.link_target("https://arxiv.org/abs/2106.09685") == ("https://arxiv.org/abs/2106.09685", True)
    assert sm.inline("[notebook 03](../../notebooks/03_attention.ipynb)") == \
        f'<a href="{notebook}" target="_blank" rel="noopener">notebook 03</a>'
    assert "target" not in sm.inline("[chapter 4](4-gpt-model.md)")


def test_table_cells_keep_escaped_pipes():
    assert sm.split_row(r"| `<\|endoftext\|>` | 50256 |") == ["`<|endoftext|>`", "50256"]


def test_lists_nest_one_level():
    blocks, _ = sm.parse(["- a", "  - b", "- c", ""])
    assert blocks == [("ul", [["a", ("ul", [["b", None]])], ["c", None]])]
    assert sm.blocks_html("3", blocks) == "<ul><li>a<ul><li>b</li></ul></li><li>c</li></ul>"


def test_an_image_and_its_italic_caption_become_one_figure():
    blocks, _ = sm.parse(["![Q, K and V](../../figures/ch3_qkv_recipe.png)", "", "*Three projections of the same input.*"])
    out = sm.blocks_html("3", blocks)
    assert out.count("<figure") == 1 and "<p>" not in out
    assert '<img src="figures/ch3_qkv_recipe.png" alt="Q, K and V"' in out
    assert "<figcaption>Three projections of the same input.</figcaption>" in out
    with pytest.raises(ValueError):
        sm.figure_src("../../site/picture.png")                  # the site only publishes figures/


def test_mermaid_becomes_an_ordered_flow():
    assert sm.flow_html('flowchart LR\n  a["Text"] --> b["Tokens"] --> c["IDs"]') == \
        '<ol class="flow"><li>Text</li><li>Tokens</li><li>IDs</li></ol>'


def test_questions_keep_their_answer_inside():
    blocks, _ = sm.parse(["<details><summary>Shape of <code>x</code>?</summary>", "", "(2, 6, 4).", "</details>"])
    assert sm.blocks_html("3", blocks) == \
        '<details class="cx"><summary>Shape of <code>x</code>?</summary><div class="body"><p>(2, 6, 4).</p></div></details>'


def test_headings_get_stable_ids():
    assert sm.section_id("3", "3.4 · Self-attention with trainable weights") == "s-3-4"
    assert sm.section_id("A", "A.3 · Seeing models as computation graphs") == "s-a-3"
    blocks, _ = sm.parse(["## Easy to get wrong"])
    assert sm.blocks_html("3", blocks) == '<h3 id="ch-3-pitfalls">Easy to get wrong</h3>'


# --------------------------------------------------------------------------------------------- the page as a whole
def test_every_interactive_figure_has_a_renderer_and_a_place():
    page = BOOK_TEMPLATE.read_text(encoding="utf-8")
    text = "\n".join((sm.SUMMARIES / f).read_text(encoding="utf-8") for _, f, _, _ in sm.STOPS)
    for name in sm.VIZ:
        assert f"VIZ.{name} = " in page, f"site/book_template.html draws no '{name}'"
        assert f"<!-- viz: {name} -->" in text, f"no summary places the '{name}' figure"


def test_the_book_template_has_each_placeholder_once():
    page = BOOK_TEMPLATE.read_text(encoding="utf-8")
    for marker in ("/*__SHARED_CSS__*/", "<!--__TOC__-->", "<!--__CHAPTERS__-->"):
        assert page.count(marker) == 1, marker


def test_the_built_page_is_complete(tmp_path):
    out = tmp_path / "book.html"
    sm.write_book(BOOK_TEMPLATE, HUB_TEMPLATE, out)
    page = out.read_text(encoding="utf-8")
    assert "__SHARED_CSS__" not in page and "__TOC__" not in page and "__CHAPTERS__" not in page
    assert page.count('<section class="chap"') == len(sm.STOPS)
    ids = re.findall(r'\sid="([^"]+)"', page)
    assert len(ids) == len(set(ids)), "duplicate ids"
    for key, *_ in sm.STOPS:
        assert f"ch-{key}" in ids
    missing = {h for h in re.findall(r'href="#([^"]+)"', page)} - set(ids)
    assert not missing, f"links to nowhere: {sorted(missing)}"
    notebook_links = re.findall(r'<a [^>]*href="[^"]*/notebooks/[^"]*"[^>]*>', page)
    assert len(notebook_links) >= 2 * len(NOTEBOOK_STOPS)        # the kicker and the button of every chapter
    assert all('target="_blank"' in a and 'rel="noopener"' in a for a in notebook_links)
    assert set(re.findall(r'<div class="viz" data-viz="([a-z0-9]+)">', page)) == set(sm.VIZ)
    for src in set(re.findall(r'<img src="([^"]+)"', page)):
        assert (ROOT / src).is_file(), f"missing image {src}"


def test_the_hub_links_to_every_summary_and_notebook():
    hub = HUB_TEMPLATE.read_text(encoding="utf-8")
    for key, *_ in sm.STOPS:
        assert f'href="book.html#ch-{key}"' in hub
    for _, _, nb in NOTEBOOK_STOPS:
        assert f'href="{sm.notebook_url(nb)}" target="_blank" rel="noopener"' in hub
    body = hub.partition("<body")[2]
    same_tab = re.findall(r'<a href="https?://[^"]+"(?![^>]*\btarget=)', body)
    assert not same_tab, f"outside links that would replace the hub: {same_tab[:3]}"


def test_each_notebook_links_back_to_its_summary():
    for key, file, nb in NOTEBOOK_STOPS:
        wanted = [f"](../docs/summaries/{file})", f"book.html#ch-{key})"]
        src = (ROOT / "notebooks" / "src" / f"{nb}.py").read_text(encoding="utf-8")
        first_cell = "".join(json.loads((ROOT / "notebooks" / f"{nb}.ipynb").read_text(encoding="utf-8"))["cells"][0]["source"])
        for w in wanted:
            assert w in src, (nb, w)
            assert w in first_cell, (nb, w)


# ------------------------------------------------------------------------------------------------------ search
def test_search_reads_the_summaries_and_respects_the_chapter_filter():
    docs = search.build_corpus()
    results, _ = search.search("layer normalization", docs)
    assert any(d["kind"] == "doc" and d["path"].name == "4-gpt-model.md" for d in results)
    results, _ = search.search("why read the last token", docs, chapter="6")
    found = [d for d in results if d["kind"] == "doc" and d["path"].parent.name == "summaries"]
    assert found and all(d["ch"] == "6" for d in found)
    assert all("<details>" not in d["text"] for d in docs if d["kind"] == "doc" and d["ch"])
