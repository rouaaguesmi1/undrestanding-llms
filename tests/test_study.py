"""The study tools: knowledge-base integrity, search ranking, the Leitner schedule and the site's data."""
import datetime as dt
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from study import kb, quiz, search  # noqa: E402


def test_knowledge_base_is_consistent():
    assert kb.validate() == []
    ids = [kb.card_id(c) for c in kb.CARDS]
    assert len(ids) == len(set(ids)), "two cards share a question, so they would share quiz progress"
    assert {c[0] for c in kb.CARDS} <= set(kb.CHAPTER_ORDER)
    assert {c["ch"] for c in kb.CONCEPTS} <= set(kb.CHAPTER_ORDER)


def test_search_puts_the_right_concept_near_the_top():
    docs = search.build_corpus()
    for query, term in [("why divide by sqrt dk", "Scaled dot-product attention"),
                        ("causal mask", "Causal (masked) attention"),
                        ("perplexity", "Perplexity")]:
        results, _ = search.search(query, docs)
        concepts = [d["title"] for d in results if d["kind"] == "concept"]
        assert term in concepts[:3], (query, concepts[:5])
    assert "attention" in search.did_you_mean("atention mask", docs)


def test_leitner_schedule_matches_the_documented_rules():
    day = dt.date(2026, 1, 1)
    e = quiz.grade(None, "y", day)                       # a new card you knew starts in box 2
    assert (e["box"], e["due"]) == (2, "2026-01-03")
    e = quiz.grade(e, "e", day)                          # easy skips a box: 2 -> 4, back in 8 days
    assert (e["box"], e["due"]) == (4, "2026-01-09")
    e = quiz.grade(e, "n", day)                          # a miss drops to box 1, back tomorrow
    assert (e["box"], e["due"], e["wrong"]) == (1, "2026-01-02", 1)
    e = quiz.grade({"box": 5, "seen": 3, "wrong": 0}, "e", day)
    assert (e["box"], e["due"]) == (5, "2026-01-17")     # box 5 is the ceiling: 16 days


def test_new_cards_follow_the_reading_order():
    state = {"cards": {}, "days": {}}
    picked = quiz.select_cards(kb.CARDS, state, dt.date(2026, 1, 1), n_new=5, cram=None, rng=random.Random(0))
    assert len(picked) == 5 and {c[0] for c in picked} == {"A"}   # appendix A is read first


def test_site_data_round_trips(tmp_path):
    import build_study_assets as build
    template = tmp_path / "template.html"
    template.write_text("<script>let KB = /*__KB_JSON__*/null;</script>", encoding="utf-8")
    build.write_site(template, tmp_path / "index.html", tmp_path / "kb.json")
    records = json.loads((tmp_path / "kb.json").read_text(encoding="utf-8"))
    kinds = [r["type"] for r in records]
    assert kinds.count("concept") == len(kb.CONCEPTS) and kinds.count("card") == len(kb.CARDS)
    assert [r["key"] for r in records if r["type"] == "chapter"] == kb.CHAPTER_ORDER
    inline = (tmp_path / "index.html").read_text(encoding="utf-8").split("let KB = ", 1)[1].rsplit(";</script>", 1)[0]
    assert "</" not in inline and json.loads(inline) == records


def test_the_real_site_template_has_one_placeholder():
    html = (ROOT / "site" / "template.html").read_text(encoding="utf-8")
    assert html.count("/*__KB_JSON__*/null") == 1
