"""Visitor note on wait times and the GPU-quota fallback (7 Dec 2026, owner's pre-freeze robustness pass).

Live observation on the ZeroGPU Space: the first call after a wake took 20–37 s, and later ones 2.6–6.1 s. After the
quota runs out, answers fall back to cited passages. The Ask tab and the About tab both say so.
"""

from tradelens import app_ui
from tradelens.cards import forbidden_phrases
from tradelens.config import load_config

CFG = load_config()


def test_note_text():
    note = app_ui.WAIT_NOTE
    assert "first answer" in note and "30–40 seconds" in note and "a few seconds" in note
    assert "GPU time runs out" in note and "cited source passages" in note
    assert "Hugging Face" in note and "more GPU time" in note
    assert not forbidden_phrases(note, CFG)


def test_note_is_on_the_ask_and_about_tabs():
    assert app_ui.WAIT_NOTE in app_ui._ABOUT
    src = open(app_ui.__file__, encoding="utf-8").read()
    ask_tab = src[src.index("def _ask_tab"):src.index("def ", src.index("def _ask_tab") + 5)]
    assert "WAIT_NOTE" in ask_tab
