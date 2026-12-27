"""Every Settings field has ASD-STE100 help text, and the texts follow its length rule."""

import re

from ui.components.settings_tab import RESTART_KEYS, iter_editable_fields
from ui.settings_help import HELP, help_for


def _paths():
    return {tuple(spec.path) for spec in iter_editable_fields()}


def test_every_field_has_help():
    missing = sorted(_paths() - set(HELP))
    assert not missing, f"No help text for: {missing}"


def test_no_help_for_unknown_fields():
    unknown = sorted(set(HELP) - _paths())
    assert not unknown, f"Help text for fields that do not exist: {unknown}"


def test_restart_fields_say_so():
    for path in RESTART_KEYS & _paths():
        assert "Restart" in HELP[path], path


def test_sentences_are_short():
    # ASD-STE100: at most 20 words in a procedural sentence, 25 in a descriptive one.
    for path, text in HELP.items():
        for sentence in re.split(r"(?<=[.!?:])\s+", text):
            words = sentence.split()
            assert len(words) <= 25, f"{path}: {len(words)} words: {sentence}"


def test_help_for_falls_back_to_old_info():
    class Spec:
        path = ("not", "a", "field")
        info = "old text"

    assert help_for(Spec()) == "old text"
