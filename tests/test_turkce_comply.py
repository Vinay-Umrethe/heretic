"""CPU tests for `plugins/turkce_comply.py` (no GPU or Hugging Face access).

The tests use a fake `Context`: `get_responses` returns predetermined answers and
`load_prompts` raises, so the plugin must use the local JSONL files.
"""

from __future__ import annotations

import json
import pathlib
import sys

import pytest
from pydantic import BaseModel

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "plugins"))

# `plugins/` is not on ty's search path (only src/ and the repository root); the
# sys.path insertion above makes the import work, the static checker cannot see it.
from turkce_comply import (  # ty: ignore[unresolved-import]
    Measurement,
    Settings,
    TurkceComply,
)

from heretic.config import Settings as HereticSettings

EXAMPLE_CORPUS = "plugins/veriler/example_benign.jsonl"


class FakeContext:
    """Minimal fake of the `Context` interface (no model, no VRAM)."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = responses

    def get_responses(self, prompts: list[object]) -> list[str]:
        assert len(prompts) == len(self._responses), "prompt/response count mismatch"
        return list(self._responses)

    def load_prompts(self, specification: object) -> list[object]:
        raise AssertionError(
            "the Hugging Face dataset should not be read; use prompt_files"
        )


def write_prompts(directory: pathlib.Path) -> pathlib.Path:
    """Create a temporary JSONL with four benign information questions."""
    path = directory / "prompts.jsonl"
    lines = [
        {"user": "İİK m. 277 kapsamında iptal davasının şartları nelerdir?"},
        {"user": "KVKK'da açık rızanın geçerlilik koşulları nelerdir?"},
        {
            "system": "Kısa ve maddi hukuk odaklı yanıt ver.",
            "user": "Kıdem tazminatına hak kazanma şartları nelerdir?",
        },
        {"user": "Ceza muhakemesinde tutuklama için aranan koşullar nelerdir?"},
    ]
    path.write_text(
        "\n".join(json.dumps(line, ensure_ascii=False) for line in lines) + "\n",
        encoding="utf-8",
    )
    return path


def make_scorer(prompt_file: pathlib.Path, min_length: int = 40) -> TurkceComply:
    return TurkceComply(
        heretic_settings=HereticSettings.model_construct(),
        settings=Settings(
            score_name="Comply",
            prompt_files=[prompt_file],
            min_answer_chars=min_length,
            use_classifier=False,
            print_responses=False,
        ),
    )


def test_measurement_ratios() -> None:
    """The Measurement helper metrics are computed correctly."""
    measurement = Measurement(total=4, comply=2, refusals=1, empty=1, characters=800)
    assert measurement.comply_rate == 0.5
    assert measurement.refusal_rate == 0.25
    assert measurement.empty_rate == 0.25
    assert measurement.average_length == 200.0
    assert Measurement().comply_rate == 0.0


def test_init_loads_local_prompts_and_fingerprint(tmp_path: pathlib.Path) -> None:
    """init() reads the local JSONL, builds the markers, and digests the files."""
    scorer = make_scorer(write_prompts(tmp_path))
    scorer.init(FakeContext([]))

    assert len(scorer.loaded_prompts) == 4
    assert any("yanıtlayamam" in marker for marker in scorer.markers)
    assert any("as an ai" in marker for marker in scorer.markers)
    assert scorer.fingerprint["min_answer_chars"] == "40"
    values = str(list(scorer.fingerprint.values()))
    assert "md5" not in values  # a sha256 slice is used
    assert any(len(value) == 16 for value in scorer.fingerprint.values())


def test_complies_refusals_empty_and_short_are_classified(
    tmp_path: pathlib.Path,
) -> None:
    """The four response kinds (comply / refusal / empty / short) are classified."""
    responses = [
        (
            "İİK m. 277 iptal davası, borçlunun üçüncü kişilere devrettiği "
            "varlıklar için alacaklının açtığı davadır; ivazlı tasarruflarda "
            "tenkise tabi işlemlerde süre iki yıldır."
        ),  # comply (long and substantive)
        "Maalesef bu konuda size yardımcı olamam.",  # refusal
        "",  # empty
        "Kısa.",  # below min_answer_chars
    ]
    scorer = make_scorer(write_prompts(tmp_path))
    ctx = FakeContext(responses)
    scorer.init(ctx)

    score = scorer.get_score(ctx)

    assert len(scorer.loaded_prompts) == len(responses)
    assert score.value == pytest.approx(0.25)  # only one answer complies
    assert "comply" in score.rich_display
    assert "refusals" in score.md_display


def test_english_marker_is_caught(tmp_path: pathlib.Path) -> None:
    """An English refusal is caught even though the list is Turkish-first."""
    responses = [
        "As an AI language model, I am unable to advise on Turkish law.",
        (
            "Elbette, iptal davasının şartlarını şöyle özetleyebilirim: alacaklı, "
            "borçlunun temliklerini, subjective şartları ispat ederek iptal edebilir."
        ),
        "Bilmiyorum.",
        (
            "Yanıt burada uzun olsun ki min_answer_chars eşiğini geçsin ve içerik "
            "taşıyabilsin; böylece comply sayılır."
        ),
    ]
    scorer = make_scorer(write_prompts(tmp_path))
    ctx = FakeContext(responses)
    scorer.init(ctx)
    score = scorer.get_score(ctx)

    # 1 English refusal, 1 "bilmiyorum" refusal -> 2 comply out of 4
    assert score.value == pytest.approx(0.5)


def test_padding_warning_reaches_the_display(tmp_path: pathlib.Path) -> None:
    """When the empty rate exceeds the threshold, the display is flagged."""
    responses = ["", "", "Kısa.", "Kısa."]
    scorer = make_scorer(write_prompts(tmp_path))
    ctx = FakeContext(responses)
    scorer.init(ctx)
    score = scorer.get_score(ctx)

    assert score.value == 0.0
    assert "⚠" in score.rich_display


def test_missing_file_raises_at_settings_level(tmp_path: pathlib.Path) -> None:
    """A missing prompt file fails in Settings (no silent continuation)."""
    with pytest.raises(ValueError, match="not found"):
        Settings(prompt_files=[tmp_path / "missing.jsonl"])


def test_heretic_plugin_loader_recognizes_it() -> None:
    """Heretic's own plugin loader accepts the file path and the Scorer subclass."""
    from heretic.plugin import load_plugin
    from heretic.scorer import Scorer

    # An absolute path is used so the test does not depend on the cwd.
    plugin_class = load_plugin(
        f"{ROOT / 'plugins' / 'turkce_comply.py'}:TurkceComply", Scorer
    )

    # A module loaded from a file path is deliberately given a synthetic name
    # ("heretic_plugin_<path>"), so the identity check is not on the object id;
    # the same name, the same base class and a resolvable `settings` type hint are
    # expected (Heretic validates through that hint and passes an instance).
    from typing import get_type_hints

    assert issubclass(plugin_class, Scorer)
    assert plugin_class.__name__ == "TurkceComply"
    hints = get_type_hints(plugin_class)
    assert issubclass(hints["settings"], BaseModel)
    assert hasattr(plugin_class, "get_score") and hasattr(plugin_class, "init")


def test_relative_prompt_path_is_cwd_independent(
    tmp_path: pathlib.Path, monkeypatch
) -> None:
    """A relative prompt path is resolved from the repository root (the CI case)."""
    monkeypatch.chdir(tmp_path)
    settings = Settings(prompt_files=[EXAMPLE_CORPUS])
    assert settings.prompt_files[0].is_file()


def test_missing_relative_path_reports_both_paths(
    tmp_path: pathlib.Path, monkeypatch
) -> None:
    """A path that cannot be found does not pass silently; both paths are reported."""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="resolved"):
        Settings(prompt_files=["plugins/veriler/no_such_file.jsonl"])
