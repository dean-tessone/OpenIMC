"""Unit tests for the provider-neutral LLM layer (no network access)."""

from types import SimpleNamespace

import pytest

from openimc.llm import LLMProviderError, LLMRequest, create_provider
from openimc.llm.providers import _anthropic_model_info, sort_effort_levels


class _Recorder:
    """Records keyword arguments and returns a canned response."""

    def __init__(self, response=None, items=None):
        self.calls = []
        self._response = response
        self._items = items or []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self._response

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        return self._response

    def list(self):
        return iter(self._items)


def _request(effort=""):
    return LLMRequest(model="m-1", system_prompt="sys", user_prompt='{"a": 1}', effort=effort)


def test_effort_levels_are_ordered_and_unknown_levels_kept():
    assert sort_effort_levels(["high", "turbo", "low", "max", "low"]) == ["low", "high", "max", "turbo"]


def test_sdk_effort_levels_are_read_from_installed_packages():
    openai_levels = create_provider("openai").fallback_effort_levels()
    assert {"low", "medium", "high"} <= set(openai_levels)
    pytest.importorskip("google.genai")
    gemini_levels = create_provider("gemini").fallback_effort_levels()
    assert {"low", "high"} <= set(gemini_levels)
    assert "thinking_level_unspecified" not in gemini_levels


def test_openai_lists_text_models_and_sends_effort_only_when_chosen():
    provider = create_provider("openai", api_key="test")
    models = _Recorder(items=[
        SimpleNamespace(id="gpt-new", owned_by="openai"),
        SimpleNamespace(id="text-embedding-3-large", owned_by="openai"),
        SimpleNamespace(id="whisper-1", owned_by="openai"),
    ])
    responses = _Recorder(response=SimpleNamespace(
        output_text='{"ok": true}', status="completed", model="gpt-new-2026",
        id="resp_1", usage=None,
    ))
    provider._client = SimpleNamespace(models=models, responses=responses)

    assert [m.id for m in provider.list_models()] == ["gpt-new"]

    out = provider.generate(_request())
    assert "reasoning" not in responses.calls[-1]
    assert responses.calls[-1]["instructions"] == "sys"
    assert out.text == '{"ok": true}'
    assert out.model_reported == "gpt-new-2026"

    provider.generate(_request(effort="high"))
    assert responses.calls[-1]["reasoning"] == {"effort": "high"}


def test_openai_incomplete_response_raises_clear_error():
    provider = create_provider("openai", api_key="test")
    provider._client = SimpleNamespace(responses=_Recorder(response=SimpleNamespace(
        output_text="", status="incomplete",
        incomplete_details=SimpleNamespace(reason="max_output_tokens"),
    )))
    with pytest.raises(LLMProviderError) as info:
        provider.generate(_request(effort="high"))
    assert info.value.category == "incomplete"


def test_openai_compatible_requires_base_url_and_uses_chat_completions():
    with pytest.raises(LLMProviderError):
        create_provider("openai_compatible").generate(_request())

    provider = create_provider("openai_compatible", base_url="http://localhost:8000/v1")
    completions = _Recorder(response=SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="{}"), finish_reason="stop")],
        model="local-model", id="c1", usage=None,
    ))
    provider._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    provider.generate(_request(effort="low"))
    call = completions.calls[-1]
    assert call["reasoning_effort"] == "low"
    assert call["messages"][0] == {"role": "system", "content": "sys"}


def _anthropic_model(model_id, effort_levels, adaptive=True):
    effort = {"supported": bool(effort_levels)}
    for level in ("low", "medium", "high", "xhigh", "max"):
        effort[level] = {"supported": level in effort_levels}
    return SimpleNamespace(
        id=model_id,
        display_name=model_id.title(),
        lifecycle="active",
        max_tokens=64000,
        capabilities={
            "effort": effort,
            "thinking": {"supported": True, "types": {"adaptive": {"supported": adaptive}}},
        },
    )


def test_anthropic_effort_levels_come_from_model_capabilities():
    info = _anthropic_model_info(_anthropic_model("claude-x", ["low", "medium", "high", "max"]))
    assert info.effort_levels == ["low", "medium", "high", "max"]
    assert info.supports_effort is True

    none = _anthropic_model_info(_anthropic_model("claude-old", []))
    assert none.effort_levels == []
    assert none.supports_effort is False


def test_anthropic_generate_sends_effort_and_handles_refusal():
    provider = create_provider("anthropic", api_key="test")
    reply = SimpleNamespace(
        content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text='{"x": 1}')],
        stop_reason="end_turn", model="claude-x", id="msg_1", usage=None,
    )
    messages = _Recorder(response=reply)
    models = _Recorder(items=[_anthropic_model("claude-x", ["low", "high"])])
    provider._client = SimpleNamespace(messages=messages, models=models)
    provider.list_models()

    assert provider.effort_levels_for("claude-x") == ["low", "high"]
    assert provider.effort_levels_reported("claude-x")

    out = provider.generate(LLMRequest(model="claude-x", system_prompt="s", user_prompt="u", effort="high"))
    call = messages.calls[-1]
    assert call["output_config"] == {"effort": "high"}
    assert call["thinking"] == {"type": "adaptive"}
    assert "temperature" not in call
    assert out.text == '{"x": 1}'

    provider.generate(LLMRequest(model="claude-x", system_prompt="s", user_prompt="u"))
    assert "output_config" not in messages.calls[-1]
    assert "thinking" not in messages.calls[-1]

    messages._response = SimpleNamespace(
        content=[], stop_reason="refusal", stop_details=SimpleNamespace(category="bio"),
    )
    with pytest.raises(LLMProviderError) as info:
        provider.generate(LLMRequest(model="claude-x", system_prompt="s", user_prompt="u"))
    assert info.value.category == "refusal"


def test_gemini_lists_generate_models_and_sets_thinking_level():
    pytest.importorskip("google.genai")
    provider = create_provider("gemini", api_key="test")
    models = _Recorder(
        response=SimpleNamespace(
            text='{"g": 1}', candidates=[SimpleNamespace(finish_reason="STOP")],
            prompt_feedback=None, model_version="gemini-x-001", response_id="r1",
            usage_metadata=None,
        ),
        items=[
            SimpleNamespace(name="models/gemini-x", display_name="Gemini X",
                            supported_actions=["generateContent"], thinking=True),
            SimpleNamespace(name="models/embed-1", display_name="Embed",
                            supported_actions=["embedContent"], thinking=False),
        ],
    )
    provider._client = SimpleNamespace(models=models)

    listed = provider.list_models()
    assert [m.id for m in listed] == ["gemini-x"]
    assert provider.effort_levels_for("gemini-x")  # SDK-provided levels

    out = provider.generate(LLMRequest(model="gemini-x", system_prompt="s", user_prompt="u", effort="low"))
    config = models.calls[-1]["config"]
    assert config.thinking_config.thinking_level.value.lower() == "low"
    assert config.system_instruction == "s"
    assert out.text == '{"g": 1}'


def test_unknown_provider_is_rejected():
    with pytest.raises(LLMProviderError):
        create_provider("nope")


# --------------------------------------------------------------------------- #
# PhenotypeSuggestionDialog wiring
# --------------------------------------------------------------------------- #


@pytest.fixture
def suggestion_dialog(qtbot, monkeypatch):
    import pandas as pd

    from openimc.ui.dialogs import clustering as clustering_module

    saved = {}
    monkeypatch.setattr(clustering_module, "_load_llm_preferences", lambda: {})
    monkeypatch.setattr(clustering_module, "_save_llm_preferences", lambda prefs: saved.update(prefs))
    df = pd.DataFrame({
        "cell_id": [1, 2, 3, 4],
        "centroid_x": [0.0, 1.0, 2.0, 3.0],
        "centroid_y": [0.0, 1.0, 2.0, 3.0],
        "acquisition_id": ["ROI_1"] * 4,
        "cluster": ["1", "1", "2", "2"],
        "CD3_mean": [0.9, 0.8, 0.1, 0.2],
    })
    parent = clustering_module.CellClusteringDialog(df, clustered_cells_dataframe=df.copy())
    qtbot.addWidget(parent)
    dialog = clustering_module.PhenotypeSuggestionDialog(parent, ["1", "2"], lambda *a, **k: None, {}, None)
    qtbot.addWidget(dialog)
    dialog._saved_prefs = saved
    return dialog


def _select_provider(dialog, key):
    dialog.provider_combo.setCurrentIndex(dialog.provider_combo.findData(key))


def test_dialog_has_no_hard_coded_models_and_lists_provider_effort(suggestion_dialog):
    dialog = suggestion_dialog
    _select_provider(dialog, "anthropic")
    assert dialog.model_combo.count() == 0
    assert dialog.model_combo.isEditable()
    assert not dialog.base_url_edit.isVisible()

    provider = dialog._get_provider()
    provider._client = SimpleNamespace(models=_Recorder(items=[
        _anthropic_model("claude-a", ["low", "medium", "high", "max"]),
        _anthropic_model("claude-b", []),
    ]))
    dialog._on_models_listed("anthropic", provider.list_models())
    assert dialog.model_combo.count() == 2

    dialog._set_model_text("claude-a")
    efforts = [dialog.effort_combo.itemData(i) for i in range(dialog.effort_combo.count())]
    assert efforts == ["", "low", "medium", "high", "max"]
    assert "reported by" in dialog._effort_note.text()

    dialog._set_model_text("claude-b")
    assert dialog.effort_combo.count() == 1  # provider default only

    dialog.model_combo.setEditText("claude-typed-by-hand")
    assert dialog._selected_model_id() == "claude-typed-by-hand"


def test_dialog_shows_base_url_only_for_compatible_endpoints(suggestion_dialog):
    dialog = suggestion_dialog
    dialog.show()
    _select_provider(dialog, "openai_compatible")
    assert dialog.base_url_edit.isVisible()
    _select_provider(dialog, "gemini")
    assert not dialog.base_url_edit.isVisible()


def test_cluster_results_carry_provenance_and_keys_are_not_saved(suggestion_dialog):
    from openimc.ui.dialogs import clustering as clustering_module

    dialog = suggestion_dialog
    reply = '```json\n{"cluster_id": "1", "phenotype_guesses": [{"name": "T cell", "confidence": 60}, {"name": "NK", "confidence": 60}]}\n```'
    fake = SimpleNamespace(generate=lambda request: SimpleNamespace(
        text=reply, model_reported="m-2026", response_id="r1", stop_reason="end", usage={"input_tokens": 5},
    ))
    provenance = clustering_module._build_llm_run_provenance(
        provider_key="openai", base_url="", model_requested="m", effort="high",
        system_prompt_mode="Fine", system_prompt="SYS", feature_mode="Both",
        top_k_intensity=5, top_k_morphometric=5, context_entered="", context_sent="IMC",
        normalization="arcsinh",
    )
    cid, obj = dialog._process_single_cluster("1", fake, {}, 5, "IMC", "m", "high", provenance)
    assert cid == 1
    assert [g["name"] for g in obj["phenotype_guesses"]] == ["T cell", "NK"]
    assert sum(g["confidence"] for g in obj["phenotype_guesses"]) == pytest.approx(100.0)
    prov = obj["provenance"]
    for key in ("provider", "model_requested", "model_reported", "effort", "system_prompt",
                "user_prompt", "feature_mode", "top_k_intensity", "context_sent",
                "timestamp_utc", "openimc_version"):
        assert key in prov
    assert prov["model_reported"] == "m-2026"

    dialog.api_key_edit.setText("sk-secret-value")
    dialog._remember_llm_settings("openai", "m", "high", "")
    assert "sk-secret-value" not in repr(dialog._saved_prefs)
    assert dialog._saved_prefs["models"]["openai"] == "m"


def test_json_parser_tolerates_fences_and_prose():
    from openimc.ui.dialogs.clustering import _parse_json_object

    assert _parse_json_object('{"a": 1}') == {"a": 1}
    assert _parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert _parse_json_object('Here you go: {"a": 1} thanks') == {"a": 1}
    assert _parse_json_object("[1, 2]") is None
    assert _parse_json_object("no json") is None
