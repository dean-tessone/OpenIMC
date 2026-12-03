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
        request_settings={"max_output_tokens": 16000, "temperature": None},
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
    assert prov["json_repair_retry"] is False
    assert prov["raw_response_text"] == reply
    assert prov["request_settings"]["temperature"] is None
    assert "openimc_git_commit" in prov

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


# --------------------------------------------------------------------------- #
# Feedback from issue #10 testing
# --------------------------------------------------------------------------- #


def test_anthropic_workspace_id_is_sent_as_header(monkeypatch):
    pytest.importorskip("anthropic")
    monkeypatch.delenv("ANTHROPIC_WORKSPACE_ID", raising=False)
    client = create_provider("anthropic", api_key="test", workspace_id="wrkspc_1")._get_client()
    assert client.default_headers.get("anthropic-workspace-id") == "wrkspc_1"

    monkeypatch.setenv("ANTHROPIC_WORKSPACE_ID", "wrkspc_env")
    client = create_provider("anthropic", api_key="test")._get_client()
    assert client.default_headers.get("anthropic-workspace-id") == "wrkspc_env"

    monkeypatch.delenv("ANTHROPIC_WORKSPACE_ID")
    client = create_provider("anthropic", api_key="test")._get_client()
    assert "anthropic-workspace-id" not in client.default_headers


def test_gemini_client_retries_temporary_http_errors():
    pytest.importorskip("google.genai")
    provider = create_provider("gemini", api_key="test")
    options = provider._get_client()._api_client._http_options
    retry = options.retry_options
    assert retry is not None and retry.attempts > 1
    assert 503 in retry.http_status_codes
    # 429 is retried by the dialog, which honours the server's retryDelay.
    assert 429 not in retry.http_status_codes
    assert options.api_version == "v1beta"


def test_openai_compatible_reads_key_from_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "env-key")
    client = create_provider("openai_compatible", base_url="http://localhost:8000/v1")._get_client()
    assert client.api_key == "env-key"
    monkeypatch.delenv("OPENAI_COMPATIBLE_API_KEY")
    client = create_provider("openai_compatible", base_url="http://localhost:8000/v1")._get_client()
    assert client.api_key == "not-needed"


def test_responses_record_request_settings():
    provider = create_provider("anthropic", api_key="test")
    messages = _Recorder(response=SimpleNamespace(
        content=[SimpleNamespace(type="text", text="{}")], stop_reason="end_turn",
        model="claude-x", id="m", usage=None,
    ))
    provider._client = SimpleNamespace(messages=messages, models=_Recorder(items=[_anthropic_model("claude-x", ["high"])]))
    provider.list_models()
    out = provider.generate(LLMRequest(model="claude-x", system_prompt="s", user_prompt="u", effort="high"))
    assert out.request_settings["thinking"] == {"type": "adaptive"}
    assert out.request_settings["output_config"] == {"effort": "high"}
    assert out.request_settings["temperature"] is None
    assert out.request_settings["max_tokens"] == 16000


def _provenance(**extra):
    from openimc.ui.dialogs import clustering as clustering_module

    return clustering_module._build_llm_run_provenance(
        provider_key="gemini", base_url="", model_requested="m", effort="",
        system_prompt_mode="Fine", system_prompt="SYS", feature_mode="Both",
        top_k_intensity=5, top_k_morphometric=5, context_entered="", context_sent="IMC",
        normalization=None, **extra,
    )


def test_dialog_retries_rate_limits_and_server_errors(suggestion_dialog, monkeypatch):
    import time

    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    calls = []

    def generate(request):
        calls.append(request)
        if len(calls) < 3:
            raise LLMProviderError("503 high demand", "other", retryable=True)
        return SimpleNamespace(text='{"phenotype_guesses": [{"name": "B", "confidence": 1}]}',
                               model_reported="m", response_id="r", stop_reason="STOP",
                               usage={}, request_settings={})

    cid, obj = suggestion_dialog._process_single_cluster(
        "1", SimpleNamespace(generate=generate), {}, 5, "IMC", "m", "", _provenance())
    assert "error" not in obj
    assert obj["provenance"]["attempts"] == 3


def test_dialog_waits_as_long_as_the_server_asks(suggestion_dialog, monkeypatch):
    import time

    waits = []
    monkeypatch.setattr(time, "sleep", waits.append)
    calls = []

    def generate(request):
        calls.append(request)
        if len(calls) == 1:
            raise LLMProviderError("429", "rate_limit", retryable=True, retry_after=23.0)
        return SimpleNamespace(text='{"phenotype_guesses": [{"name": "B", "confidence": 1}]}',
                               model_reported="m", response_id="r", stop_reason="STOP",
                               usage={}, request_settings={})

    suggestion_dialog._process_single_cluster(
        "1", SimpleNamespace(generate=generate), {}, 5, "IMC", "m", "", _provenance())
    assert waits and waits[0] >= 23.0


def test_failed_clusters_keep_error_and_provenance_for_export(suggestion_dialog, monkeypatch, tmp_path):
    import json

    from PyQt5 import QtWidgets

    def generate(request):
        raise LLMProviderError("bad model", "model")

    dialog = suggestion_dialog
    cid, obj = dialog._process_single_cluster(
        "2", SimpleNamespace(generate=generate), {}, 5, "IMC", "m", "", _provenance())
    assert obj["status"] == "failed" and obj["error"] == "bad model"
    assert obj["provenance"]["error_category"] == "model"
    assert obj["provenance"]["user_prompt"]

    dialog._failures = {cid: obj}
    out = tmp_path / "llm.json"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: (str(out), ""))
    monkeypatch.setattr(QtWidgets.QMessageBox, "information", lambda *a, **k: None)
    dialog._export_llm_results()
    exported = json.loads(out.read_text())
    assert exported["2"]["error"] == "bad model"
    assert exported["2"]["provenance"]["model_requested"] == "m"


def test_prompt_describes_scaled_values_honestly():
    from openimc.ui.dialogs.clustering import _describe_value_scale

    zscore = _describe_value_scale("zscore", "arcsinh")
    assert "z-score" in zscore and "arcsinh" in zscore and "not marker positivity" in zscore
    assert "raw" not in zscore
    assert "median" in _describe_value_scale("mad", "none")
    assert "not rescaled" in _describe_value_scale("none", "arcsinh")
    assert "not recorded" in _describe_value_scale(None, None)


def test_dialog_records_clustering_scaling_and_workspace(suggestion_dialog):
    dialog = suggestion_dialog
    dialog._parent_dialog.last_clustering_params = {"method": "leiden", "scaling_method": "zscore", "seed": 42}
    assert dialog._clustering_scaling() == "zscore"
    clustering = dialog._clustering_provenance()
    assert clustering["seed"] == 42 and "clustering_columns" in clustering
    payload = dialog._build_prompt_payload("1", {}, 5, "IMC", system_prompt="SYS")
    assert "z-score" in payload["user"]

    dialog.show()
    _select_provider(dialog, "anthropic")
    assert dialog.workspace_id_edit.isVisible()
    dialog.workspace_id_edit.setText("wrkspc_9")
    assert dialog._get_provider().workspace_id == "wrkspc_9"
    dialog._remember_llm_settings("anthropic", "claude-x", "", "")
    assert dialog._saved_prefs["anthropic_workspace_id"] == "wrkspc_9"
    _select_provider(dialog, "openai")
    assert not dialog.workspace_id_edit.isVisible()



# --------------------------------------------------------------------------- #
# Second round of issue #10 feedback
# --------------------------------------------------------------------------- #


def test_retry_delay_is_read_from_provider_errors():
    from openimc.llm.providers import _parse_duration, _retry_after_from_gemini, _retry_after_from_headers

    assert _parse_duration("23s") == 23.0
    assert _parse_duration("1500ms") == 1.5
    assert _parse_duration("oops") is None
    gemini_error = SimpleNamespace(details={"error": {"details": [
        {"@type": "type.googleapis.com/google.rpc.QuotaFailure"},
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "23.4s"},
    ]}})
    assert _retry_after_from_gemini(gemini_error) == pytest.approx(23.4)
    http_error = SimpleNamespace(response=SimpleNamespace(headers={"retry-after": "7"}))
    assert _retry_after_from_headers(http_error) == 7.0


def test_gemini_resends_system_prompt_inline_when_model_rejects_it():
    pytest.importorskip("google.genai")
    provider = create_provider("gemini", api_key="test")
    calls = []
    ok = SimpleNamespace(text="{}", candidates=[SimpleNamespace(finish_reason="STOP")], prompt_feedback=None,
                         model_version="m", response_id="r", usage_metadata=None)

    def generate_content(**kwargs):
        calls.append(kwargs)
        if kwargs["config"].system_instruction is not None:
            raise RuntimeError("400 INVALID_ARGUMENT. Developer instruction is not enabled for models/x")
        return ok

    provider._client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    out = provider.generate(LLMRequest(model="x", system_prompt="SYS", user_prompt="USER"))
    assert len(calls) == 2
    assert calls[1]["contents"].startswith("SYS") and "USER" in calls[1]["contents"]
    assert out.request_settings["system_prompt_in_user_message"] is True

    provider.generate(LLMRequest(model="x", system_prompt="SYS", user_prompt="USER"))
    assert len(calls) == 3  # remembered: no failing first attempt


def test_failure_replaces_earlier_result_and_export_warns_on_mixed_runs(suggestion_dialog, monkeypatch, tmp_path):

    from PyQt5 import QtWidgets

    dialog = suggestion_dialog
    dialog._suggestions = {1: {"phenotype_guesses": [], "provenance": {"run_id": "old"}}}
    dialog._cache_dict[1] = dialog._suggestions[1]
    dialog._remove_from_cache(1)
    assert 1 not in dialog._cache_dict

    dialog._suggestions = {
        1: {"phenotype_guesses": [], "provenance": {"run_id": "a"}},
        2: {"phenotype_guesses": [], "provenance": {"run_id": "b"}},
    }
    out = tmp_path / "mixed.json"
    asked = []
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: (str(out), ""))
    monkeypatch.setattr(QtWidgets.QMessageBox, "information", lambda *a, **k: None)
    monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                        lambda *a, **k: asked.append(a) or QtWidgets.QMessageBox.No)
    dialog._export_llm_results()
    assert asked and not out.exists()

    # Mixed runs are never applied silently on close.
    applied = []
    dialog._apply_callback = lambda *a: applied.append(a)
    dialog.close()
    assert not applied


def test_stats_respect_sign_and_name_pct_by_scaling(suggestion_dialog):
    import pandas as pd

    dialog = suggestion_dialog
    df = pd.DataFrame({
        "cluster": [1, 1, 2, 2, 3, 3],
        "CD3_mean": [2.0, 2.2, -1.0, -1.1, -1.0, -1.1],
        "CD20_mean": [-1.0, -1.2, 2.0, 2.1, -1.0, -0.9],
        "area": [1.0, 1.1, 0.0, 0.1, -1.0, -1.1],
        "solidity": [0.5, 0.4, 0.5, 0.6, 0.5, 0.5],
    })
    stats = dialog._compute_stats(df, mode="Both", k_int=5, k_morpho=1, pct_field="pct_above_mean")
    up = stats[1]["top_up"]
    down = stats[1]["top_down"]
    assert all(m["z_across_clusters"] > 0 for m in up)
    assert all(m["z_across_clusters"] < 0 for m in down)
    assert "CD3_mean" in [m["feature_column"] for m in up]
    assert "CD3_mean" not in [m["feature_column"] for m in down]
    assert "pct_above_mean" in up[0] and "pct_pos" not in up[0] and "z" not in up[0]
    assert up[0]["effect_size_d"] is not None
    # Top-K morphometric is honoured separately from Top-K intensity.
    assert len([m for m in up if m["feature_column"] in ("area", "solidity")]) <= 1


def test_pct_field_name_matches_scaling():
    from openimc.ui.dialogs.clustering import _describe_value_scale, _pct_field_name

    assert _pct_field_name("zscore") == "pct_above_mean"
    assert _pct_field_name("mad") == "pct_above_median"
    assert _pct_field_name("none") == "pct_above_zero"
    assert _pct_field_name(None) == "pct_above_zero"
    assert "pct_above_mean" in _describe_value_scale("zscore", "arcsinh")
    assert "z_across_clusters" in _describe_value_scale("none", "none")


def test_run_end_to_end_replaces_stale_results(suggestion_dialog, monkeypatch):
    from PyQt5 import QtWidgets

    dialog = suggestion_dialog
    warnings = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a, **k: warnings.append(a))
    monkeypatch.setattr(QtWidgets.QMessageBox, "critical", lambda *a, **k: warnings.append(a))
    _select_provider(dialog, "openai")
    dialog.api_key_edit.setText("sk-test")
    dialog.model_combo.setEditText("m-1")
    dialog.parallel_spin.setValue(2)

    def generate(request):
        if '"cluster_id": "2"' in request.user_prompt:
            raise LLMProviderError("model not available", "model")
        return SimpleNamespace(text='{"phenotype_guesses": [{"name": "T cell", "confidence": 1}]}',
                               model_reported="m-1", response_id="r", stop_reason="completed",
                               usage={}, request_settings={})

    monkeypatch.setattr(dialog, "_get_provider", lambda: SimpleNamespace(key="openai", generate=generate))
    # A stale success for cluster 2 from an earlier run must not survive.
    dialog._suggestions[2] = {"phenotype_guesses": [{"name": "Old"}], "provenance": {"run_id": "old"}}
    dialog._run()

    assert set(dialog._suggestions) == {1}
    assert set(dialog._failures) == {2}
    assert dialog._suggestions[1]["provenance"]["parallel_requests"] == 2
    assert dialog._suggestions[1]["provenance"]["run_id"] == dialog._failures[2]["provenance"]["run_id"]
    assert any("cluster(s) failed" in str(w) for w in warnings)
    assert dialog.export_btn.isEnabled()
