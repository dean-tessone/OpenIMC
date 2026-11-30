LLM provider API
================

The :mod:`openimc.llm` package is the provider-neutral layer behind
:doc:`llm_phenotyping`. It has no GUI dependency, so it can also be used from
scripts or notebooks.

Supported providers (keys of :data:`openimc.llm.PROVIDERS`):

- ``openai``: OpenAI Responses API
- ``anthropic``: Anthropic Messages API (Claude)
- ``gemini``: Google Gemini API (``google-genai`` package)
- ``openai_compatible``: any server implementing the OpenAI Chat Completions
  API at a custom base URL

Example
-------

.. code-block:: python

   from openimc.llm import LLMRequest, create_provider

   # Leave api_key empty to use the provider's environment variable,
   # e.g. ANTHROPIC_API_KEY.
   provider = create_provider("anthropic")

   for model in provider.list_models():
       print(model.id, provider.effort_levels_for(model.id))

   response = provider.generate(LLMRequest(
       model="claude-opus-5-5",
       system_prompt="Return valid JSON only.",
       user_prompt='{"question": "Which markers define a CD8 T cell?"}',
       effort="high",  # or "" for the provider's default
   ))
   print(response.text, response.model_reported, response.usage)

For an OpenAI-compatible endpoint, pass ``base_url``:

.. code-block:: python

   provider = create_provider("openai_compatible", base_url="http://localhost:11434/v1")

Model lists and effort levels
-----------------------------

:meth:`~openimc.llm.providers.BaseProvider.list_models` queries the provider's
models endpoint. :meth:`~openimc.llm.providers.BaseProvider.effort_levels_for`
returns the levels a model accepts when the provider reports them (Anthropic).
Otherwise it returns the levels defined by the installed SDK (OpenAI
``ReasoningEffort``, Gemini ``ThinkingLevel``), and
:meth:`~openimc.llm.providers.BaseProvider.effort_levels_reported` returns
``False``.

Errors
------

Every provider raises :class:`~openimc.llm.LLMProviderError`. Its ``category``
is one of ``auth``, ``rate_limit``, ``connection``, ``model``, ``refusal``,
``incomplete``, ``dependency`` or ``other``, and ``retryable`` marks transient
failures.

Reference
---------

.. automodule:: openimc.llm.providers
   :members: PROVIDERS, ProviderSpec, ModelInfo, LLMRequest, LLMResponse, LLMProviderError, BaseProvider, create_provider, sdk_version
   :show-inheritance:
