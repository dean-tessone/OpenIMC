LLM-Based Phenotyping
======================

LLM-based phenotyping uses large language models to suggest cell type annotations for clusters based on marker expression statistics. This feature provides AI-assisted phenotype suggestions to help accelerate cell type annotation workflows.

.. warning::
   **LLM suggestions are purely suggestive and not definitive outcomes.** Always manually review and validate all LLM suggestions before using them in your analysis. The LLM may make errors, and its suggestions should be treated as starting points for manual annotation, not as ground truth.

Overview
--------

After clustering, identifying cell types (phenotyping) is a critical but time-consuming step. LLM-based phenotyping uses a large language model from the provider of your choice (OpenAI, Anthropic, Google Gemini, or any OpenAI-compatible endpoint) to analyze marker expression patterns and suggest likely cell types for each cluster.

**How it works:**

1. **Statistics Computation**: For each cluster, computes marker expression statistics:
   - Top-K markers with highest expression (positive markers)
   - Top-K markers with lowest expression (negative markers)
   - Z-scores, log fold-changes, AUROC, and other metrics

2. **LLM Analysis**: Sends marker statistics to the selected LLM model along with:
   - System prompt (fine vs. broad mode)
   - User context (tissue type, cancer type, etc.)
   - Feature mode (markers only, morphometrics only, or both)

3. **Suggestion Generation**: LLM returns 3 phenotype suggestions per cluster with:
   - Phenotype name
   - Confidence percentage
   - Rationale explaining the suggestion

4. **User Selection**: You review and select from the suggestions for each cluster

**Key Features:**

- **Provider and Model Choice**: Use OpenAI, Anthropic (Claude), Google Gemini, or an OpenAI-compatible endpoint, with any model your API key can access
- **Provenance**: Every suggestion records the provider, model, effort level, prompts, and settings used to produce it
- **Fine vs. Broad Mode**: Control the level of detail in phenotype suggestions
- **Context-Aware**: Provide tissue/cancer type context for better suggestions
- **Feature Selection**: Choose which features to use (markers, morphometrics, or both)
- **Caching**: Results are cached to avoid redundant API calls
- **Cost**: Billed by your provider per token; varies by model and effort level

Providers and Models
--------------------

OpenIMC does not ship a fixed model list. Models change every few months, so the dialog lists them live from the provider, and you can type any model ID by hand.

**Supported providers:**

.. list-table::
   :header-rows: 1
   :widths: 25 30 45

   * - Provider
     - API key
     - Notes
   * - OpenAI
     - ``OPENAI_API_KEY``
     - Uses the Responses API.
   * - Anthropic (Claude)
     - ``ANTHROPIC_API_KEY``
     - Uses the Messages API. Keys created at the organization level (not inside a workspace) also need a **Workspace ID** (or ``ANTHROPIC_WORKSPACE_ID``).
   * - Google Gemini
     - ``GEMINI_API_KEY`` or ``GOOGLE_API_KEY``
     - Uses the Gemini API (``google-genai`` package).
   * - OpenAI-compatible endpoint
     - Optional (``OPENAI_COMPATIBLE_API_KEY``)
     - Any server that implements the OpenAI Chat Completions API at a custom base URL, such as an institutional gateway, vLLM, Ollama, LM Studio, or LiteLLM. Useful where external APIs are restricted or for self-hosted models.

You can type the API key into the dialog, or leave it blank to use the environment variable listed above. OpenIMC never saves API keys. It remembers only the provider, the last model and effort level for each provider, the base URL, and the Anthropic workspace ID.

**Anthropic workspace ID:** Anthropic API keys created inside a workspace work as they are. A key created at the organization level is not tied to a workspace, and Anthropic rejects its requests with "This API key is not scoped to a workspace". Enter the workspace ID (shown in the Claude Console under **Workspaces**) in the **Workspace ID** field, or set ``ANTHROPIC_WORKSPACE_ID``. Using a key created inside a workspace avoids the need for it.

**Temporary errors:** Rate limits, overloaded servers (for example HTTP 503 "high demand"), and timeouts are retried automatically, first by the provider package and then up to four attempts per cluster with increasing delays. When the provider says how long to wait (for example a 429 asking for 23 seconds), OpenIMC waits at least that long, up to two minutes. Errors that will not go away on retry (an invalid key, an unknown model, an unsupported effort level) fail immediately.

**Parallel requests:** By default 4 clusters are sent at once. Free-tier keys often have small per-minute token limits (each cluster uses a few thousand input tokens), so lower **Parallel requests** to 1 or 2 if most clusters fail with rate-limit errors.

**Gemini models without system prompts:** Some Gemini-API models (for example Gemma and some previews) reject a separate system prompt ("Developer instruction is not enabled"). OpenIMC then resends the instructions at the start of the user message, and records ``system_prompt_in_user_message: true`` in ``request_settings``. OpenIMC uses the Gemini API's ``v1beta`` version, which lists more models than ``v1``.

**Choosing a model:**

1. Select the provider.
2. Enter the API key (or rely on the environment variable).
3. Click **Refresh models**. OpenIMC asks the provider for the models available to your key and fills the model list.
4. Pick a model, or type a model ID that is not listed (for example, a model released after your list was refreshed, or a fine-tuned model).

For OpenAI, models that cannot generate text (embeddings, speech, image and moderation models) are hidden from the list. They can still be typed by hand.

**Effort level:**

Many models let you trade speed and cost for more reasoning. Providers call this effort, reasoning effort, or thinking level. The **Effort level** list always starts with **Provider default**, which sends no setting and uses the model's own default.

Where the levels come from depends on the provider:

- **Anthropic** reports the effort levels each model supports, so the list shows exactly the levels that model accepts. If the model has no effort setting, only **Provider default** is offered.
- **OpenAI**, **Google Gemini**, and **OpenAI-compatible endpoints** do not report per-model levels. The list shows the levels defined by the installed provider package (``openai`` or ``google-genai``), so new levels appear when the package is upgraded. A level that the chosen model does not support returns an error from the provider, which is shown for each cluster.

The note under the list says which of these applies. You can also type a level that is not listed.

Higher effort generally gives more careful answers, but it is slower and uses more output tokens, which increases cost.

To call the same providers from a script or notebook, see :doc:`api_llm`.

**Cost Considerations:**

- Providers charge per token (input + output); higher effort levels use more output tokens
- Cost varies by provider, model, effort level, number of clusters, and Top-K values
- Monitor usage in your provider's account dashboard to avoid unexpected charges

Inputs
------

The LLM receives several inputs to generate phenotype suggestions:

**1. Marker Statistics (Computed Automatically):**

For each cluster, the following statistics are computed:

- **Top-K Positive Markers** (``top_up``): features whose cluster mean is above the average of all cluster means, ranked by ``z_across_clusters``
  - ``z_across_clusters``: the cluster's mean standardised against the other clusters' means. With *n* clusters it cannot exceed about √n, so use it for ranking rather than as an effect size
  - ``effect_size_d``: cell-level standardised mean difference (Cohen's *d*) between this cluster's cells and all other cells
  - ``logFC``: log2 ratio of cluster means (unreliable when values are centred by scaling)
  - ``auroc``: how well the feature separates this cluster's cells from all others
  - ``mean``: the cluster mean
  - ``pct_above_zero``, ``pct_above_mean`` or ``pct_above_median``: the fraction of the cluster's cells above 0, which is the all-cell mean or median when values are scaled (see `Value Scale`_). This is not a calibrated marker-positivity call
  - Within-cluster distribution (min, mean, median, max) and range across clusters

- **Top-K Negative Markers** (``top_down``): features below the average of cluster means, ranked from lowest; the same statistics except ``mean``

A list can hold fewer than K features when fewer features lie on that side of the average.

**2. Feature Mode:**

Controls which features are included in the analysis:

- **Markers only**: Uses only intensity features (marker expression)
  - Includes: ``_mean``, ``_median``, ``_std``, ``_mad``, ``_p10``, ``_p90``, ``_integrated``, ``_frac_pos``
  - Excludes: Morphometric features (area, perimeter, etc.)
  - Top-K intensity: Number of top markers to include (default: 5, range: 1-30)

- **Morphometrics only**: Uses only morphometric features
  - Includes: Area, perimeter, eccentricity, solidity, etc.
  - Excludes: Intensity features
  - Top-K morphometric: Number of top morphometric features to include (default: 5, range: 1-30)

- **Both** (default): Uses both markers and morphometrics
  - Includes both intensity and morphometric features
  - Top-K intensity: Number of top markers (default: 5)
  - Top-K morphometric: Number of top morphometric features (default: 5)

**3. Context (Optional):**

User-provided context about the dataset:

- **Cohort/tissue context**: Free-text description
  - Examples: "human colorectal cancer", "mouse liver tissue", "breast cancer TMA"
  - Helps LLM provide context-appropriate suggestions
  - Optional but recommended for better accuracy

**4. System Prompt Mode:**

Controls the level of detail in suggestions:

- **Fine cell types (detailed)** (default): Suggests specific cell types
  - Examples: "CD4+ T cells", "M1 Macrophages", "Epithelial cells"
  - More detailed but may be less confident
  - Better for well-characterized datasets

- **Broad cell types**: Suggests broad categories first
  - Examples: "Lymphoid", "Myeloid", "Stroma", "Tumor"
  - More confident but less specific
  - Can specify subtypes when confidence is high (>50%)
  - Better for exploratory analysis or uncertain datasets

.. _Value Scale:

**5. Value Scale:**

The statistics are computed from the same matrix used for clustering, so they include any per-feature scaling chosen in the clustering dialog. The prompt tells the model which scale it is reading, using both your feature-extraction transform (arcsinh or none) and the clustering scaling:

- **None (no scaling)**: values are the extracted intensities, and the fraction field is ``pct_above_zero``.
- **Z-score**: 0 is the mean of all cells and units are standard deviations. The fraction field is ``pct_above_mean``, and ``logFC`` is unreliable on centred values, so the model is told to rely on ``effect_size_d`` and ``auroc``.
- **MAD**: as for z-score, but centred on the median; the fraction field is ``pct_above_median``.

If the transform or the scaling is not known (for example when features or clusters were loaded from a file), the prompt says so rather than assuming raw values. The description sent is recorded as ``value_semantics`` in the provenance.

Outputs
-------

The LLM returns structured JSON with phenotype suggestions for each cluster:

**Output Structure:**

.. code-block:: json

   {
     "cluster_id": "1",
     "phenotype_guesses": [
       {
         "name": "CD4+ T cells",
         "rationale": "High expression of CD3, CD4, and CD45. Low expression of CD8 and CD20.",
         "confidence": 75.5
       },
       {
         "name": "Helper T cells",
         "rationale": "CD3+ CD4+ profile consistent with helper T cell lineage.",
         "confidence": 20.0
       },
       {
         "name": "T cells",
         "rationale": "General T cell markers present, but subtype uncertain.",
         "confidence": 4.5
       }
     ],
     "key_markers_positive": ["CD3", "CD4", "CD45"],
     "key_markers_negative": ["CD8", "CD20"],
     "notes": "Strong T cell signature with helper T cell characteristics."
   }

**Output Fields:**

1. **phenotype_guesses**: Array of 3 phenotype suggestions (ranked by confidence)
   - **name**: Suggested cell type name
   - **rationale**: Explanation of why this phenotype was suggested
   - **confidence**: Confidence percentage (0-100%, must sum to 100% across all 3)

2. **key_markers_positive**: List of markers that support this phenotype
   - Markers with high expression in this cluster

3. **key_markers_negative**: List of markers that argue against this phenotype
   - Markers with low expression in this cluster

4. **notes**: Additional observations or caveats

**Display in GUI:**

- Each cluster shows a radio button group with 3 phenotype options
- Options are ranked by confidence (highest first)
- Confidence percentages are displayed
- Rationale is shown below each option
- You can select any of the 3 options or manually edit

Provenance and Reproducibility
------------------------------

Each cluster's result includes a ``provenance`` object, so annotations can be reported in a methods section and reproduced. It is kept with cached results, saved in project state, and included when you click **Export LLM Results**:

.. code-block:: json

   "provenance": {
     "run_id": "3f9c2a7d41b0",
     "timestamp_utc": "2026-11-30T18:02:11+00:00",
     "openimc_version": "1.2.0",
     "openimc_git_commit": null,
     "provider": "anthropic",
     "provider_label": "Anthropic (Claude)",
     "provider_sdk": "anthropic",
     "provider_sdk_version": "2.14.0",
     "base_url": null,
     "model_requested": "claude-opus-5-5",
     "model_reported": "claude-opus-5-5",
     "effort": "high",
     "system_prompt_mode": "Fine cell types (detailed)",
     "system_prompt": "You are assisting with IMC cell type suggestions. ...",
     "user_prompt": "{\"context\": \"human colorectal cancer\", ...}",
     "feature_mode": "Both",
     "top_k_intensity": 5,
     "top_k_morphometric": 5,
     "context_entered": "human colorectal cancer",
     "context_sent": "human colorectal cancer",
     "normalization": "arcsinh",
     "clustering_scaling": "zscore",
     "value_semantics": "Values are arcsinh-transformed intensities, then z-score scaled ...",
     "clustering": {"method": "leiden", "n_clusters_found": 6, "scaling_method": "zscore",
                    "resolution_parameter": 1.0, "n_neighbors": 15, "use_jaccard": false, "seed": 42,
                    "feature_set": "original", "feature_table": "features.csv",
                    "clustering_columns": ["CD3_mean", "..."], "...": "..."},
     "anthropic_workspace_id": null,
     "max_output_tokens_requested": 16000,
     "parallel_requests": 4,
     "attempts": 1,
     "json_repair_retry": false,
     "model_reported": "claude-opus-5-5",
     "response_id": "msg_...",
     "stop_reason": "end_turn",
     "usage": {"input_tokens": 1830, "output_tokens": 412},
     "request_settings": {"api": "messages", "max_tokens": 16000, "output_config": {"effort": "high"},
                          "thinking": {"type": "adaptive"}, "temperature": null},
     "raw_response_text": "{\"cluster_id\": \"1\", ...}"
   }

``model_requested`` is the model ID you selected; ``model_reported`` is the exact model version the provider says answered, which can differ when you select an alias. ``effort`` is ``null`` when **Provider default** was used. ``user_prompt`` is the exact marker statistics sent for that cluster.

Other fields:

- ``openimc_git_commit``: the commit of a source checkout (with ``-dirty`` if it has local edits); ``null`` for installed releases, where ``openimc_version`` identifies the build.
- ``run_id``: identifies one click of **Run Suggestion**. All clusters from one run share it.
- ``clustering``: the settings of the clustering run whose clusters were annotated: method, scaling, PCA, the requested number of clusters (k-means and hierarchical only) or resolution, neighbours, Jaccard weighting, seed, ``n_clusters_found``, the feature set (``original`` or ``batch_corrected``), ``feature_table`` (the loaded feature file, extraction output or saved state), source files, and the columns clustered. ``null`` when the clusters were loaded rather than computed in this session.
- ``request_settings``: the generation settings actually sent, including the output token limit, effort or thinking settings, and ``temperature`` (always ``null``: OpenIMC does not set one, so the provider default applies).
- ``json_repair_retry``: ``true`` when the first reply was not valid JSON and OpenIMC asked again. The repeated request's system prompt is then stored in ``system_prompt_sent`` and the first reply in ``raw_response_text_before_repair``.
- ``attempts``: requests made, including retries after temporary errors.
- ``raw_response_text``: the model's reply exactly as received.

**Failed clusters** are exported too, with ``"status": "failed"``, the ``error`` message, and the same ``provenance`` (plus ``error_category``), so a run in which every cluster failed can still be documented. Failed clusters are not cached or applied.

**Results from different runs:** each run replaces the earlier result for every cluster it covers, including when the cluster fails, so a stale result from another model is never shown next to new ones. Cached results can still come from different runs (for example after annotating different cluster subsets). In that case **Export LLM Results** warns before exporting, and closing the dialog does not apply names automatically; click **Apply Names** to apply them deliberately. Results produced by OpenIMC versions before provider support have no ``provenance`` object.

Fine vs. Broad Mode
-------------------

The system prompt mode controls whether the LLM suggests detailed or broad cell types.

**Fine Cell Types Mode (Default):**

- **Goal**: Suggest specific, detailed cell types
- **Examples**: 
  - "CD4+ T cells"
  - "M1 Macrophages"
  - "Epithelial cells"
  - "Endothelial cells"
- **Use when**:
  - You have a well-characterized panel
  - You need specific cell type annotations
  - You have high confidence in marker specificity
- **Advantages**:
  - More informative annotations
  - Better for publication figures
  - More actionable results
- **Disadvantages**:
  - May be less confident
  - Can suggest incorrect specific types if markers are ambiguous

**Broad Cell Types Mode:**

- **Goal**: Suggest broad categories first, with optional specificity
- **Examples**:
  - "Lymphoid" (or "T cells" if confidence >50%)
  - "Myeloid" (or "Macrophages" if confidence >50%)
  - "Stroma"
  - "Tumor"
- **Use when**:
  - You're doing exploratory analysis
  - Your panel has limited specificity
  - You want more conservative suggestions
- **Advantages**:
  - More confident suggestions
  - Less likely to be wrong
  - Good starting point for manual refinement
- **Disadvantages**:
  - Less informative
  - May need manual refinement to specific types

**Mode Selection Guidelines:**

- Start with **Broad mode** for exploratory analysis
- Switch to **Fine mode** once you understand your data better
- Use **Fine mode** for publication-ready annotations
- Use **Broad mode** if suggestions seem too specific or uncertain

Using LLM-Based Phenotyping in the GUI
---------------------------------------

1. **Complete Clustering**: Ensure clustering has been run and clusters are available

2. **Open Phenotype Annotation Dialog**: 
   - In the clustering dialog, click **"Annotate Phenotypes"** button
   - This opens the phenotype annotation dialog

3. **Open LLM Suggestion Dialog**:
   - Click **"Suggest phenotypes with LLM…"** button
   - This opens the LLM phenotyping dialog

4. **Configure LLM Settings**:

   - **Provider**: OpenAI, Anthropic (Claude), Google Gemini, or OpenAI-compatible endpoint
   - **Base URL**: Only for OpenAI-compatible endpoints (e.g., ``https://llm.example.edu/v1``)
   - **API key**: Enter the provider's API key, or leave blank to use the environment variable
     (see `Providers and Models`_). The key is masked and is never saved.
   - **Workspace ID**: Anthropic only, and only for keys not scoped to a workspace
   - **Cohort/tissue context**: Enter optional context (e.g., "human colorectal cancer")
   - **Model**: Click **Refresh models** and pick a model, or type any model ID
   - **Effort level**: **Provider default**, or a level the model supports
   - **System prompt**: Choose "Fine cell types" or "Broad cell types"
   - **Feature mode**: Choose "Markers only", "Morphometrics only", or "Both"
   - **Top-K intensity**: Number of top markers to include (default: 5)
   - **Top-K morphometric**: Number of top morphometric features (default: 5, only if "Both" mode)
   - **Parallel requests**: Clusters sent at once (default: 4; lower it for free-tier keys)

5. **Run Suggestions**:
   - Click **"Run Suggestion"** button
   - Progress bar shows analysis progress
   - Results are cached to avoid redundant API calls

6. **Review Suggestions**:
   - For each cluster, review the 3 suggested phenotypes
   - Read the rationale for each suggestion
   - Check confidence percentages
   - Select the most appropriate option using radio buttons

7. **Apply Names**:
   - Click **"Apply Names"** button to apply selected phenotypes
   - Selected phenotypes are applied to clusters
   - You can still manually edit after applying

8. **Close Dialog**:
   - Click **"Close"** to return to clustering dialog
   - Cached results are preserved for future use

**Caching:**

- Results are cached by cluster ID (not by provider or settings; each result's ``provenance`` records what produced it)
- If you re-run with the same clusters, cached results are displayed immediately
- Cache persists until you close the clustering dialog
- To refresh suggestions, re-run the analysis

Important Warnings and Limitations
-----------------------------------

.. warning::
   **LLM suggestions are not definitive.** Always manually review and validate all suggestions before using them in your analysis.

**Key Limitations:**

1. **Not Ground Truth**: LLM suggestions are AI-generated and may contain errors
   - Always verify against known marker profiles
   - Cross-reference with literature or expert knowledge
   - Use suggestions as starting points, not final answers

2. **Model Limitations**: Language models have limitations
   - May not recognize novel or rare cell types
   - May misinterpret ambiguous marker profiles
   - May suggest incorrect phenotypes if markers are non-specific
   - Performance varies by model and dataset

3. **Cost Considerations**: API calls incur costs
   - **Estimated cost**: Approximately $0.10 (10 cents)  query
   - Models are charged per token (input + output)
   - Larger models and reasoning increase costs
   - Monitor usage in your provider's account dashboard
   - Consider using smaller models for initial exploration

4. **Data Quality Dependency**: Suggestions depend on data quality
   - Poor clustering leads to poor suggestions
   - Missing or incorrect markers affect accuracy
   - Normalization artifacts can mislead the LLM

5. **Context Dependency**: Suggestions are context-dependent
   - Provide accurate tissue/cancer type context
   - Context helps but doesn't guarantee accuracy
   - Different contexts may yield different suggestions

**Best Practices:**

1. **Always Validate**: Never use LLM suggestions without manual review
2. **Start Broad**: Use broad mode for initial exploration
3. **Refine Manually**: Use suggestions as starting points for manual annotation
4. **Check Marker Profiles**: Verify suggestions against known marker profiles
5. **Use Multiple Models**: Try different models if suggestions seem off
6. **Provide Context**: Always provide accurate tissue/cancer type context
7. **Monitor Costs**: Keep track of API usage to avoid unexpected charges
8. **Cache Results**: Results are cached automatically to save costs

**When to Use LLM Phenotyping:**

- ✅ **Good for**: Initial exploration, getting started, brainstorming
- ✅ **Good for**: Well-characterized panels with known markers
- ✅ **Good for**: Standard cell types (T cells, B cells, macrophages, etc.)
- ❌ **Not ideal for**: Novel or rare cell types
- ❌ **Not ideal for**: Datasets with poor clustering quality
- ❌ **Not ideal for**: Panels with non-specific markers

**When NOT to Use LLM Phenotyping:**

- If you don't have an API key for a supported provider or access to an OpenAI-compatible endpoint
- If you need definitive, publication-ready annotations immediately
- If your dataset has very novel or rare cell types
- If cost is a major concern and you have many clusters

Tips and Best Practices
------------------------

1. **Model Selection**:
   - Start with a smaller, faster model at the provider's default effort for quick exploration
   - Use a larger model or a higher effort level for complex datasets
   - Record the model ID you used; the provenance saved with each result does this automatically

2. **Mode Selection**:
   - Use **Broad mode** for initial exploration
   - Switch to **Fine mode** once you understand your data
   - Fine mode is better for publication figures

3. **Feature Selection**:
   - Use **"Both"** mode to include all available information
   - Use **"Markers only"** if morphometrics are not informative
   - Adjust Top-K values based on your panel size

4. **Context Provision**:
   - Always provide accurate tissue/cancer type context
   - Include relevant treatment information if applicable
   - More context = better suggestions

5. **Validation Workflow**:
   - Review all suggestions before applying
   - Check marker profiles in heatmaps/differential expression plots
   - Compare suggestions across different models
   - Manually correct incorrect suggestions

6. **Cost Management**:
   - **Estimated cost**: ~$0.10 per query
   - Use smaller models for initial exploration (may reduce cost)
   - Cache results to avoid redundant API calls
   - Monitor usage in your provider's account dashboard

7. **Iterative Refinement**:
   - Start with broad suggestions
   - Refine manually based on marker profiles
   - Re-run with fine mode for final annotations
   - Combine LLM suggestions with manual annotation

8. **Quality Control**:
   - Verify suggestions make biological sense
   - Check that marker profiles match suggested phenotypes
   - Look for consistency across similar clusters
   - Flag uncertain suggestions for manual review

Example Workflow
----------------

1. **Initial Exploration**:
   - Run clustering
   - Open LLM phenotyping dialog
   - Select a fast, low-cost model
   - Choose "Broad cell types" mode
   - Provide tissue context
   - Run suggestions

2. **Review Suggestions**:
   - Review all cluster suggestions
   - Check confidence levels
   - Read rationales
   - Identify clusters needing manual review

3. **Refinement**:
   - Apply broad suggestions
   - Manually refine uncertain clusters
   - Re-run with "Fine cell types" mode for specific clusters
   - Use a larger model or higher effort level for difficult cases

4. **Final Annotation**:
   - Combine LLM suggestions with manual annotations
   - Verify all annotations in heatmaps/UMAPs
   - Export final annotations

Troubleshooting
---------------

**Common Issues:**

1. **"API Key Required" Error**:
   - Enter an API key for the selected provider, or set its environment variable
   - Check that the key belongs to the selected provider
   - Verify your account has credits or quota

2. **"No Clusters" Error**:
   - Run clustering first before using LLM phenotyping
   - Ensure clusters are available in the clustering dialog

3. **Poor Suggestions**:
   - Try a different model or a higher effort level
   - Switch between fine and broad mode
   - Provide more context
   - Check that clustering quality is good
   - Verify marker panel is appropriate

4. **High Costs**:
   - Use smaller models
   - Use a lower effort level or **Provider default**
   - Reduce Top-K values
   - Cache results to avoid redundant calls

5. **Slow Performance**:
   - Use faster models
   - Use a lower effort level
   - Process clusters in batches
   - Check internet connection

6. **"Could not list models"**:
   - Check the API key and, for OpenAI-compatible endpoints, the base URL (it usually ends in ``/v1``)
   - You can still type a model ID by hand and run suggestions

7. **Effort level errors**:
   - The model does not support the selected level. Choose **Provider default** or another level

8. **Invalid JSON Errors**:
   - The system automatically retries with repair instructions
   - If persistent, try a different model
   - Check that your API key has access to the selected model

**Getting Help:**

- Check your provider's status page if experiencing connection issues
- Verify your API key permissions
- Click **Refresh models** to see which models your key can access
- Check OpenIMC documentation for updates

