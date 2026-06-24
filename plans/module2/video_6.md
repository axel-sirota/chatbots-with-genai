# Module 2 Video 6: What If I Want Sonnet Instead, Enter LiteLLM - Cell-by-Cell Plan

sub_folders: [app, notebooks, slides]
slug: litellm_provider_swap

## Context

By the start of this video MedAssist is a working LangGraph react agent. Video 5 produced
`medassist.agent.graph` with `build_agent()` and `run_agent()`: a `create_react_agent` graph that
wires the Module 1 `web_search` and `file_search` (and later the small utilities) as tool nodes,
uses the `SYSTEM_PROMPT` persona, and answers a turn end to end. Every model call in that agent,
and in the hand loop before it, goes through one function: `medassist.llm.client.chat(messages)`.
That function still calls OpenAI directly (`from openai import OpenAI`,
`client.chat.completions.create(...)`), with the model id read from `config.get_settings().model_id`
(at this point the bare string `gpt-4o-mini`).

The pain this video makes the learner feel: the brain is hard wired to OpenAI. The moment a
colleague says "try Claude Sonnet instead" or "we need to run inside our AWS account", we would
have to rewrite the call code, the imports, and the response parsing. That is exactly the kind of
provider lock-in that bites real teams. This video routes every model call through LiteLLM so the
provider becomes a single string: `completion(model="openai/gpt-4o-mini", ...)`. Swapping to
`anthropic/claude-sonnet-4` or `bedrock/anthropic.claude-...` is then a config-only change, no code
edit, because LiteLLM speaks OpenAI format in and out for every provider.

The key insight the learner leaves with: do not bind your app to one model vendor. Put one thin
call layer (`chat(messages) -> str`) in front of the model and route it through LiteLLM, and the
provider becomes a configuration value you can change in one place. The `chat()` contract never
changes, so the loop, the graph, the tools, and the guardrails all keep working untouched.

**Coordination with Video 5**: `before/app/` for this video equals `after/app/` of video 5,
byte-for-byte. It contains `medassist.agent.graph` (`build_agent`, `run_agent`, `DEFAULT_TOOLS`,
`_model_string`) and the OpenAI-direct `medassist.llm.client.chat`. `app_artifact_in` of this video
equals `app_artifact_out` of video 5 (`medassist.agent.graph` with the OpenAI-direct `chat()`).

**Coordination with Video 7**: this video hands forward `medassist.llm.client.chat` rerouted
through `litellm.completion` and `config.DEFAULT_MODEL_ID` as a provider-prefixed string
(`openai/gpt-4o-mini`). Video 7 adds mem0 persistent memory alongside the messages list; it does
not touch the call layer, it relies on the now provider-agnostic `chat()`.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in the epilogue/deploy work)
- **LLM**: OpenAI gpt-4o-mini per the manifest, now expressed as the LiteLLM string
  `openai/gpt-4o-mini`; the Sonnet swap demo uses `anthropic/claude-sonnet-4`
- **Library choices**: `litellm>=1.89` (current stable 1.89.3, June 2026; AVOID the compromised
  1.82.7 / 1.82.8 from the March 2026 supply-chain incident). `langgraph` and `langchain-openai`
  already present from video 5; `langchain-anthropic` added only so the on-camera Sonnet swap is
  runnable. `openai` kept for the before/after comparison.
- **Dataset / source choices**: no dataset this video. The data sources are the OpenAI and (demo)
  Anthropic chat endpoints, reached through LiteLLM. The medical corpus under repo-root `assets/`
  is referenced by `file_search` but unchanged here.
- **App artifact**: carried IN = `medassist.agent.graph` (`build_agent`, `run_agent`),
  `medassist.llm.client.chat` (OpenAI-direct), `config.get_settings().model_id` (`gpt-4o-mini`);
  produced OUT = `medassist.llm.client.chat` routed through `litellm.completion`,
  `config.DEFAULT_MODEL_ID = "openai/gpt-4o-mini"` (a LiteLLM provider string).
- **Diagram index**:
  - Diagram slug: `provider_lockin_pain.mmd`
  - Diagram path: `plans/module2/video_6/diagrams/provider_lockin_pain.mmd`
  - Description: a flowchart showing the agent calling the current `chat()` which imports
    `OpenAI()` and calls `client.chat.completions.create`, with a single hard edge to "OpenAI only".
    A branch labeled "try Claude Sonnet?" runs into a red wall box "rewrite the call code: new
    import, new client, new response parsing". The point is that the provider is welded into the
    code, so swapping means editing code, not config.
  - Diagram slug: `litellm_hub.mmd`
  - Diagram path: `plans/module2/video_6/diagrams/litellm_hub.mmd`
  - Description: a hub-and-spoke flowchart. The agent (graph) -> `chat(messages)` ->
    `litellm.completion(model=string, messages=...)` sits in the center as one hub. From the hub,
    three spokes fan out, each selected by the model-string prefix: `openai/...` -> OpenAI,
    `anthropic/...` -> Anthropic (Claude Sonnet), `bedrock/...` -> AWS Bedrock. A return arrow shows
    every provider sending back the SAME OpenAI-shaped response (`choices[0].message.content`), so
    the code above the hub never changes. A small note: each provider reads its own env key
    (OPENAI_API_KEY, ANTHROPIC_API_KEY, AWS creds), read lazily at call time.
  - Diagram slug: `config_string_swap.mmd`
  - Diagram path: `plans/module2/video_6/diagrams/config_string_swap.mmd`
  - Description: a flowchart of the config-driven swap. `config.get_settings().model_id` (a single
    string) flows into `chat()` -> `litellm.completion(model=...)`. Three stacked example values of
    that one string are shown (`openai/gpt-4o-mini`, `anthropic/claude-sonnet-4`,
    `bedrock/anthropic.claude-sonnet-4-...`), each labeled "one edit, zero code change". A side
    branch shows the LangGraph path: the graph converts the slash form to the colon form
    (`openai:gpt-4o-mini`) that `init_chat_model` / `create_react_agent` expect.

## App Delta

What `before/app/` already contains (== prior video `after/app/`, byte-for-byte):
- `medassist.agent.graph`: the LangGraph react agent from video 5. `build_agent(tools, prompt)` calls
  `create_react_agent` with the Module 1 `web_search` / `file_search` tools and the `SYSTEM_PROMPT`;
  `run_agent(user_message)` invokes it and returns the final answer string. `_model_string()` reads
  `get_settings().model_id` and prefixes it for `init_chat_model`.
- `medassist.llm.client.chat(messages) -> str`: the model call layer, calling OpenAI DIRECTLY
  (`from openai import OpenAI`, `client = OpenAI(api_key=...)`,
  `client.chat.completions.create(model=settings.model_id, messages=messages)`), returning
  `response.choices[0].message.content`.
- `medassist.config`: `get_settings()` returns `Settings(model_id=..., openai_api_key=...,
  serper_api_key=...)`; `DEFAULT_MODEL_ID = "gpt-4o-mini"` (the bare OpenAI form).

What `after/app/` must add this video:
- Rewrite `medassist/llm/client.py` `chat(messages) -> str` to route through LiteLLM:
  `from litellm import completion`; `completion(model=get_settings().model_id, messages=messages)`;
  return `response.choices[0].message.content`. The function name, signature, and return type stay
  IDENTICAL to the Module 1 OpenAI-direct `chat()`, so `agent.loop`, `agent.graph`, and everything
  built on `chat()` keep working with no edit. (LiteLLM reads `OPENAI_API_KEY` from the environment,
  so the explicit api-key plumbing is no longer needed in this function.)
- Change `medassist/config.py` `DEFAULT_MODEL_ID` from `"gpt-4o-mini"` to `"openai/gpt-4o-mini"`
  (the LiteLLM provider-prefixed string), still overridable via `MEDASSIST_MODEL_ID`. This is the
  single value that makes the provider swappable: set it to `anthropic/claude-sonnet-4` or
  `bedrock/anthropic.claude-...` and no code changes.
- `medassist.agent.graph._model_string()` already accepts either the bare or the prefixed form and
  normalizes slash to colon for `init_chat_model`, so the graph keeps working unchanged with the new
  prefixed default. (No edit needed there; the plan records the continuity.)

app_artifact_in: medassist.agent.graph (build_agent, run_agent), medassist.llm.client.chat (OpenAI-direct), config.get_settings().model_id ("gpt-4o-mini")
app_artifact_out: medassist.llm.client.chat (via litellm.completion), config.DEFAULT_MODEL_ID ("openai/gpt-4o-mini")

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. One slide group per concept,
plus a hook, a take-home, and a bridge.

- Slide 1 (hook): "Your agent works. Now your boss wants Claude Sonnet." One line: a great agent
  welded to one vendor is one request away from a rewrite.
- Slide 2 (problem felt): provider lock-in. `chat()` imports `OpenAI()` and parses OpenAI responses;
  switching providers means new import, new client, new parsing. Carries the `provider_lockin_pain`
  diagram.
- Slide 3 (Concept B, the LiteLLM hub): one call, any provider. `litellm.completion(model=string)`
  speaks OpenAI format in and out; the provider is just the string prefix. Carries the
  `litellm_hub` diagram.
- Slide 4 (Concept C, the config-string swap): put the model string in config and the whole app
  retargets in one edit; the `chat()` contract never changes so the graph and tools are untouched.
  Carries the `config_string_swap` diagram.
- Slide 5 (take-home): production practices. Fallback model lists for high availability, cost
  tracking across providers with `completion_cost`, provider choice as a data-residency decision
  (Bedrock in-region keeps PHI in the AWS account), and pinning litellm off the compromised versions.
- Slide 6 (bridge): the model now sits behind LiteLLM, so the module's Bedrock epilogue is just a
  model-string change. Next (Video 7) we give MedAssist real memory with mem0.

## Deliverables

- **Before notebook (unsolved)**: `module_2/video_6/before/notebooks/litellm_provider_swap.ipynb`
- **After notebook (solved)**:    `module_2/video_6/after/notebooks/litellm_provider_swap.ipynb`
- **Before app (full copy)**:     `module_2/video_6/before/app/`  (== video 5 after/app)
- **After app (full copy)**:      `module_2/video_6/after/app/`
- **Before slides (HTML deck)**:  `module_2/video_6/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup (install, imports, keys) | 3 min | Code (runnable) |
| Section 1: Concept A - provider lock-in pain | 8 min | Problem + Diagram + 2 live-fill cells |
| Section 2: Concept B - the LiteLLM hub, one call any provider | 10 min | Problem + Diagram + 2 live-fill cells |
| Section 3: Concept C - the config-string swap (after/app delta) | 9 min | Problem + Diagram + 2 live-fill cells |
| Section 4: Wrap-up, production take-homes, bridge to mem0 | 3 min | Markdown + run by hand |
| **Total** | **~33 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

The notebook slug is `litellm_provider_swap`. The before copy ships every teaching code cell as a
bare `# None`; the after copy fills each one with the runnable reference shown below under "after
fill". Setup cells (installs, imports, keys) are fully runnable in BOTH copies.

## Cell 0 - Markdown: Title and Overview

```markdown
# 🔀 MedAssist Video 6: Swapping the Model Provider with LiteLLM

MedAssist is now a real LangGraph agent. But its brain is welded to OpenAI: every model call goes
through `chat()`, which imports the OpenAI client and parses OpenAI responses. The day someone asks
for Claude Sonnet, or for the call to run inside our own AWS account, we would be rewriting code. In
this notebook we route every model call through LiteLLM so the provider becomes one string we can
change in config, with no code edit at all.

**Learning objectives**
- Feel provider lock-in: see how `chat()` is bound to OpenAI and what swapping would cost.
- Use `litellm.completion(model="openai/gpt-4o-mini", ...)` as a drop-in that speaks OpenAI format
  in and out for any provider, selected by the model-string prefix.
- Move the model string into config so the whole app retargets in one edit, while the
  `chat(messages) -> str` contract stays identical and the agent keeps working untouched.

MedAssist answers are informational, not diagnostic. The provider swap changes where the model runs,
never that scope.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

We install LiteLLM (pinned to a current, clean version), plus `langchain-anthropic` so we can
actually run a Claude Sonnet swap on camera. `langgraph` and `langchain-openai` are already here from
Video 5. Then we load our keys with getpass so nothing secret is typed into a cell.
```

## Cell 2 - Code: Installs (runnable in before and after)

```python
# litellm pinned >=1.89 (current stable 1.89.3). We deliberately avoid 1.82.7/1.82.8, the versions
# hit by the March 2026 supply-chain incident. langchain-anthropic lets us run the Sonnet swap live.
!pip install -q "litellm>=1.89" "openai>=1.40" langchain-openai langchain-anthropic
```

## Cell 3 - Code: Imports + keys (runnable in before and after)

```python
import os
import getpass
from openai import OpenAI         # the "before" client, to feel the lock-in
from litellm import completion    # the "after" call layer: one function, any provider

# Load both keys with getpass so they never appear in the notebook. LiteLLM reads these from the
# environment automatically, per provider, at call time.
os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API Key: ")
os.environ["ANTHROPIC_API_KEY"] = getpass.getpass("Anthropic API Key (for the Sonnet swap demo): ")

print("Setup complete. OpenAI and LiteLLM ready.")
```

## Cell 4 - Markdown: Concept A Beat 1 - Problem (the model is welded to one vendor)

```markdown
## Section 1: The agent's brain is welded to OpenAI

Our agent is good, but look at where every model call ends up: `medassist.llm.client.chat`. Today it
imports `OpenAI`, builds an `OpenAI()` client, calls `client.chat.completions.create(...)`, and reads
`response.choices[0].message.content`. Every one of those lines is OpenAI-specific.

So what happens when someone says "let's try Claude Sonnet"? We would change the import, the client,
the call, and possibly the response parsing. The provider is not a setting; it is baked into the
code. Let us feel that by writing the OpenAI-only call the way `chat()` does it today.

<!-- on camera: stress that nothing here is wrong, it just hard-codes the vendor. That is the lock-in. -->
```

## Cell 5 - Code: Concept A Beat 1 - runnable naive example (NOT # None, it runs)

```python
# The way chat() talks to the model TODAY: OpenAI client, OpenAI call, OpenAI response parsing.
client = OpenAI()
resp = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "In one sentence, what is hypertension?"}],
)
print(resp.choices[0].message.content)
# Every line here names OpenAI. To use Claude instead, all of it would have to change.
```

## Cell 6 - Markdown: Concept A Beat 2 - Diagram (provider lock-in)

```markdown
<!-- DIAGRAM: provider_lockin_pain -->

The diagram shows the agent calling `chat()`, which imports `OpenAI()` and is hard-wired to a single
provider. The "try Claude Sonnet?" branch runs straight into a wall: rewrite the call code.

[View diagram](diagrams/provider_lockin_pain.mmd)

- Diagram slug: `provider_lockin_pain.mmd`
- Diagram path: `plans/module2/video_6/diagrams/provider_lockin_pain.mmd`
- Description: flowchart. "agent (graph)" -> "chat(messages)" -> "from openai import OpenAI; OpenAI()"
  -> "client.chat.completions.create" -> single hard edge to "OpenAI only". A separate branch
  "Want Claude Sonnet?" -> red wall box "rewrite: new import, new client, new response parsing". The
  visual point: the provider is welded into the code, so a swap is a code change, not a config change.
```

## Cell 7 - Markdown: Concept A Beat 3 - isolated demo lead-in

```markdown
### Isolated demo: name everything that is OpenAI-specific

Before we fix anything, let us make the lock-in concrete in isolation. We will list, in plain Python,
the OpenAI-specific pieces of a single call: the import, the client constructor, the method path. No
app, just an inventory of what would have to change to switch vendors.

<!-- on camera: this inventory is the motivation; every item is a thing LiteLLM will make disappear. -->
```

## Cell 8 - Code: Concept A Beat 3 - isolated demo (# None in before)

```python
# None
```

After fill (after/notebooks reference for Cell 8):
```python
# Inventory the vendor-specific surface of one OpenAI call. Standalone, no app.
openai_specific = [
    "import: from openai import OpenAI",
    "client: OpenAI(api_key=...)",
    "method: client.chat.completions.create(...)",
    "model name: 'gpt-4o-mini' (bare, OpenAI-only form)",
]
for item in openai_specific:
    print("would have to change:", item)
# Four things to change per provider. LiteLLM collapses all of them into one model string.
```

## Cell 9 - Markdown: Concept A Beat 4 - app-build lead-in

```markdown
### Where the lock-in lives in MedAssist

The lock-in is not spread across the app; it is concentrated in one function,
`medassist.llm.client.chat`, the call layer the whole agent funnels through. Let us look at the
shape of today's `chat()` so we know exactly what we are about to replace. The agent
(`medassist.agent.graph.run_agent`) calls `chat()` indirectly through the model it builds; the
contract everyone depends on is simply `chat(messages) -> str`.

<!-- on camera: point at chat() from Module 1. The fix is one function; the contract stays the same. -->
```

## Cell 10 - Code: Concept A Beat 4 - app build (# None in before)

```python
# None
```

After fill (after/notebooks reference for Cell 10):
```python
# Today's chat() in MedAssist, reproduced to see exactly what we will replace. This is the OpenAI-
# direct call layer the whole agent funnels through (medassist.llm.client.chat).
def chat_openai_direct(messages):
    client = OpenAI()                                  # vendor-specific
    response = client.chat.completions.create(         # vendor-specific
        model="gpt-4o-mini",                           # bare OpenAI form
        messages=messages,
    )
    return response.choices[0].message.content

print(chat_openai_direct([{"role": "user", "content": "Define tachycardia in one line."}]))
# The contract everything depends on is just chat(messages) -> str. We will keep that and change only
# the inside.
```

## Cell 11 - Markdown: Concept B Beat 1 - Problem (we want one call, any provider)

```markdown
## Section 2: One call, any provider, with LiteLLM

What we want is a single call that does not care who the vendor is. Give it a model string and a
messages list; get back a reply. LiteLLM does exactly this: `litellm.completion(model=..., messages=...)`
takes the OpenAI request format and returns the OpenAI response format for over a hundred providers.
The provider is chosen by the prefix on the model string: `openai/gpt-4o-mini`,
`anthropic/claude-sonnet-4`, `bedrock/anthropic.claude-...`.

Because the response comes back in OpenAI shape, `response.choices[0].message.content` reads the
reply no matter which provider answered. That is the whole trick.

<!-- on camera: emphasize "OpenAI format in and out". The prefix is the only thing that changes. -->
```

## Cell 12 - Markdown: Concept B Beat 2 - Diagram (the LiteLLM hub)

```markdown
<!-- DIAGRAM: litellm_hub -->

The diagram shows LiteLLM as a single hub between the agent and every provider. One `completion()`
call fans out to OpenAI, Anthropic (Claude Sonnet), or Bedrock by the model-string prefix, and they
all return the same OpenAI-shaped response.

[View diagram](diagrams/litellm_hub.mmd)

- Diagram slug: `litellm_hub.mmd`
- Diagram path: `plans/module2/video_6/diagrams/litellm_hub.mmd`
- Description: hub-and-spoke flowchart. "agent (graph)" -> "chat(messages)" ->
  "litellm.completion(model=string, messages)" as one central hub. Three spokes leave the hub, each
  labeled by prefix: "openai/..." -> OpenAI, "anthropic/..." -> Anthropic (Claude Sonnet),
  "bedrock/..." -> AWS Bedrock. A single return arrow shows all three sending back the SAME
  OpenAI-shaped response read as choices[0].message.content, so the code above the hub never changes.
  A side note: each provider reads its own env key (OPENAI_API_KEY, ANTHROPIC_API_KEY, AWS creds),
  read lazily at call time.
```

## Cell 13 - Markdown: Concept B Beat 3 - isolated demo lead-in

```markdown
### Isolated demo: the same prompt to two providers, same code

Let us prove the claim in isolation. We send one prompt through `litellm.completion` twice, changing
only the model string from an OpenAI model to a Claude Sonnet model. Same call, same response
parsing, two different vendors. No app, just LiteLLM.

<!-- on camera: this is the "aha": only the string changed, and Claude answered through the same code. -->
```

## Cell 14 - Code: Concept B Beat 3 - isolated demo (# None in before)

```python
# None
```

After fill (after/notebooks reference for Cell 14):
```python
# One prompt, two providers, identical code. Only the model string changes. Standalone, no app.
prompt = [{"role": "user", "content": "In one sentence, what is hypertension?"}]

for model_string in ["openai/gpt-4o-mini", "anthropic/claude-sonnet-4"]:
    response = completion(model=model_string, messages=prompt)
    print(model_string, "->", response.choices[0].message.content)
# Same completion() call, same choices[0].message.content parsing, two different vendors answering.
```

## Cell 15 - Markdown: Concept B Beat 4 - app-build lead-in

```markdown
### Reroute MedAssist's chat() through LiteLLM

Now we apply it to the app's real call layer. We rewrite `chat(messages)` so its body uses
`litellm.completion` instead of the OpenAI client, while keeping the exact same signature and return
type. This is the heart of the `after/app/` change to `medassist/llm/client.py`. Crucially,
`medassist.agent.graph.run_agent` and the tools do not change at all: they only ever depended on
`chat(messages) -> str`.

<!-- on camera: keep the function name and shape identical; only the inside changes. The agent is untouched. -->
```

## Cell 16 - Code: Concept B Beat 4 - app build (# None in before)

```python
# None
```

After fill (after/notebooks reference for Cell 16; this IS the after/app client.py chat() body):
```python
# The new chat() for MedAssist. Same signature as the Module 1 OpenAI-direct version, LiteLLM inside.
def chat(messages: list[dict]) -> str:
    """Send a messages list to the model via LiteLLM and return the reply text."""
    response = completion(model="openai/gpt-4o-mini", messages=messages)  # model id will come from config
    return response.choices[0].message.content

# Same contract the agent already depends on. Prove it answers exactly like before.
print(chat([{"role": "user", "content": "Define tachycardia in one line."}]))
# In after/app, model="openai/gpt-4o-mini" is replaced by get_settings().model_id (Concept C).
```

## Cell 17 - Markdown: Concept B take-home note (gotchas)

```markdown
A few LiteLLM gotchas worth knowing now: the model string must carry a provider prefix
(`openai/...`, `anthropic/...`) or routing is ambiguous; each provider reads its OWN env key and that
key is read lazily, so a wrong or missing key only fails the moment you actually call that provider,
not at import; and while LiteLLM normalizes the response across providers, if you ever hand-build the
next turn's messages, note OpenAI uses `tool_call_id` while Anthropic uses `tool_use_id` (LiteLLM
maps the response, so our agent does not have to care).
```

## Cell 18 - Markdown: Concept C Beat 1 - Problem (a literal string is still hardcoded)

```markdown
## Section 3: Make the provider a config value

We rerouted `chat()` through LiteLLM, but we still hardcoded `"openai/gpt-4o-mini"` inside the
function. That is better (one line to change instead of four), but it is still a code edit, and the
model string is now scattered wherever it appears. The real win is to put the model string in ONE
place, our config, so the whole app retargets by changing a single setting, and so an operator can
override it with an environment variable without touching code at all.

<!-- on camera: this is the difference between "easier to swap" and "swap with zero code change". -->
```

## Cell 19 - Markdown: Concept C Beat 2 - Diagram (the config-string swap)

```markdown
<!-- DIAGRAM: config_string_swap -->

The diagram shows the model string flowing from config into `completion()`, with three example
values that each retarget the whole app in one edit, and the LangGraph slash-to-colon detail.

[View diagram](diagrams/config_string_swap.mmd)

- Diagram slug: `config_string_swap.mmd`
- Diagram path: `plans/module2/video_6/diagrams/config_string_swap.mmd`
- Description: flowchart. "config.get_settings().model_id (one string)" -> "chat()" ->
  "litellm.completion(model=...)". Off the config node, three stacked example values:
  "openai/gpt-4o-mini", "anthropic/claude-sonnet-4", "bedrock/anthropic.claude-sonnet-4-..." each
  tagged "one edit, zero code change" (also overridable via MEDASSIST_MODEL_ID). A side branch from
  config to "medassist.agent.graph._model_string()" shows it converting the slash form to the colon
  form ("openai:gpt-4o-mini") that init_chat_model / create_react_agent expect, so the LangGraph
  path stays consistent with the config string.
```

## Cell 20 - Markdown: Concept C Beat 3 - isolated demo lead-in

```markdown
### Isolated demo: read the model from a tiny settings object

Let us practice the pattern in isolation: a small settings object holds one `model_id` string, and a
function reads it and calls `completion`. Then we override the string and call again, to see the same
function reach a different provider with no change to the function itself.

<!-- on camera: the function never changes; only the value in settings does. That is config-driven swap. -->
```

## Cell 21 - Code: Concept C Beat 3 - isolated demo (# None in before)

```python
# None
```

After fill (after/notebooks reference for Cell 21):
```python
# Settings drives the model. The calling function is fixed; only the setting changes. Standalone.
from dataclasses import dataclass, replace

@dataclass
class TinySettings:
    model_id: str = "openai/gpt-4o-mini"

def ask(settings, question):
    response = completion(model=settings.model_id, messages=[{"role": "user", "content": question}])
    return response.choices[0].message.content

settings = TinySettings()
print("default:", ask(settings, "What is a normal resting heart rate?"))
print("swapped:", ask(replace(settings, model_id="anthropic/claude-sonnet-4"),
                       "What is a normal resting heart rate?"))
# Same ask() function, two providers, driven entirely by the settings value.
```

## Cell 22 - Markdown: Concept C Beat 4 - app-build lead-in (the after/app delta)

```markdown
### Land it in MedAssist: config string plus a LiteLLM chat()

Now the real change that ships in `after/app/`. Two edits: in `medassist/config.py`,
`DEFAULT_MODEL_ID` becomes the provider-prefixed `"openai/gpt-4o-mini"` (still overridable via
`MEDASSIST_MODEL_ID`); in `medassist/llm/client.py`, `chat()` reads
`get_settings().model_id` and passes it to `litellm.completion`. After this, swapping MedAssist to
Claude Sonnet (or later to Bedrock) is one config value, no code change. The agent
(`medassist.agent.graph`) keeps working because `chat()` is unchanged in shape and
`_model_string()` already normalizes the prefixed string for LangGraph.

<!-- on camera: show that get_settings().model_id is the single knob; the agent code is not touched. -->
```

## Cell 23 - Code: Concept C Beat 4 - app build (# None in before)

```python
# None
```

After fill (after/notebooks reference for Cell 23; this IS the after/app config + client delta):
```python
# after/app config.py: the default model id becomes a LiteLLM provider string (overridable).
import os
DEFAULT_MODEL_ID = "openai/gpt-4o-mini"   # was "gpt-4o-mini"; swap to anthropic/... or bedrock/...

def get_settings_model_id():
    return os.environ.get("MEDASSIST_MODEL_ID", DEFAULT_MODEL_ID)

# after/app llm/client.py: chat() reads the model id from config and routes through LiteLLM.
def chat(messages: list[dict]) -> str:
    """Send a messages list to the model via LiteLLM and return the reply text."""
    response = completion(model=get_settings_model_id(), messages=messages)
    return response.choices[0].message.content

# Prove the config string flows through: default openai, then override to Sonnet, same chat().
print("default provider:", chat([{"role": "user", "content": "Define bradycardia in one line."}]))
os.environ["MEDASSIST_MODEL_ID"] = "anthropic/claude-sonnet-4"
print("after one config change:", chat([{"role": "user", "content": "Define bradycardia in one line."}]))
del os.environ["MEDASSIST_MODEL_ID"]  # reset for the rest of the session
```

## Cell 24 - Markdown: Wrap-up and bridge (Section 4)

```markdown
## Wrap-up: MedAssist's model is now swappable

We put one thin call layer in front of the model and routed it through LiteLLM. `chat(messages) -> str`
is unchanged in shape, so the agent, the tools, and the guardrails all keep working, but the provider
is now a single config string. Change `MEDASSIST_MODEL_ID` and MedAssist talks to OpenAI, Claude
Sonnet, or anything LiteLLM supports, with no code edit.

Production take-homes for a provider-agnostic call layer:
- Configure a fallback model list (for example OpenAI first, Claude Sonnet as backup) so a rate limit
  or outage on one provider does not take the assistant down; LiteLLM tries them in order.
- Track spend across providers with `litellm.completion_cost(response)` so you can compare what a
  question costs on gpt-4o-mini versus Sonnet and budget per model.
- Treat provider choice as a data-residency decision: for a medical assistant handling PHI, Bedrock
  with in-region inference keeps the model call inside your AWS account and region. That is the whole
  reason the Bedrock epilogue is a one-string change, not a rewrite.
- Pin LiteLLM to a current, clean release (>=1.89) and avoid the compromised 1.82.7 / 1.82.8 builds.

Next video: real memory with mem0 (Video 7), so MedAssist remembers salient facts across turns and
sessions instead of only replaying the message list. The Bedrock epilogue then points this same
`chat()` at Claude on Bedrock by changing only the model string.
```

# VERIFICATION CHECKLIST

- [x] Video title and learning objectives clear (Cell 0)
- [x] App Delta states before/app contents and the after/app additions, by exact artifact name
      (medassist.agent.graph, medassist.llm.client.chat, config.DEFAULT_MODEL_ID in/out)
- [x] Colab setup: install (Cell 2) + imports + keys (Cell 3), all runnable
- [x] Every concept has all 4 beats (A: Cells 4-10, B: Cells 11-16, C: Cells 18-23)
- [x] Every concept has a diagram placeholder (provider_lockin_pain, litellm_hub,
      config_string_swap), each indexed in Context with slug, path, and description
- [x] Every teaching code cell is a bare `# None` in the before copy (Cells 8, 10, 14, 16, 21, 23);
      after-fill references provided for the solved copy
- [x] Beat 3 is an isolated demo (Cells 8, 14, 21); Beat 4 advances MedAssist (Cells 10, 16, 23)
- [x] Beat 4 references the prior app artifact by exact name (medassist.llm.client.chat,
      medassist.agent.graph.run_agent, config.get_settings().model_id, _model_string)
- [x] app_artifact_in / app_artifact_out stated (App Delta section)
- [x] Slides outline present (6 slides, before/slides only)
- [x] No dataset this video; LiteLLM endpoints reached via provider keys (corpus unchanged)
- [x] Library versions pinned to web-verified current stable (litellm>=1.89, 1.89.3 June 2026;
      avoid 1.82.7/1.82.8)
- [x] Recording timing reasonable for one video (~33 min)
- [x] Bridges to next video in wrap-up (Video 7 mem0; Bedrock epilogue via model string)
- [x] before/app of video 6 equals after/app of video 5, byte-for-byte (recorded in Context and App
      Delta); app_artifact_in of video 6 equals app_artifact_out of video 5

# RESEARCH VALIDATED (June 2026)

1. https://pypi.org/project/litellm/ - litellm latest stable 1.89.3 (June 20 2026); import is
   `from litellm import completion`; supports Python 3.10-3.13.
2. https://docs.litellm.ai/docs/completion - LiteLLM completion() input params are the same as the
   OpenAI Create Chat Completion, letting you call OpenAI, Anthropic, Bedrock and others in one format.
3. https://docs.litellm.ai/docs/completion/output - the response is an OpenAI-compatible ModelResponse;
   read the reply at choices[0].message.content and tool calls at choices[0].message.tool_calls;
   finish_reason is normalized to OpenAI values across providers.
4. https://docs.litellm.ai/docs/set_keys - LiteLLM reads a per-provider env key (OPENAI_API_KEY,
   ANTHROPIC_API_KEY, ...) and routes by the model-name prefix; keys can also be set in code or per call.
5. https://fixdevs.com/blog/litellm-not-working/ - the model string must be provider-prefixed
   (openai/..., anthropic/...) or routing is ambiguous; per-provider keys are read LAZILY so a missing
   key fails only at the call to that provider; OpenAI uses tool_call_id while Anthropic uses
   tool_use_id (LiteLLM normalizes the response).
6. https://langchain-ai.lang.chat/langgraph/agents/models/ - create_react_agent with a string model
   delegates to init_chat_model, which uses the colon form ("openai:gpt-4o-mini"); the provider
   package (langchain-openai, langchain-anthropic) must be installed for that path.
7. https://docs.litellm.ai/docs/providers/bedrock - the Bedrock model string is
   bedrock/anthropic.claude-sonnet-4-20250115-v1:0 (or bedrock/converse/... which parses ARNs); set
   AWS_REGION_NAME for the region where Bedrock is enabled.
8. https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-sonnet-4-6.html -
   Bedrock In-Region inference keeps requests within a single region for strict data residency, the
   reason a PHI-handling assistant prefers Bedrock.
9. https://docs.litellm.ai/docs/proxy/reliability - a fallback model list is tried in order on
   failure or rate limit, giving the assistant high availability across providers.
10. https://docs.litellm.ai/docs/completion/token_usage - litellm.completion_cost(response) returns
    the USD cost of a call across providers, enabling per-model cost comparison and budgeting.
11. https://docs.litellm.ai/blog/security-update-march-2026 - a March 2026 supply-chain incident
    affected specific litellm patch builds; pin to a current clean release (>=1.89).
