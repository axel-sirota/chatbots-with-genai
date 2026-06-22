# Module 1 Epilogue: The Same Calls on Bedrock - Build Plan

slug: bedrock-same-calls
sub_folders: [app, notebooks, slides]

## Context

By the end of Module 1, MedAssist is a small Gradio chat app that calls OpenAI. The app
(`before/app/` here == `module_1/video_6/after/app/`, byte-for-byte) already has:

- a Gradio chat UI the learner talks to in the browser (the `medassist_app` spine),
- a running conversation `messages` list (system + user + assistant turns) that gives it memory,
- a `MEDASSIST_SYSTEM_PROMPT` string that sets the informational-not-diagnostic persona,
- a `chat(messages)` style call into OpenAI using the `openai` client `chat.completions.create`,
- a `web_search(query)` function (serper.dev) the learner runs by hand,
- a `file_search(query)` keyword function over the medical files in `assets/medical_files/`.

The whole module called OpenAI directly. This epilogue answers one question that matters for
healthcare and finance teams: what if your data legally cannot leave your own cloud account? We
repeat the exact same chat calls, but against Claude on AWS Bedrock, called directly with the AWS
SDK (boto3 `bedrock-runtime`). There is no abstraction layer yet, on purpose: Module 1 called
OpenAI directly, so we call Bedrock directly too, in the same spirit.

The key insight the learner leaves with: moving a provider by hand is real work. The conversation
memory mechanic is identical (both APIs are stateless, you send the full history every call), but
the call shape is different in three concrete ways the learner must translate by hand. That felt
friction is exactly what Module 2 removes with LiteLLM, where the same swap becomes a one line
model string change.

**Coordination with Video 6**: `before/app/` of the epilogue equals `after/app/` of video_6,
byte-for-byte. The artifacts carried in are the `medassist_app` Gradio spine, the `messages` list,
the `MEDASSIST_SYSTEM_PROMPT`, the OpenAI `chat()` call, `web_search`, and `file_search`. This
video touches ONLY the call layer.

**Coordination with Module 2**: this epilogue ends by naming the pain (a by-hand provider swap:
reshape content, move the system prompt, change the response path). Module 2 video 6 introduces
LiteLLM so that pain collapses to one line, and the Module 2 epilogue then points the whole agent
at Bedrock by changing only the LiteLLM model string. This epilogue is the "before" that makes the
LiteLLM "after" land.

**Key decisions:**
- **Environment**: local laptop + Google Colab for the concept notebook. This is the first time the
  course touches AWS, so it stays deliberately small: one client, one call, then the app swap.
- **LLM**: Claude on AWS Bedrock, called directly via boto3 `bedrock-runtime` `converse`. No
  LiteLLM here (LiteLLM enters in Module 2). Model id is a manifest/env value
  `BEDROCK_MODEL_ID`, defaulting to the current cheapest fast Claude inference profile
  `us.anthropic.claude-haiku-4-5-v1:0`; do not hardcode a brittle bare id in app code.
- **Library choices**: `boto3` (current stable, `converse` needs botocore >= 1.34.116 which any
  current boto3 far exceeds), `gradio`, `requests`, `python-dotenv`. The after/app `requirements.txt`
  replaces `openai` with `boto3`; `gradio`, `requests`, `python-dotenv` stay.
- **Dataset / source choices**: unchanged. `file_search` still reads `assets/medical_files/`
  (shared at repo root, not copied). No new data this video.
- **App artifact**: carried IN = `[medassist_app, web_search, file_search]` (plus the `messages`
  list, `MEDASSIST_SYSTEM_PROMPT`, the OpenAI `chat()` call). produced OUT = the same app with the
  call layer on Bedrock: a `bedrock` runtime client and a `bedrock_chat(messages)` call that
  replaces the OpenAI call, with `web_search`, `file_search`, the `messages` memory, the Gradio UI,
  and `MEDASSIST_SYSTEM_PROMPT` unchanged.
- **Diagram index**:
  - Diagram slug: `why_bedrock_trust_boundary.mmd`
    - Diagram path: `plans/module1/video_epilogue/diagrams/why_bedrock_trust_boundary.mmd`
    - Description: a flowchart with two subgraph trust boundaries. Left: the laptop sends the
      prompt OUT across the boundary to the OpenAI API (an outside service). Right: the laptop
      sends the prompt to Bedrock INSIDE the customer AWS account boundary, so prompts and
      completions stay within the AWS network. Shows the data-residency contrast that motivates
      Bedrock.
  - Diagram slug: `bedrock_call_round_trip.mmd`
    - Diagram path: `plans/module1/video_epilogue/diagrams/bedrock_call_round_trip.mmd`
    - Description: a sequence diagram of one direct Bedrock call round trip. Participants: Laptop
      (boto3 client), AWS account, Bedrock runtime, Claude model. Shows `converse(modelId,
      messages, system, inferenceConfig)` going in and the response coming back with the text at
      `output.message.content[0].text`. Mirrors how the OpenAI call was first taught in video_2 as
      a request/response round trip.
  - Diagram slug: `swap_the_call_layer.mmd`
    - Diagram path: `plans/module1/video_epilogue/diagrams/swap_the_call_layer.mmd`
    - Description: a flowchart of the MedAssist spine showing what changes vs what stays. The
      Gradio UI, the `messages` memory, `MEDASSIST_SYSTEM_PROMPT`, `web_search`, and `file_search`
      nodes are marked UNCHANGED. Only the single call node changes from `openai
      chat.completions.create` to `bedrock.converse`. Makes visible that the provider swap is one
      box, not a rewrite of the app.

## App Delta

What `before/app/` already contains (== prior video `after/app/`, byte-for-byte):
- `medassist_app`: the Gradio `ChatInterface` (or `Blocks`) chat UI and its message handler.
- the running `messages` list that holds `MEDASSIST_SYSTEM_PROMPT` plus user/assistant turns.
- `MEDASSIST_SYSTEM_PROMPT`: the informational-not-diagnostic persona string.
- the OpenAI call: an `openai` client and a `chat(messages)` helper calling
  `client.chat.completions.create(model=..., messages=messages)` and reading
  `response.choices[0].message.content`.
- `web_search(query)`: serper.dev top-results function (calls serper.dev, not the LLM).
- `file_search(query)`: keyword search over `assets/medical_files/` (reads local files, not the LLM).
- `requirements.txt`: `openai`, `gradio`, `requests`, `python-dotenv`.

What `after/app/` must add this video (the call-layer swap, nothing else):
- replace the `openai` client with a Bedrock runtime client built ONCE:
  `bedrock = boto3.client("bedrock-runtime", region_name=AWS_REGION,
  config=Config(retries={"mode": "adaptive", "max_attempts": 10}))`, reading AWS creds and region
  from env (`.env` / environment), defaulting region to `us-east-1` and model to
  `BEDROCK_MODEL_ID = "us.anthropic.claude-haiku-4-5-v1:0"`.
- replace the `chat(messages)` helper with `bedrock_chat(messages)` that, building on the SAME
  `messages` list and the SAME `MEDASSIST_SYSTEM_PROMPT`:
  - splits the system prompt OUT of the list and passes it as `system=[{"text": MEDASSIST_SYSTEM_PROMPT}]`,
  - reshapes each remaining user/assistant turn so `content` becomes `[{"text": turn_text}]`,
  - calls `bedrock.converse(modelId=BEDROCK_MODEL_ID, messages=converted, system=...,
    inferenceConfig={"maxTokens": 1024, "temperature": 0.3})`,
  - returns `response["output"]["message"]["content"][0]["text"]`.
- point the Gradio handler at `bedrock_chat` instead of the OpenAI `chat`. The handler still
  appends the assistant reply back into `messages` (same memory mechanic).
- `web_search`, `file_search`, the Gradio UI, the `messages` memory loop, and the
  `MEDASSIST_SYSTEM_PROMPT` text are UNCHANGED.
- `requirements.txt`: remove `openai`, add `boto3`; keep `gradio`, `requests`, `python-dotenv`.

This delta matches Beat 4 of Concept B exactly: Beat 4 is the `bedrock_chat(messages)` build that
names `messages`, `MEDASSIST_SYSTEM_PROMPT`, `medassist_app`, `web_search`, and `file_search` by
exact name.

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. One concept group, "Why
Bedrock", presented before the notebook:

- Slide 1 (title / hook): "The Same Calls, Inside Your Own Cloud". Body: all of Module 1 sent your
  prompts to OpenAI, an outside service. Some teams are not allowed to do that. Carries the
  `why_bedrock_trust_boundary.mmd` diagram.
- Slide 2 (the problem felt): "Some Data Cannot Leave the Building". Body: healthcare and finance
  teams handle regulated data (for healthcare, PHI under HIPAA). Sending it to an outside API can
  be a non-starter on legal and compliance grounds, no matter how good the model is. Carries the
  left half of the trust-boundary diagram (data crossing OUT to OpenAI).
- Slide 3 (the concept): "Bedrock Puts the Model In Your Account". Body, stated exactly as AWS
  states it (no overclaiming): with Amazon Bedrock, prompts and completions are not stored or
  logged by Bedrock, are not used to train the base models, and are not shared with model
  providers; invocation traffic stays within the AWS network. Bedrock is HIPAA eligible and AWS
  will sign a BAA. Carries the right half of the trust-boundary diagram (data staying INSIDE the
  AWS account).
- Slide 4 (the concept, continued): "Direct, Like Module 1". Body: Module 1 called OpenAI directly,
  so we call Bedrock directly too, with the AWS SDK and no abstraction layer yet. Same spirit, new
  destination. Carries the `bedrock_call_round_trip.mmd` sequence diagram.
- Slide 5 (bridge into the build): "What Actually Changes". Body: the conversation memory is the
  same (stateless API, send the whole history each turn); only the call shape changes (content
  becomes text blocks, the system prompt moves to its own parameter, the response lives at a new
  path). Carries the `swap_the_call_layer.mmd` flowchart. Ends by pointing at the notebook: let us
  make one direct call, then swap MedAssist over.

(No medical-claim overreach: MedAssist stays informational, not diagnostic; the disclaimer in
`MEDASSIST_SYSTEM_PROMPT` is unchanged.)

## Deliverables

- **Before notebook (unsolved)**: `module_1/epilogue/before/notebooks/bedrock_same_calls.ipynb`
- **After notebook (solved)**:    `module_1/epilogue/after/notebooks/bedrock_same_calls.ipynb`
- **Before app (full copy)**:     `module_1/epilogue/before/app/`  (== video_6 after/app)
- **After app (full copy)**:      `module_1/epilogue/after/app/`
- **Before slides (HTML deck)**:  `module_1/epilogue/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Slides: Why Bedrock (presented) | 5 min | Slides (presented) |
| Section 0: Colab + AWS setup | 3 min | Code (runnable) |
| Section 1 (Concept A): one direct Bedrock call | 9 min | Problem + 2 diagrams + isolated `# None` |
| Section 2 (Concept B): swap the MedAssist call layer | 10 min | Problem + diagram + isolated `# None` + app-build `# None` |
| Wrap-up and bridge to Module 2 (LiteLLM) | 2 min | Markdown |
| **Total** | **~29 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

Notebook slug: `bedrock_same_calls`. Two concepts, each a full 4-beat arc. Concept A = "one direct
Bedrock call" (problem, two diagrams, isolated demo). Concept B = "swap the MedAssist call layer"
(problem, diagram, isolated demo, app build). Setup cells are fully runnable in both before and
after; teaching cells are a bare `# None` in before and the filled runnable code in after.

## Cell 0 - Markdown: Title and Overview

```markdown
# MedAssist Epilogue: The Same Calls on Bedrock 🩺☁️

We spent all of Module 1 talking to OpenAI. In this epilogue we make the exact same chat calls,
but against Claude running on AWS Bedrock, called directly with the AWS SDK.

Why bother? Some teams (healthcare, finance) are not allowed to send their data to an outside API.
Bedrock lets the model run inside their own AWS account, so prompts and answers stay within their
cloud boundary.

By the end you will:
- make one direct call to Claude on Bedrock with boto3 and the Converse API,
- see exactly how the Bedrock call shape differs from the OpenAI call shape,
- swap MedAssist's call layer from OpenAI to Bedrock by hand, leaving memory, web search, and
  file search untouched.

We call Bedrock directly here, with no abstraction layer, the same way Module 1 called OpenAI
directly. In Module 2 we will hide this swap behind LiteLLM so it becomes a one line change.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab + AWS)

```markdown
## Section 0: Environment setup (Colab + AWS)

Two things differ from earlier videos. First, instead of one OpenAI key we now use AWS credentials
(an access key id, a secret access key) and a region. Second, before your first call you must
enable model access for Anthropic Claude in the Bedrock console, in the same region you call from.

<!-- on camera: show the Bedrock console -> Model access -> Modify model access, enable an
Anthropic Claude model, and mention the one time use-case form. This is per region. -->
```

## Cell 2 - Code: Installs (runnable)

```python
# Bedrock is called through boto3, the AWS SDK for Python. The Converse API we use needs a recent
# botocore, which any current boto3 already includes. gradio/requests/python-dotenv carry over.
!pip install -q boto3 gradio requests python-dotenv
```

## Cell 3 - Code: Imports + Bedrock client + getpass (runnable)

```python
import getpass
import boto3
from botocore.config import Config

# AWS credentials and region. In Colab we type them with getpass so they never touch disk.
AWS_REGION = "us-east-1"  # the region where you enabled Claude model access
aws_access_key_id = getpass.getpass("AWS Access Key ID: ")
aws_secret_access_key = getpass.getpass("AWS Secret Access Key: ")

# The model id is an inference profile id (the us. prefix), required for on-demand Claude.
BEDROCK_MODEL_ID = "us.anthropic.claude-haiku-4-5-v1:0"

# bedrock-runtime is the inference client (converse / invoke_model). Adaptive retries handle
# throttling for us with exponential backoff and jitter, no custom retry code needed.
bedrock = boto3.client(
    "bedrock-runtime",
    region_name=AWS_REGION,
    aws_access_key_id=aws_access_key_id,
    aws_secret_access_key=aws_secret_access_key,
    config=Config(retries={"mode": "adaptive", "max_attempts": 10}),
)
print("Bedrock runtime client ready in", AWS_REGION)
```

## Cell 4 - Markdown: Concept A, Beat 1 - Problem (the call we already know, somewhere else)

```markdown
## Section 1: One direct call to Claude on Bedrock

In Module 1 a chat turn was one line: `client.chat.completions.create(model=..., messages=[...])`,
and the answer was at `response.choices[0].message.content`. That call left your machine and went
to OpenAI.

Now we want the same single answer, but from Claude inside an AWS account. The idea is identical
(send messages, get a reply), but the SDK, the request shape, and where the answer lives are all
different. Let us see the new shape, then make the call.

<!-- on camera: remind them of the OpenAI one-liner from video 2, then say "same idea, new
destination, slightly different shape". -->
```

## Cell 5 - Code: Concept A, Beat 1 - The OpenAI shape we are leaving (runnable reminder)

This is NOT a teaching cell; it runs, to put the old shape on screen right before the new one.

```python
# The Module 1 call shape, for contrast. (Runs only if you still have an OpenAI key handy;
# otherwise just read it.) The point is the SHAPE, so we can spot what changes on Bedrock.
openai_style_request = {
    "model": "<an OpenAI chat model>",
    "messages": [
        {"role": "system", "content": "You are a careful medical information assistant."},
        {"role": "user", "content": "In one sentence, what is a fever?"},
    ],
}
# Reply would be read at: response.choices[0].message.content
print("OpenAI shape: content is a string; system is a message in the list.")
print(openai_style_request["messages"])
```

## Cell 6 - Markdown: Concept A, Beat 2 - Diagram (trust boundary)

```markdown
Before any code, the picture that explains WHY: where does your data actually go?

<!-- DIAGRAM: why_bedrock_trust_boundary -->

[View diagram](plans/module1/video_epilogue/diagrams/why_bedrock_trust_boundary.mmd)

This shows the OpenAI call leaving your trust boundary to an outside service, versus the Bedrock
call staying inside your own AWS account, where prompts and completions are not stored, not used to
train the model, and not shared with the model provider.
```

## Cell 7 - Markdown: Concept A, Beat 2 - Diagram (the call round trip)

```markdown
And the round trip itself, so the new call shape is concrete before we type it:

<!-- DIAGRAM: bedrock_call_round_trip -->

[View diagram](plans/module1/video_epilogue/diagrams/bedrock_call_round_trip.mmd)

The request carries `modelId`, a `messages` list, a separate `system` list, and an
`inferenceConfig`. The reply comes back and the text sits at
`response["output"]["message"]["content"][0]["text"]`.
```

## Cell 8 - Markdown: Concept A, Beat 3 - Isolated demo lead-in

```markdown
Let us make exactly one call: a single user message, straight to Claude on Bedrock, and print the
reply. No app, no memory, no tools. Just the call.

<!-- on camera: type the converse call live. Point out content is a LIST of blocks, and the reply
path is output.message.content[0].text, not choices[0].message.content. -->
```

## Cell 9 - Code: Concept A, Beat 3 - Isolated demo (TEACHING, bare # None)

before/notebooks (unsolved):

```python
# None
```

after/notebooks (solved, runnable):

```python
# One direct Bedrock call: one user message in, one reply out.
response = bedrock.converse(
    modelId=BEDROCK_MODEL_ID,
    messages=[{"role": "user", "content": [{"text": "In one sentence, what is a fever?"}]}],
    system=[{"text": "You are a careful medical information assistant."}],
    inferenceConfig={"maxTokens": 512, "temperature": 0.3},
)
reply = response["output"]["message"]["content"][0]["text"]
print(reply)
print("stop reason:", response["stopReason"])  # 'max_tokens' here would mean truncated output
```

## Cell 10 - Markdown: Concept A wrap (name the three differences)

```markdown
That one call already shows the three differences from the OpenAI shape we must translate by hand:

1. `content` is a list of blocks `[{"text": ...}]`, not a plain string.
2. the system prompt is its own `system=[...]` parameter, not a `{"role": "system"}` message
   inside the list.
3. the reply is at `output.message.content[0].text`, not `choices[0].message.content`.

Hold onto those three. They are the whole job when we swap MedAssist over next.
```

## Cell 11 - Markdown: Concept B, Beat 1 - Problem (our app speaks OpenAI, not Bedrock)

```markdown
## Section 2: Swap MedAssist's call layer to Bedrock

MedAssist already works. Its `messages` list grows each turn (memory), `MEDASSIST_SYSTEM_PROMPT`
sets the persona, and `web_search` and `file_search` are there. But its one call into the model is
`client.chat.completions.create(...)`, which speaks OpenAI's shape. Bedrock wants the other shape.

The good news: only that one call has to change. The memory loop is the same, because Bedrock's API
is just as stateless as OpenAI's: we keep sending the whole history each turn. The tools do not
touch the model at all, so they are untouched. We are swapping one box.

<!-- on camera: open the app's chat function, point at the single create() call, and say "this one
line, and only this one line, is what changes". -->
```

## Cell 12 - Markdown: Concept B, Beat 2 - Diagram (swap the call layer)

```markdown
The picture of what changes and what does not:

<!-- DIAGRAM: swap_the_call_layer -->

[View diagram](plans/module1/video_epilogue/diagrams/swap_the_call_layer.mmd)

Everything stays except the call node: the Gradio UI, the `messages` memory,
`MEDASSIST_SYSTEM_PROMPT`, `web_search`, and `file_search` are all unchanged. Only the OpenAI call
becomes a Bedrock `converse` call.
```

## Cell 13 - Markdown: Concept B, Beat 3 - Isolated demo lead-in (the by-hand adapter)

```markdown
The one fiddly part is reshaping an OpenAI-style message list into Bedrock's shape. Our app keeps a
list like `[{"role": "system", ...}, {"role": "user", "content": "..."}, ...]`. Bedrock wants the
system text pulled OUT into its own parameter, and every other turn's `content` wrapped as a list
of text blocks. Let us write that little converter in isolation first, on a tiny fake list, so the
reshape is obvious before we wire it into the app.

<!-- on camera: build the converter on a 3 message toy list. Show the printed system text and the
reshaped messages side by side with the input. -->
```

## Cell 14 - Code: Concept B, Beat 3 - Isolated demo (TEACHING, bare # None)

before/notebooks (unsolved):

```python
# None
```

after/notebooks (solved, runnable):

```python
# Isolated: convert an OpenAI-style messages list into Bedrock's (system, messages) shape.
demo_messages = [
    {"role": "system", "content": "You are a careful medical information assistant."},
    {"role": "user", "content": "What is a fever?"},
    {"role": "assistant", "content": "A fever is a temporary rise in body temperature."},
    {"role": "user", "content": "Is 37.5 C a fever?"},
]

def to_bedrock(messages):
    system_text = ""
    converted = []
    for m in messages:
        if m["role"] == "system":
            system_text = m["content"]            # pull the system prompt OUT of the list
        else:
            converted.append({                     # wrap each turn's content as a text block
                "role": m["role"],
                "content": [{"text": m["content"]}],
            })
    system = [{"text": system_text}] if system_text else []
    return system, converted

demo_system, demo_converted = to_bedrock(demo_messages)
print("system ->", demo_system)
print("messages ->", demo_converted)
```

## Cell 15 - Markdown: Concept B, Beat 4 - App build lead-in (now into MedAssist)

```markdown
Now we add this to MedAssist. We build `bedrock_chat(messages)` that uses our converter on the
app's real `messages` list and the real `MEDASSIST_SYSTEM_PROMPT`, calls Bedrock, and returns the
reply text. This is the function the Gradio handler will call instead of the old OpenAI `chat`.
`web_search`, `file_search`, and the `messages` memory stay exactly as they are.

<!-- on camera: stress that messages, MEDASSIST_SYSTEM_PROMPT, web_search and file_search are the
SAME objects from video 6; only the call function is new. -->
```

## Cell 16 - Code: Concept B, Beat 4 - App build (TEACHING, bare # None)

before/notebooks (unsolved):

```python
# None
```

after/notebooks (solved, runnable):

```python
# The MedAssist call layer, now on Bedrock. Reuses the app's messages list + MEDASSIST_SYSTEM_PROMPT.
def bedrock_chat(messages):
    system, converted = to_bedrock(messages)  # the converter from the isolated demo
    response = bedrock.converse(
        modelId=BEDROCK_MODEL_ID,
        messages=converted,
        system=system,
        inferenceConfig={"maxTokens": 1024, "temperature": 0.3},
    )
    return response["output"]["message"]["content"][0]["text"]

# Same memory mechanic as before: the running messages list IS the conversation state.
messages = [
    {"role": "system", "content": MEDASSIST_SYSTEM_PROMPT},
    {"role": "user", "content": "What should I know about managing a mild fever at home?"},
]
answer = bedrock_chat(messages)
messages.append({"role": "assistant", "content": answer})  # append the reply, exactly as before
print(answer)
```

## Cell 17 - Markdown: Concept B, Beat 4 continued - wire it into the Gradio handler

```markdown
Last step: point the Gradio handler at `bedrock_chat`. In the app this is a one line change inside
the same handler the UI already calls, where `web_search` and `file_search` still live untouched.
The browser chat behaves exactly the same; every answer now comes from Claude on Bedrock.

<!-- on camera: change the handler's call from the old chat() to bedrock_chat(), relaunch the same
Gradio window, ask a question, and show the same UI now backed by Bedrock. -->
```

## Cell 18 - Code: Concept B, Beat 4 continued - Gradio handler (TEACHING, bare # None)

before/notebooks (unsolved):

```python
# None
```

after/notebooks (solved, runnable):

```python
import gradio as gr

# The SAME handler shape from video 6. Only the model call inside it changed to bedrock_chat.
# web_search and file_search remain available exactly as before (not shown here, unchanged).
def respond(user_message, history):
    messages = [{"role": "system", "content": MEDASSIST_SYSTEM_PROMPT}]
    for turn in history:
        messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({"role": "user", "content": user_message})
    return bedrock_chat(messages)  # was the OpenAI chat() call; now Bedrock

medassist_app = gr.ChatInterface(fn=respond, type="messages", title="MedAssist")
medassist_app.launch()
```

## Cell 19 - Markdown: Wrap-up and bridge to Module 2

```markdown
## What we built, and where it goes next

MedAssist now runs the same conversation, with the same memory and the same web and file search,
but every model answer comes from Claude inside an AWS account instead of OpenAI. The data stays in
the cloud boundary the team controls.

Notice what that cost us: we rewrote the call by hand. We reshaped `content` into text blocks,
moved the system prompt to its own parameter, and changed the response path. That is fine for one
swap, but it is exactly the kind of provider specific glue we do not want scattered through a real
app.

In Module 2 we route the model call through LiteLLM. Then switching from OpenAI to Claude on
Bedrock becomes a one line model string change (`bedrock/anthropic.claude...`), with the
OpenAI-style messages we already know, and none of the by-hand reshaping we just did. This epilogue
is the pain that makes that one line feel like a gift.

Take-home notes for a real Bedrock chatbot:
- Set `maxTokens` generously and check `stopReason`; `max_tokens` means the answer was cut off.
- Let boto3 handle throttling with adaptive retries; do not retry `ValidationException` or
  `AccessDeniedException` (those are your config, not transient).
- Model access is per region; enable Claude in the Bedrock console in the region you call from.
- Use an inference profile id (the `us.` prefix) for on-demand Claude, not the bare model id.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (Cell 0)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
      (`medassist_app`, `messages`, `MEDASSIST_SYSTEM_PROMPT`, `web_search`, `file_search`,
      `bedrock_chat`)
- [ ] Colab setup: install (Cell 2) + imports + Bedrock client + getpass (Cell 3), all runnable
- [ ] Concept A has all 4 beats (problem Cell 4 with runnable OpenAI-contrast Cell 5, diagrams
      Cells 6-7, isolated `# None` Cell 9; Beat 4 for A is realized by Concept B's app build,
      noted in Cell 10)
- [ ] Concept B has all 4 beats (problem Cell 11, diagram Cell 12, isolated `# None` Cell 14,
      app-build `# None` Cells 16 and 18)
- [ ] Every concept has at least one diagram placeholder (3 diagrams indexed and referenced)
- [ ] Every teaching code cell is a bare `# None` in before (Cells 9, 14, 16, 18)
- [ ] Beat 3 cells are isolated demos; Beat 4 cells advance MedAssist
- [ ] Beat 4 references prior app artifacts by exact name (`messages`, `MEDASSIST_SYSTEM_PROMPT`,
      `medassist_app`, and leaves `web_search`/`file_search` untouched)
- [ ] app_artifact_in = [medassist_app, web_search, file_search]; app_artifact_out = same app on
      Bedrock (`bedrock` client + `bedrock_chat`)
- [ ] before/app == video_6 after/app recorded (Context + App Delta)
- [ ] Slides outline present (5 slides, "Why Bedrock")
- [ ] Dataset unchanged; `file_search` still reads `assets/medical_files/`
- [ ] Library versions: boto3 current stable (converse needs botocore >= 1.34.116), verified
- [ ] Recording timing reasonable (~29 min)
- [ ] Bridges to Module 2 LiteLLM in wrap-up (Cell 19)

# RESEARCH VALIDATED (June 2026)

1. https://docs.aws.amazon.com/bedrock/latest/userguide/conversation-inference.html - the Converse
   request uses `messages` (role + content list of blocks), a separate `system` list of text
   blocks, and `inferenceConfig`; the reply is at `output.message.content[0].text`, with
   `stopReason`, `usage`, and `metrics` in the normalized envelope.
2. https://docs.aws.amazon.com/bedrock/latest/userguide/getting-started-api-ex-python.html - the
   `bedrock` client is the management/control plane (e.g. `list_foundation_models`); the
   `bedrock-runtime` client is inference (`converse`, `invoke_model`). AWS recommends `Converse`
   over `InvokeModel` because it unifies the request across models.
3. https://boto3.amazonaws.com/v1/documentation/api/latest/reference/services/bedrock-runtime/client/converse.html
   - the Converse API was introduced in botocore v1.34.116; any current boto3 includes it. Multi
   turn means appending the response output message back into the messages list and resending.
4. https://repost.aws/questions/QUEU82wbYVQk2oU4eNwyiong/bedrock-api-invocation-error-on-demand-throughput-isn-s-supported
   - on-demand Claude requires an inference profile id; use the `us.`/`eu.`/`apac.` regional prefix
   (e.g. `us.anthropic.claude-haiku-4-5-v1:0`) or you hit a ValidationException about on-demand
   throughput. IAM needs `bedrock:InvokeModel` on the inference-profile ARN for cross-region.
5. https://aws.amazon.com/bedrock/anthropic/ - as of 2026 Claude Haiku 4.5 and newer Claude models
   are available on Bedrock; model ids use the `anthropic.` prefix with `us.`/`eu.`/`global.`
   inference-profile variants.
6. https://www.repost.aws/knowledge-center/bedrock-retry-exponential-backoff-api - retryable errors
   are ThrottlingException, ModelTimeoutException, ServiceUnavailableException,
   InternalServerException; do NOT retry ValidationException or AccessDeniedException. Use
   `Config(retries={'max_attempts': 10, 'mode': 'adaptive'})` for built-in backoff with jitter.
7. https://docs.aws.amazon.com/bedrock/latest/userguide/model-access.html - Claude model access is
   requested per region in the Bedrock console (Model access -> Modify), and Anthropic models need
   a one-time use-case form before first use.
8. https://docs.aws.amazon.com/bedrock/latest/userguide/getting-started-api-ex-python.html - the
   Colab credential pattern: `boto3.client("bedrock-runtime", region_name=..., aws_access_key_id=...,
   aws_secret_access_key=...)`; `getpass.getpass()` keeps secrets off disk in a notebook.
9. https://www.improving.com/thoughts/switch-from-openai-to-amazon-bedrock/ - switching OpenAI to
   Bedrock is "arguably the most complex portion" needing a one-to-one mapping of interfaces: system
   prompt becomes its own parameter, inference params move into `inferenceConfig`, and the response
   path changes. This validates the by-hand felt-pain that motivates LiteLLM.
10. https://aws.amazon.com/bedrock/amazon-models/privacy/ - Bedrock does not store or log prompts
    and completions, does not use them to train base models, and does not share them with model
    providers; invocation stays within the AWS network. Bedrock is HIPAA eligible and AWS will sign
    a BAA. This is the accurate basis for the "Why Bedrock" slides without overclaiming.
11. https://docs.litellm.ai/docs/providers/bedrock - LiteLLM supports Bedrock via a `bedrock/`
    model prefix with OpenAI-style messages, so the Module 2 bridge (one line swap) is real.
12. https://docs.aws.amazon.com/bedrock/latest/userguide/security-privacy-responsible-ai.html (via
    https://aws.amazon.com/bedrock/security-compliance/) - Bedrock is in scope for ISO, SOC, CSA
    STAR, HIPAA eligible, GDPR; encryption in transit and at rest, KMS, PrivateLink/VPC.
