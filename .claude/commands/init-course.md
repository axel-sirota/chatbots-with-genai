---
description: Initialize plans/CORE_TECHNOLOGIES_AND_DECISIONS.md by asking questions one at a time about the course
---

Initialize the course manifest: $ARGUMENTS

This command creates `plans/CORE_TECHNOLOGIES_AND_DECISIONS.md` - the single source of truth
that every other command reads before doing any work. Run this once at the start, or when course
details change.

This is a Dometrain course RECORDED on camera: the instructor reads the notebooks and fills the
`# None` teaching cells live in Colab. The project built across the course is a medical-knowledge
chatbot. Structure: module -> many topics -> each topic has its own research + build.

---

## Guard

If `plans/CORE_TECHNOLOGIES_AND_DECISIONS.md` already exists, read it first and show the user
the current contents, then ask: "Do you want to update specific sections, or start fresh?"
If updating: only re-ask questions for sections the user wants to change.
If starting fresh: proceed with the full interview below.

---

## Process: One Question at a Time

Ask each question individually. Wait for the answer before asking the next one.
Do NOT dump all questions at once.
After each answer, confirm you understood it before moving on.

Keep a running draft in memory as answers come in.
After the final question, show the complete draft and ask for approval before writing the file.

---

## Questions (ask in this order)

**Block 1 - The Audience**

Q1: "Who is the audience? (e.g. ML engineers, software devs moving into GenAI, data scientists - and roughly what seniority.)"

Q2: "How comfortable are they with Python and PyTorch? Have they used an LLM API or built a chatbot before?"

Q3: "Any common misconceptions or pain points in this audience I should design the explanations around?"

**Block 2 - The Course Arc (the medical chatbot)**

Q4: "The project is a medical-knowledge chatbot built cumulatively. What is its concrete scope? (e.g. answers patient FAQs from a medical corpus, triage assistant, clinician lookup tool.)"

Q5: "What is the medical dataset / knowledge base we carry through the course? (a Hugging Face dataset id, a public medical corpus, PubMed abstracts, etc.) Is licensing/PHI a concern?"

Q6: "What is the module -> topic breakdown? Roughly how many modules, and which topics per module? (This drives /workflow-plan per module.)"

Q7: "What is the chatbot-artifact continuity chain - what core objects (the chatbot, an index, a fine-tuned adapter) get built early and extended in later topics' Beat 4?"

**Block 3 - The Stack and Environment**

Q8: "Confirm the environment: Google Colab for all topics until the deploy chapters, which use AWS Bedrock. Any deviation?"

Q9: "Confirm the LLM is OpenAI. Which model id should be the default? (left as a placeholder if you want to decide later.)"

Q10: "Confirm the library stack: Hugging Face transformers + datasets, PyTorch, pandas, PEFT (fine-tuning), LangGraph (agent), FAISS (knowledge base), Bedrock (deploy). Anything to add or drop?"

Q11: "How are API keys handled in Colab? (default: getpass for the OpenAI key.) Any org constraints?"

**Block 4 - The Delivery**

Q12: "Confirm the recording model: every teaching code cell is a bare `# None` the instructor fills live; the solution notebook is the filled on-camera reference, cell-for-cell identical. Any change to that?"

Q13: "Roughly how long is each recorded topic? Are diagrams rendered to images for the recording, or shown as Mermaid source?"

**Block 5 - Tone and Constraints**

Q14: "Any medical-domain constraints? (clinical-accuracy disclaimers, 'not medical advice' framing, terminology to use or avoid, examples that would be inappropriate.)"

Q15: "Anything else about how you want to teach this - pacing, what makes a good recorded topic vs a bad one?"

---

## After All Answers: Write the File

Show the complete draft in chat and ask for approval.

Once approved, write `plans/CORE_TECHNOLOGIES_AND_DECISIONS.md` with this structure:

```markdown
# Course Manifest: Chatbots with GenAI (medical-knowledge chatbot)
# Dometrain - recorded notebook course
# Last updated: <YYYY-MM-DD>
#
# This file is read by every command before any work begins.
# Update it by running /init-course.

---

## The Audience

- **Who**: <answer>
- **Python / PyTorch level**: <answer>
- **LLM / chatbot experience**: <answer>
- **Known pain points / misconceptions**: <answer>

## The Course Arc (the medical chatbot)

- **Chatbot scope**: <answer>
- **Medical dataset / knowledge base**: <answer>
- **Module -> topic breakdown**: <answer>
- **Chatbot-artifact continuity chain**: <which core objects are built early and extended in later Beat 4s>

## The Stack and Environment

- **Environment**: Google Colab (deploy chapters use AWS Bedrock)
- **LLM**: OpenAI - default model id: <answer or TODO>
- **Libraries**: Hugging Face transformers + datasets, PyTorch, pandas, PEFT, LangGraph, FAISS (Bedrock in deploy topics)
- **API keys**: getpass for the OpenAI key in Colab <plus any org constraint>

## Delivery (recorded course)

- **Recording model**: instructor reads the notebook, fills `# None` cells live in Colab; solution is the filled on-camera reference, cell-for-cell identical to the exercise
- **Time per recorded topic**: <answer>
- **Diagrams**: <rendered to images / Mermaid source> - diagrams are the primary teaching device

## Constraints and Tone

- **Medical-domain constraints**: <answer - disclaimers, "not medical advice", terminology>
- **Teaching philosophy notes**: <answer>

## Key Decisions (locked)

- Environment: Google Colab (Bedrock only in deploy topics)
- LLM: OpenAI (model id per this manifest)
- Stack: Hugging Face transformers + datasets, PyTorch, pandas, PEFT, LangGraph, FAISS, Bedrock (deploy)
- Project: medical-knowledge chatbot, built cumulatively across topics
- Credentials: getpass for the OpenAI key
- Methodology: 4-beat arc per concept (problem, diagram, isolated-demo # None, chatbot # None); diagrams are the primary teaching device; every teaching code cell is a bare # None; exercise and solution are cell-for-cell identical; Beat 4 references the prior topic's chatbot artifact by exact name
- numpy: pin only if research confirms the Colab torch/HF stack needs it (advisory, not a blind gate)
- No em dashes, no en dashes, no bare --- separators in notebook cells
- Emojis and first-person voice are encouraged
```

---

## Confirm

After writing, say:

> `plans/CORE_TECHNOLOGIES_AND_DECISIONS.md` written.
>
> Every command will now read this file before starting work. Run `/start-session` to see progress,
> `/run-research-topic 1` to begin a single topic, or `/workflow-plan <module>` to plan a whole module.

---

## Notebook Edit Protocol (awareness)

If this skill ends up editing notebook cells (not just reading them), follow
the canonical procedure in `~/.claude/NOTEBOOK_EDIT_PROTOCOL.md`: normalize
cell ids, size-gate the mechanism, locate cells by id + content, read back and
assert after every edit, and run the structural + static code gates. Blind
bulk index-based rewrites are forbidden.
