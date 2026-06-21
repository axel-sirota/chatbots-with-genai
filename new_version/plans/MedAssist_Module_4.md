# MedAssist Course

## Module 4: Integrate Everything into One MedAssist Agent

Goal of the module: all the parts now exist, but as separate experiments and notebooks. Here we fold them into one coherent MedAssist agent and solve the problems that only appear once everything runs together: tool selection across many tools, a single system prompt, choosing the right retrieval source, grounding and citations, memory that respects PII, guardrails and tracing over the whole flow, and an end to end cost and latency budget. We finish by running the complete agent on the full probe set in the Gradio UI, paying off the demo from Video 1 of the course.

---

### Video 1 - Slide: From Parts to a System

**Topic to introduce:** Across the last modules we built tools, two RAG paths, fine-tuned specialists, memory, guardrails, and tracing, but each one in isolation. This slide frames the integration problem: the hard part is no longer any single piece, it is making them cooperate without stepping on each other, and doing it in one codebase rather than a pile of notebooks.

---

### Video 2: One Project, One Agent

**Description:** We consolidate the scattered scripts and notebooks into a single project with one clear agent entry point, so there is one place where tools, memory, and guardrails are wired together. Nothing new behaves yet, we are giving the system a backbone to grow on.

**Explained with:** a Mermaid diagram of the project structure and how the earlier modules now plug into one agent, plus a before and after of the file layout.

**Before:** capabilities spread across separate scripts and notebooks.

**After:** one project with a single agent entry point that the rest of the module builds on.

**Learning objective towards:** consolidate the earlier work into one coherent agent project.

---

### Video 3: Register All the Tools on One Agent

**Description:** We attach every capability to that one agent, web search, local RAG, remote RAG, the summarizer and classifier specialists, and the small utility tools. The agent can now reach everything, which immediately surfaces the next problem, choosing correctly among them.

**Explained with:** a Mermaid diagram of the full tool set hanging off the agent, plus a markdown list of each tool and what it is for.

**Before:** tools and specialists that lived in separate experiments.

**After:** a single agent that holds every tool and specialist at once.

**Learning objective towards:** register the full set of tools and specialists on one agent.

---

### Video 4: Fixing Tool Selection with Better Descriptions

**Description:** With many tools the agent sometimes reaches for the wrong one, searching the web when it should retrieve, or skipping a specialist it should use. We tighten each tool's name, description, and arguments until selection becomes reliable, since the description is what the model actually reads.

**Explained with:** screenshots of good and bad tool selection before and after, plus a markdown before and after of a tool description.

**Before:** an agent that picks the wrong tool when several are available.

**After:** an agent that selects the right tool reliably.

**Learning objective towards:** write tool descriptions that make selection reliable.

---

### Video 5: One Coherent System Prompt

**Description:** Each earlier module added its own fragment of instruction, so we now write a single system prompt that states the MedAssist persona, its informational scope, how and when to use each tool, and its refusal rules. One coherent brief replaces the scattered pieces.

**Explained with:** a markdown before and after showing the fragments merged into one structured prompt, with a diagram of its sections.

**Before:** behavior steered by scattered instruction fragments from earlier modules.

**After:** one coherent system prompt that defines persona, scope, tool policy, and refusals.

**Learning objective towards:** write a single system prompt that unifies the agent's behavior.

---

### Video 6: A Grounding First, Cited Answer Policy

**Description:** With both web search and retrieval available, we set the policy that medical questions are grounded in retrieval first, fall back to web search only when needed, and always cite where the answer came from. This stops the agent from answering off the top of its head when it should be pulling from the corpus.

**Explained with:** a Mermaid decision diagram of the retrieve first, then web, then refuse flow, plus screenshots of a cited answer.

**Before:** an agent that chooses sources ad hoc and may answer ungrounded.

**After:** an agent that retrieves first, cites sources, and uses web search only as a fallback.

**Learning objective towards:** encode a grounding and citation policy across the agent's sources.

---

### Video 7: Routing Retrieval, Local, Remote, or Web

**Description:** Grounding first is not enough when there are three sources, so we teach the agent which to use: the local index for private attached files, the remote store for the public corpus, and the web for anything current. The classifier from Module 5 helps tag the question so the routing is informed.

**Explained with:** a Mermaid diagram of the routing decision across local, remote, and web, plus screenshots of different questions taking different paths.

**Before:** an agent that grounds first but does not distinguish among its retrieval sources.

**After:** an agent that routes each question to the most appropriate source.

**Learning objective towards:** route retrieval across local, remote, and web by the question.

---

### Video 8: Memory, RAG, and PII Working Together

**Description:** With memory and retrieval in the same agent we decide what is safe to remember, so mem0 keeps useful preferences and context but does not silently store sensitive medical details pulled from private files. This keeps the local versus PII line from Module 3 intact at the memory layer too.

**Explained with:** a Mermaid diagram of what flows into memory versus what stays in the retrieval layer, plus screenshots of the agent recalling context without holding PII.

**Before:** memory and retrieval that were built and tested separately.

**After:** an agent that remembers context while keeping sensitive data out of memory.

**Learning objective towards:** combine mem0 memory with RAG while respecting the PII boundary.

---

### Video 9: Guardrails Across the Whole Flow

**Description:** Now that every path is live, we make the guardrails wrap the integrated agent on the way in and the way out, regardless of which tools or specialists fire in between. The refuse to diagnose and jailbreak protections from Module 2 now cover the whole system, not one path.

**Explained with:** a Mermaid diagram of guardrails wrapping the full agent, plus screenshots of the diagnostic and jailbreak probes being refused end to end.

**Before:** guardrails that were applied to pieces in isolation.

**After:** guardrails that cover every path through the integrated agent.

**Learning objective towards:** apply guardrails across the complete agent flow.

---

### Video 10: One End to End Trace, Observability

**Description:** A request now touches routing, retrieval, specialists, memory, and the model, so we make tracing capture all of it in a single trace. One run becomes one readable story of what happened and what it cost.

**Explained with:** screenshots of a single trace spanning routing, retrieval, specialists, and the model, plus a Mermaid diagram of where the tracing hooks sit.

**Before:** tracing that covered individual pieces only.

**After:** one end to end trace covering the whole integrated request.

**Learning objective towards:** trace a full request across every component in one view.

---

### Video 11: A Cost and Latency Budget for the Whole Agent

**Description:** The integrated agent can make many calls per question, across the model, retrieval, and the specialists, so we measure end to end cost and latency and set budgets and caps. This keeps the finished system affordable and responsive rather than quietly expensive.

**Explained with:** a markdown breakdown of where time and tokens go in a typical request, plus a Mermaid view of where caps and caching apply.

**Before:** an integrated agent with no view of its end to end cost or latency.

**After:** an agent with measured budgets and caps across the whole flow.

**Learning objective towards:** measure and cap the agent's end to end cost and latency.

---

### Video 12: The Finished MedAssist in Gradio, Scored

**Description:** We run the fully integrated MedAssist in the Gradio UI and put it through the entire probe set next to the Module 1 baseline, closing the loop on the demo from the very first video of the course. This is the working product the course promised, ready for the deployment modules.

**Explained with:** a side by side markdown scoreboard across every probe, from the Module 1 baseline to the finished agent, plus screenshots of the final app.

**Before:** an integrated agent validated only piece by piece.

**After:** the complete MedAssist answering the full probe set in the Gradio UI.

**Learning objective towards:** run and score the complete MedAssist end to end.

---

## Module 4 Epilogue: The Whole MedAssist on Bedrock

Goal of the epilogue: pull the per-module Bedrock pieces together, the model in Module 2, the Knowledge Base in Module 3, the imported specialist in Module 5, into one agent that runs entirely inside your AWS account, which is the configuration a regulated deployment would actually use.

### Video E1 - Slide: The Fully Managed MedAssist

**Topic to introduce:** Each module showed one part of the Bedrock story. This slide puts them together: a single MedAssist where the model, retrieval, and specialists all run inside your AWS account, with nothing leaving that boundary.

### Video E2: Point Model and Retrieval at Bedrock

**Description:** We switch the model through LiteLLM to Claude on Bedrock and point retrieval at the Bedrock Knowledge Base, so the integrated agent runs without data leaving the account. The graph, tools, and policies stay unchanged.

**Explained with:** a Mermaid diagram of the full agent with model and retrieval inside the AWS boundary, plus a before and after of the configuration.

**Before:** an integrated agent split across OpenAI and local or third party retrieval.

**After:** the integrated agent running its model and retrieval inside your AWS account.

**Learning objective towards:** move the integrated agent's model and retrieval onto Bedrock.

### Video E3: Validate Parity and Watch Cost Inside AWS

**Description:** We re-run the full probe set on the Bedrock based agent to confirm it matches the OpenAI build, and check cost and latency from inside AWS so the managed version is as accountable as the local one. This is the in-account MedAssist proven, not just wired.

**Explained with:** a side by side markdown scoreboard of the OpenAI and Bedrock runs, plus screenshots of cost and latency from AWS.

**Before:** a Bedrock agent that is wired but unproven.

**After:** a Bedrock agent confirmed to match the original and observed for cost.

**Learning objective towards:** validate the Bedrock agent against the baseline and monitor its cost.
