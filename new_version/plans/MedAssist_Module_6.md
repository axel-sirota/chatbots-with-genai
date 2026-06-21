# MedAssist Course

## Module 6: Decouple into Two Agents, a Chatbot and a Researcher

Goal of the module: until now MedAssist is one agent doing everything, including deep multi step research inline, which is slow, clutters its own context, and is hard to control. We split off a dedicated researcher agent that the conversational chatbot calls only when a topic actually needs digging, define a clean handoff between the two, and handle the cost and failure modes a second agent introduces. The guiding rule is that you reach for a second agent only when one visibly struggles. Everything keeps running in the Gradio UI.

---

### Video 1 - Slide: When One Agent Is Not Enough

**Topic to introduce:** A single agent is the right default, but some questions need many research steps that bloat its context and slow every later turn. This slide introduces the supervisor and sub-agent pattern, a conversational agent that hands deep work to a specialist agent, and the caution that comes with it: a second agent adds coordination and cost, so you split only when the single agent clearly cannot keep up.

---

### Video 2: Watch the Single Agent Struggle on Deep Research

**Description:** We give the current agent a genuinely research heavy question and watch it run many web searches and retrievals inline, growing slow and unfocused as its context fills with raw results. Seeing it strain is what motivates the split.

**Explained with:** screenshots of a long, cluttered single agent run with its step count and latency, plus a diagram of the context filling with intermediate results.

**Before:** one agent that does deep research inline during the conversation.

**After:** a clear case for moving research into its own agent.

**Learning objective towards:** recognize when a task should move out of the main agent.

---

### Video 3: Design the Two-Agent Split

**Description:** We design the split before coding: a conversational chatbot that talks to the user and a researcher that digs when asked, with a clear contract for what the chatbot passes in and what the researcher returns. Drawing the boundary first keeps the handoff clean.

**Explained with:** a Mermaid diagram of the chatbot and researcher with the handoff between them, plus a markdown sketch of the request and response contract.

**Before:** one agent with no internal boundaries.

**After:** a clear design for two agents and the contract between them.

**Learning objective towards:** design a chatbot and researcher split with a defined handoff.

---

### Video 4: Build the Researcher Agent in Isolation (isolated demo)

**Description:** We build the researcher as its own agent with web search and remote RAG, able to run several research steps and return a synthesized, cited brief, then run it directly on a hard question. This is the isolated demo, the researcher proven before the chatbot ever calls it.

**Explained with:** a Mermaid diagram of the researcher's own loop and tools, plus a markdown example of the cited brief it returns.

**Before:** research logic tangled inside the single conversational agent.

**After:** a standalone researcher agent that returns a cited brief on its own.

**Learning objective towards:** build a researcher agent that runs multi step research in isolation.

---

### Video 5: Give the Chatbot a Delegate to Researcher Tool (real demo)

**Description:** We expose the researcher to the chatbot as a single tool, so the conversational agent stays light and calls the researcher only when a topic needs digging, then folds the returned brief into its reply. This is the real demo, the two agents working together inside MedAssist in Gradio.

**Explained with:** a Mermaid diagram of the chatbot calling the researcher as a tool and weaving the brief back into the conversation, plus screenshots in Gradio.

**Before:** a standalone researcher not yet connected to the chat.

**After:** a chatbot that delegates deep questions to the researcher and answers from its brief.

**Learning objective towards:** wire the researcher in as a tool the chatbot delegates to.

---

### Video 6: Deciding When to Delegate to the Researcher

**Description:** Delegating everything is as wrong as delegating nothing, so we set the policy that quick, well known questions are answered directly while genuinely open ended ones go to the researcher. We tune the trigger until the split feels natural and does not add latency to simple chats.

**Explained with:** a Mermaid decision diagram of direct answer versus delegate, plus screenshots of simple and deep questions taking different paths.

**Before:** a chatbot that either never delegates or delegates too eagerly.

**After:** a chatbot that delegates only when the question warrants it.

**Learning objective towards:** define a policy for when the chatbot calls the researcher.

---

### Video 7: Passing Context and Returning a Structured Brief

**Description:** Loose prose handoffs cause the two agents to misunderstand each other, so we make the chatbot pass a structured request and the researcher return a structured, cited brief that the chatbot can use without guessing. A typed contract is what keeps a multi agent system reliable.

**Explained with:** a markdown view of the typed request and the structured brief, plus a Mermaid diagram of the contract between the agents.

**Before:** an informal, error prone handoff between the agents.

**After:** a typed request and a structured, cited brief that travel cleanly between them.

**Learning objective towards:** define typed handoffs so the two agents exchange structured data.

---

### Video 8: Errors, Timeouts, and Cost Across Two Agents

**Description:** The researcher can be slow, expensive, or fail outright, and the chatbot must not hang or break when it does. We add a timeout, a research budget, and a fallback so the chatbot degrades to its own best answer rather than stalling, keeping the second agent from becoming a liability.

**Explained with:** a Mermaid diagram of the timeout and fallback paths, plus a screenshot of the chatbot recovering when the researcher fails.

**Before:** a chatbot exposed to the researcher's failures and cost.

**After:** a chatbot that times out, budgets, and falls back gracefully.

**Learning objective towards:** add timeouts, a budget, and a fallback around the researcher call.

---

### Video 9: Observability Across Two Agents

**Description:** A request now spans two agents, so we make tracing follow it from the chatbot into the researcher and its sub steps, all in one trace. Without that you cannot tell which agent caused a slow or wrong answer.

**Explained with:** screenshots of a single trace that nests the researcher's steps under the chatbot's call, plus a Mermaid diagram of where the trace spans both agents.

**Before:** separate, disconnected traces for each agent.

**After:** one trace that follows a request across both agents.

**Learning objective towards:** trace a request across the chatbot and the researcher in one view.

---

### Video 10: Run the Two-Agent MedAssist in Gradio, Scored

**Description:** We run the chatbot and researcher together in the Gradio UI and re-run the research heavy probes next to the single agent baseline from Module 4, so the gain on deep questions is visible. We confirm simple questions stay just as fast.

**Explained with:** a side by side markdown scoreboard of the single agent versus the two agent setup on deep and simple probes, plus screenshots in Gradio.

**Before:** the single integrated agent from Module 4.

**After:** a two agent MedAssist that is stronger on research without slowing simple chats.

**Learning objective towards:** run and score the two agent system end to end.

---

## Module 6 Epilogue: Both Agents on Bedrock

Goal of the epilogue: run both the chatbot and the researcher inside your AWS account. Because each agent's model already sits behind LiteLLM, pointing both at Claude on Bedrock and the researcher's retrieval at the Knowledge Base keeps the whole exchange in-account.

### Video E1 - Slide: Two Agents, One Account

**Topic to introduce:** A two agent system doubles the model traffic, which matters when data cannot leave your account. This slide sets up running both agents on Bedrock so the conversation, the research, and the handoff between them all stay inside the AWS boundary.

### Video E2: Point Both Agents at Claude on Bedrock

**Description:** We switch both the chatbot and the researcher to Claude on Bedrock through LiteLLM and point the researcher's retrieval at the Bedrock Knowledge Base. Both agents and their handoff now run without data leaving the account.

**Explained with:** a Mermaid diagram of both agents and their retrieval inside the AWS boundary, plus a before and after of the configuration.

**Before:** two agents calling OpenAI and third party retrieval.

**After:** both agents running on Bedrock with retrieval on the Knowledge Base.

**Learning objective towards:** move both agents and the researcher's retrieval onto Bedrock.

### Video E3: Keep the Cross-Agent Traffic Inside the Account

**Description:** We set credentials and region for both agents and confirm that the handoff, the research, and every model call stay in-account, then look at the cost of running two agents this way. The result is a compliant two agent system with its bill in view.

**Explained with:** a Mermaid diagram of the trust boundary around both agents and the handoff, plus screenshots of the combined cost.

**Before:** a two agent setup whose traffic could leave the account.

**After:** a two agent setup whose every call and handoff stays inside AWS.

**Learning objective towards:** keep cross agent traffic in-account and account for its cost.
