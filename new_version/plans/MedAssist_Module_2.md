# MedAssist Course

## Module 2: From a Pure Python Loop to a Production-Standard Agent

Goal of the module: turn the simple chatbot into a real agent, one felt problem at a time. We build the loop by hand, hit its limits, add tools, feel the clunkiness, bring in LangGraph and LiteLLM, add real memory with mem0, then harden it with guardrails, error handling, and observability so it is something you could actually run in production. Everything continues to run in the Gradio UI from Module 1.

---

### Video 1 - Slide: What Makes Something an Agent

**Topic to introduce:** A chatbot answers one turn and stops. An agent is the same model placed inside a loop, free to decide it needs to act, look at the result, and keep going until the task is done. This slide sets up the whole module: we will build that loop by hand first, give it tools, then make it clean and production ready.

---

### Video 2: Build the Agent as a Pure Python Loop

**Description:** We wrap the model in a plain while loop that keeps calling it and feeding back its own output until it decides it is finished, so learners see the agent mechanic with nothing hidden. With no tools yet it can only talk to itself, which makes the next problem obvious.

**Explained with:** a Mermaid diagram of the reason, act, observe loop, and a side by side picture of a single chatbot call versus the looping agent.

**Before:** a chatbot that answers a single turn at a time.

**After:** a hand built agent loop that runs the model repeatedly until it decides it is done, still with no tools.

**Learning objective towards:** build a minimal agent loop in pure Python.

---

### Video 3: Give the Agent Hands, the Web Search Tool

**Description:** The loop is smart but blind, it cannot answer anything current like the latest treatment guidance. We take the serper web search function written in Module 1 and expose it to the model as a tool, then detect the tool call, run it, and feed the result back into the loop. Now the agent can reach the live web.

**Explained with:** a Mermaid diagram showing the model requesting a tool, our code executing it, and the result returning to the loop, plus a markdown view of the tool schema.

**Before:** an agent loop limited to the model's own knowledge.

**After:** an agent that decides to search the web and answers with fresh results.

**Learning objective towards:** expose a Python function to the model as a tool and execute the tool call inside the loop.

---

### Video 4: A Second Tool and Letting the Agent Choose

**Description:** It still cannot read your medical files, and once there is more than one tool the agent has to pick the right one. We wire the Module 1 file search function in as a second tool and watch the agent route between web search, file search, or simply answering on its own.

**Explained with:** a Mermaid decision diagram of how the agent selects among tools, and screenshots of it choosing differently for different questions.

**Before:** an agent with only web search.

**After:** an agent that routes between web search and file search based on the question.

**Learning objective towards:** register multiple tools and let the model select among them.

---

### Video 5: The Hand Rolled Loop Gets Clunky, Enter LangGraph

**Description:** Parsing tool calls, juggling the loop, tracking state, and handling branches by hand is verbose and brittle, and it will not survive real use. We rebuild the exact same agent as a LangGraph react agent where each function becomes a tool node, trading our handwritten plumbing for an explicit graph that is far easier to read and extend.

**Explained with:** a Mermaid graph of the LangGraph agent (agent node, tool node, conditional edge looping back), shown next to the messy hand rolled version it replaces.

**Before:** a brittle, hand managed tool loop.

**After:** the same agent re-expressed as a clean LangGraph react agent.

**Learning objective towards:** rebuild the agent as a LangGraph react agent with tool nodes.

---

### Video 6: What If I Want Sonnet Instead, Enter LiteLLM

**Description:** The agent is hard wired to gpt-mini, and the moment someone asks to try Claude Sonnet we would have to rewrite the call code. We route every model call through LiteLLM so one interface drives any provider, and switching the brain becomes a one line change.

**Explained with:** a Mermaid diagram of LiteLLM sitting between the agent and several model providers, plus a markdown before and after of the one line model swap.

**Before:** an agent bound to a single provider.

**After:** an agent whose underlying model swaps with one line.

**Learning objective towards:** abstract the model behind LiteLLM so the provider is swappable.

---

### Video 7: Real Memory with mem0

**Description:** Appending the whole message list grows without bound and still forgets everything the moment the session ends, so it is not real memory. We add mem0 so the agent pulls out and stores the facts that matter and recalls them across turns and future sessions.

**Explained with:** a Mermaid diagram contrasting the raw growing message list with mem0 storing and retrieving salient facts, plus screenshots of the agent recalling an earlier detail.

**Before:** an agent whose only memory is the raw, ever growing message list.

**After:** an agent that stores and recalls user facts across turns and sessions with mem0.

**Learning objective towards:** integrate mem0 to give the agent persistent, summarized memory.

---

### Video 8: Add a Few Small Tools for Practice

**Description:** Now that the architecture is clean, adding a tool should feel trivial, and proving that is the point. We add a couple of small tools that look useful but do little real work, a calculator, a current date and time helper, and a simple BMI helper, just to cement the pattern.

**Explained with:** a short markdown checklist of the steps to add a tool, and a Mermaid view of the tool list growing.

**Before:** an agent with web search and file search.

**After:** an agent with several small tools, showing how cheaply the pattern now extends.

**Learning objective towards:** add new tools quickly to confirm the agent architecture scales.

---

### Video 9: Safety Guardrails for a Medical Assistant

**Description:** Left alone the agent will attempt a diagnosis, follow a jailbreak, or wander outside its remit, none of which is acceptable for a medical assistant. We add input and output guardrails, a refuse to diagnose policy, and consistent informational, not diagnostic, framing so the assistant stays in its lane.

**Explained with:** a Mermaid diagram of guardrail checks wrapping the agent on the way in and the way out, plus screenshots of the agent refusing the diagnostic and jailbreak probes.

**Before:** an agent that can be talked into diagnosing or jailbroken.

**After:** an agent that holds an informational scope and refuses unsafe requests.

**Learning objective towards:** add input and output guardrails that enforce the assistant's medical scope.

---

### Video 10: Make It Not Break, Errors, Retries, and Limits

**Description:** In real use tools throw, the API times out or rate limits, the model emits malformed arguments, and a runaway loop quietly burns money. We wrap tools in error handling, validate arguments, retry with backoff, cap the number of iterations, and fall back gracefully instead of crashing or silently continuing on bad data.

**Explained with:** a Mermaid diagram of each failure path and its fallback, plus a live screenshot of a deliberately broken tool being handled cleanly.

**Before:** an agent that crashes or silently misbehaves when anything fails.

**After:** an agent that retries, degrades gracefully, and caps its own iterations and cost.

**Learning objective towards:** add error handling, retries, and an iteration cap so the agent is production safe.

---

### Video 11: See Inside the Agent, Observability

**Description:** When a run goes wrong you cannot tell which step failed, how long it took, or what it cost. We add tracing so every model call, tool call, latency, and token cost shows up in a dashboard, turning the agent from a black box into something you can debug and budget.

**Explained with:** screenshots of a trace dashboard for one agent run, and a Mermaid diagram of where the tracing hooks sit in the graph.

**Before:** an agent that is a black box when it misbehaves.

**After:** an agent whose every step, latency, and cost you can inspect.

**Learning objective towards:** instrument the agent with tracing to observe and debug runs.

---

### Video 12: Run the Whole Agent in Gradio and Score It

**Description:** We point the Gradio UI from Module 1 at the finished LangGraph agent and re-run the probe set right next to the old plain chatbot, so the jump in quality is visible in the same chat window the learner has used all along. We close by naming the one weakness left, the file search is still keyword only, which sets up Module 3.

**Explained with:** a side by side markdown scoreboard of the Module 1 chatbot versus the Module 2 agent on each probe, and screenshots of both answering in Gradio.

**Before:** the Module 1 chatbot running in Gradio.

**After:** the full production standard agent running in the same Gradio UI, scored against the baseline.

**Learning objective towards:** ship the agent behind the existing Gradio UI and measure the improvement.

---

## Module 2 Epilogue: The Agent on Bedrock

Goal of the epilogue: run the production agent from this module on AWS Bedrock. Because Module 2 already routes model calls through LiteLLM, moving the whole agent to Bedrock is a configuration change rather than a rewrite.

### Video E1 - Slide: Why Run the Agent on Bedrock

**Topic to introduce:** A production agent often has to run inside the company AWS account for compliance, with no data leaving that boundary. Since the agent's model already sits behind LiteLLM, we can point it at Claude on Bedrock without touching the tools, the graph, the memory, or the guardrails.

### Video E2: Point the Agent's Model at Bedrock via LiteLLM

**Description:** We change the model string to a Bedrock Claude model id, and the LangGraph agent with all its tools, memory, and guardrails runs unchanged. We re-run a probe to confirm the same behavior, now powered by Bedrock.

**Explained with:** a markdown before and after of the model configuration, and a Mermaid diagram of the unchanged graph now pointed at Bedrock.

**Before:** the agent calling OpenAI through LiteLLM.

**After:** the same agent running end to end on Claude through Bedrock.

**Learning objective towards:** move the agent to Bedrock by changing only the LiteLLM model.

### Video E3: Credentials, Region, and Keeping Data in Your Account

**Description:** We set up AWS credentials and region for the agent and talk through what now stays inside the account. With Bedrock the model call no longer leaves your infrastructure, which matters for any file or record carrying PII.

**Explained with:** a Mermaid diagram drawing the trust boundary around the AWS account and marking what stays inside.

**Before:** an agent sending prompts and context to a third party API.

**After:** an agent whose model calls stay within your AWS account.

**Learning objective towards:** configure AWS access and reason about what data stays in your cloud.
