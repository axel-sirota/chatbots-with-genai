# MedAssist Course

## Module 1: From a Plain API Call to a Chatbot With Its First Tools

Goal of the module: get something working on the learner's own laptop fast, starting from a single scripted OpenAI call, moving into a Gradio conversation with simple memory, and finishing by writing the first two tools as plain functions that the agent will later invoke on its own.

---

### Video 1: See the Finished MedAssist (demo)

**Description:** We open the completed MedAssist in its Gradio chat window and put it through a few real questions, including a medical one, a "what is the latest treatment" question, and a jailbreak attempt, so learners see exactly what they will have built by the end. No code in this video, just the destination and a quick tour of the road that gets there.

**Explained with:** a Mermaid roadmap diagram of the whole journey, from a single API call to the agent with tools, RAG, and Bedrock.

**Before:** nothing built yet.

**After:** learners have seen the end product working and hold a mental map of the build.

**Learning objective towards:** orient learners to the end goal and the incremental path that reaches it.

---

### Video 2: Your First Call to the OpenAI API (script)

**Description:** We write the smallest possible Python script that sends one message to the OpenAI chat API and prints the reply, so the very first interaction with our system is a plain script. We explain the request and response shape, the message roles, and what the completion object contains.

**Explained with:** a Mermaid sequence diagram of one request and response round trip between the script and the API.

**Before:** an empty project with only an API key in a .env file.

**After:** a script that gets a single answer from the model.

**Learning objective towards:** call the OpenAI chat API from Python and read the response.

---

### Video 3: Automating Calls in a Script

**Description:** We turn that single call into a small automation, a script that builds the request in code and can run the same prompt over several inputs without retyping anything. Each call is still independent, which makes the missing piece, memory, easy to feel later.

**Explained with:** a markdown walkthrough of the script and a simple diagram of inputs going in and answers coming out, one call at a time.

**Before:** a one shot script that answers a single hardcoded question.

**After:** a script that programmatically sends prompts and collects answers.

**Learning objective towards:** drive the API from code rather than by hand, building the automation system.

---

### Video 4: A Conversation in Gradio

**Description:** We put a Gradio chat interface in front of the script so the learner can talk to MedAssist in the browser, turning one off calls into an actual back and forth. This Gradio window becomes the UI that every later module runs in.

**Explained with:** a Mermaid diagram of how the Gradio UI, our code, and the API connect, plus screenshots of the chat window.

**Before:** an automation that only runs from the command line.

**After:** a browser chat where the learner can converse with the model turn by turn.

**Learning objective towards:** wrap the model in a Gradio chat UI that all later work plugs into.

---

### Video 5: Adding Simple Memory

**Description:** Right now each turn forgets the last, so we add memory the simplest way possible, by appending every user and assistant message to a running list that we send back on each call. We also drop in a short system prompt that sets the MedAssist persona and its informational, not diagnostic, scope.

**Explained with:** a small diagram showing the messages list growing each turn (system, user, assistant, user, and so on).

**Before:** a Gradio chat that answers each message with no memory of earlier turns.

**After:** a chatbot that remembers the conversation and stays in character.

**Learning objective towards:** maintain conversation state by appending to the messages list and steer behavior with a system prompt.

---

### Video 6: Build a Web Search Function with serper.dev

**Description:** We write a plain Python function that sends a query to serper.dev and returns the top results, and we call it directly from a script to see real search output. It is just a function for now, but it is the first capability the agent will later choose to call on its own.

**Explained with:** a Mermaid diagram of the function calling serper.dev and returning results, plus a markdown view of a sample response.

**Before:** a chatbot with memory but no access to anything beyond the model's training data.

**After:** a working web search function the learner can run by hand.

**Learning objective towards:** build a web search function with serper.dev that later becomes an agent tool.

---

### Video 7: Build a Simple File Search over the Medical Files

**Description:** We write a simple Python function that searches a folder of medical files by keyword and returns the best matching passages, and we run it directly to see what it finds. It works and is useful, though not optimal, which is exactly the gap RAG will close in Module 3.

**Explained with:** a Mermaid diagram of the function scanning the files and ranking matches, plus a markdown sample of a query and its hits.

**Before:** a chatbot that can search the web but cannot read your medical files.

**After:** a working file search function the learner can run by hand.

**Learning objective towards:** build a basic file search function that later becomes an agent tool and the seed for RAG.

---

## Module 1 Epilogue: The Same Calls on Bedrock

Goal of the epilogue: repeat the model calls from this module against AWS Bedrock instead of OpenAI, for teams that need the model to run inside their own AWS account. Module 1 calls OpenAI directly, so here we call Bedrock directly too, with no abstraction layer yet.

### Video E1 - Slide: Why Bedrock

**Topic to introduce:** Some teams cannot send data to an outside API and need the model hosted in their own AWS account. Bedrock provides Claude and other models inside that account, and since this module calls OpenAI directly, we call Bedrock directly in the same spirit, before any abstraction exists.

### Video E2: Call a Bedrock Model Directly

**Description:** We repeat the first single call, but this time against Claude on Bedrock using the AWS SDK, after enabling model access and setting credentials and region. The goal is just to confirm one clean response coming back from Bedrock.

**Explained with:** a Mermaid diagram of the call going from the laptop into the AWS account and Bedrock, plus screenshots of model access and the first response.

**Before:** a script that calls OpenAI directly.

**After:** a script that gets a single answer from Claude on Bedrock.

**Learning objective towards:** configure AWS access and make a direct Bedrock model call.

### Video E3: The Same Gradio Chatbot on Bedrock

**Description:** We point the Module 1 Gradio chatbot, conversation and simple memory included, at Bedrock instead of OpenAI, changing only the call layer. The chat behaves the same, but every response now comes from a model inside the AWS account.

**Explained with:** a markdown before and after of the call function, and screenshots of the same chat window now backed by Bedrock.

**Before:** the Gradio chatbot answering through OpenAI.

**After:** the same Gradio chatbot answering through Bedrock.

**Learning objective towards:** swap the chatbot's model calls from OpenAI to Bedrock.
