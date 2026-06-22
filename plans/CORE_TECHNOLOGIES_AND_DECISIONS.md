# Course Manifest: Chatbots with GenAI (medical-knowledge chatbot)
# Dometrain - recorded notebook course
# Last updated: 2026-06-22
#
# This file is read by every command before any work begins.
# Update it by running /init-course.

## The Audience

- **Who**: Software developers and ML-adjacent engineers moving into GenAI, mid-level,
  building their first real LLM application.
- **Python / PyTorch level**: Comfortable with Python. Beginner in PyTorch, ML, and the
  deep-learning stack generally.
- **LLM / chatbot experience**: Beginner. May have called an API once, but have not built
  a chatbot or an agent before.
- **Known pain points / misconceptions**: Thinking an LLM "remembers" earlier turns by
  default (it does not; memory is the messages list we resend). Conflating a one-shot script
  with an actual app. Expecting tools and agents to be magic rather than plain Python
  functions the model is told it may call.

## The Course Arc (the medical chatbot)

- **Chatbot scope**: MedAssist, a medical-knowledge chatbot. Informational, not diagnostic.
  Answers medical questions from a medical corpus and (later) live web search; it never gives
  personalized diagnosis or dosing. Built cumulatively across the modules, from a single
  scripted OpenAI call to an agent with tools, RAG, fine-tuned helpers, and a Bedrock
  in-account deployment.
- **Medical dataset / knowledge base**: The MedQA 18-textbook English corpus (the USMLE
  reference set, Jin et al.). Stored locally under repo-root `assets/medical_textbooks/`,
  which is GITIGNORED (raw text never committed, never redistributed). The learner-facing
  load path is the Hugging Face mirror `MedRAG/textbooks`
  (https://huggingface.co/datasets/MedRAG/textbooks): ~125,847 chunks, each at most 1000
  characters via LangChain RecursiveCharacterTextSplitter, fields id/title/content/contents.
  License note: MedQA code/packaging is MIT (https://github.com/jind11/MedQA); the 18
  textbooks are copyrighted, research-use only; the HF card shows no explicit license tag.
  Cite Xiong et al. 2024 (arXiv:2402.13178). Video 6 (file-search) uses a local FAISS index
  over this corpus; the Module 1 epilogue uses a Bedrock Knowledge Base over the same corpus.
- **Module -> topic breakdown**: 8 modules + an optional 6.5, per CLAUDE.md and
  new_version/plans/MedAssist_Module_*.md. Each module is a sequence of videos that grow the
  same app, and each module has a Bedrock epilogue. Module 1 (this pass) = 6 videos + 1
  epilogue: v1 finished-demo, v2 first-call-automation (merges source V2 first-call + V3
  automation), v3 gradio-chat, v4 simple-memory (with a concept notebook), v5
  web-search-serper, v6 file-search, epilogue bedrock-same-calls.
- **Chatbot-artifact continuity chain**: medassist_script (a plain OpenAI call script) ->
  medassist_app (the Gradio chat app) -> medassist_app + memory + system prompt -> +
  web_search function -> + file_search function -> the same app on Bedrock. Each video K's
  app_artifact_in equals video K-1's app_artifact_out; Beat 4 of every concept references the
  prior video's artifact by exact name.

## The Stack and Environment

- **Environment**: local laptop + Google Colab for notebooks (the main track runs on the
  learner's machine). The Bedrock epilogues and Modules 7/8 move into AWS.
- **LLM**: OpenAI (chat completions). Default model id: `gpt-4o-mini`. Used via LiteLLM from
  Module 2 on so the provider is swappable; the Bedrock epilogues point LiteLLM (or the raw
  SDK in Module 1's epilogue) at Claude on Bedrock.
- **Libraries**: Hugging Face transformers + datasets, PyTorch, pandas, PEFT (fine-tuning),
  LangGraph (agent), sentence-transformers + FAISS (local RAG), Pinecone + Haystack (remote
  RAG), Bedrock Knowledge Base (managed RAG, epilogues), mem0 (persistent memory), serper.dev
  (web search), Gradio (UI), Langfuse (observability), DeepEval (RAG eval), boto3 (Bedrock,
  epilogues only).
- **API keys**: getpass for the OpenAI key in Colab. Bedrock uses AWS credentials + region
  (epilogues only). No org-specific constraint.

## Delivery (recorded course)

- **Recording model**: the instructor reads the notebook and fills the `# None` teaching
  cells live in Colab. The after/solution notebook is the filled on-camera reference,
  cell-for-cell identical to the before/exercise notebook. Setup cells (pip install, imports,
  key load) are always fully runnable in both; only the conceptual/teaching code is `# None`.
- **Time per recorded topic**: ~20-40 min of filled content per video.
- **Diagrams**: authored as Mermaid `.mmd` source and rendered to PNG for the recording.
  Diagrams are the primary teaching device: every concept is taught with a diagram before any
  code.

## Constraints and Tone

- **Medical-domain constraints**: always framed as informational, not diagnostic, and not
  medical advice. MedAssist never gives personalized diagnosis or dosing. Use neutral clinical
  terminology. The system prompt sets this persona and scope from Video 5 on. Note on camera
  that the corpus is OCR-derived textbook text (minor scanning artifacts are expected).
- **Teaching philosophy notes**: one product, built incrementally; problem-first (let the
  learner FEEL the gap before the fix); concepts in notebooks, the product in app code; slides
  set up the concept; every module ends scored in Gradio and has a Bedrock epilogue.

## Key Decisions (locked)

- Environment: local laptop + Google Colab (Bedrock only in epilogue/deploy work)
- LLM: OpenAI gpt-4o-mini (via LiteLLM from Module 2 on)
- Stack: Hugging Face transformers + datasets, PyTorch, pandas, PEFT, LangGraph,
  sentence-transformers + FAISS, Pinecone + Haystack, Bedrock KB, mem0, serper.dev, Gradio,
  Langfuse, DeepEval, boto3 (epilogues)
- Project: MedAssist, a medical-knowledge chatbot, built cumulatively across videos
- Corpus: MedQA 18-textbook set in gitignored assets/medical_textbooks/; learners load the HF
  mirror MedRAG/textbooks; raw text never committed; copyrighted, research-use; cite Xiong et
  al. 2024 (arXiv:2402.13178)
- Credentials: getpass for the OpenAI key
- Methodology: 4-beat arc per concept (problem, diagram, isolated-demo # None, app-build
  # None); diagrams are the primary teaching device; every teaching code cell is a bare
  # None; before and after notebooks are cell-for-cell identical; Beat 4 references the prior
  video's app artifact by exact name
- numpy: pin only if research confirms the Colab torch/HF stack needs it (advisory, not a
  blind gate)
- No em dashes, no en dashes, no Unicode multiplication sign, no bare --- separators in
  authored content. Plain ASCII. Emojis in headers and first-person voice are encouraged.
