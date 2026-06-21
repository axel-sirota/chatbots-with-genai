# MedAssist Course

## Module 7: Deploy MedAssist to Hugging Face Spaces

Goal of the module: take the working Gradio app off the laptop and put it on the internet the simplest way, a Hugging Face Space. We prepare the app, push it, manage secrets, pick hardware, deal with persistence and multiple users, and handle the case where the basic Space is not enough by switching to a Docker Space. We close with the public MedAssist live at a shareable URL.

---

### Video 1 - Slide: What a Hugging Face Space Is

**Topic to introduce:** A Space is a hosted app built from a git repository, either a managed Gradio app or a custom Docker container, running on hardware you choose with secrets you set. This slide introduces the two Space types, the hardware tiers, and how a Space turns the local Gradio app into a public URL without you managing servers.

---

### Video 2: Prepare the App for a Space

**Description:** We get the project ready to deploy, a clean app.py entry point, a pinned requirements.txt, and a quick local run to confirm it launches with the Gradio SDK. This is the isolated step, the app proven launch ready before it goes anywhere.

**Explained with:** a Mermaid diagram of the Space repo layout and what each file does, plus a screenshot of the app launching locally.

**Before:** a project that runs from your own machine with your own setup.

**After:** a repository structured and pinned so a Space can build and run it.

**Learning objective towards:** prepare a Gradio app and its requirements for a Space.

---

### Video 3: Create the Space and Push the Code

**Description:** We create a Gradio SDK Space, push the repository with git, and watch the Space build and come live at its URL. This is the real demo, the same MedAssist now answering in a hosted browser tab.

**Explained with:** screenshots of creating the Space and the build log going green, plus a Mermaid diagram of the push to build to live flow.

**Before:** an app that only ran locally.

**After:** MedAssist live at a public Space URL.

**Learning objective towards:** create a Space and deploy the app to it with git.

---

### Video 4: Manage Secrets and API Keys

**Description:** The app needs OpenAI, serper, and other keys, which must never sit in the code or the public repo, so we set them as Space secrets and load them from the environment. The deployed app works while the keys stay hidden.

**Explained with:** screenshots of the Space secrets settings, plus a markdown before and after of reading a key from the environment instead of hardcoding it.

**Before:** keys hardcoded or missing in the deployed app.

**After:** keys supplied as Space secrets and read from the environment.

**Learning objective towards:** configure and consume secrets safely in a Space.

---

### Video 5: Choosing Hardware and Handling Persistence

**Description:** We pick a hardware tier for the workload and confront the Space filesystem, which resets, so the local index and any uploads need persistent storage or a rebuild on start. The learner sees how to keep state across restarts rather than losing it.

**Explained with:** a Mermaid diagram of what is ephemeral versus persistent in a Space, plus screenshots of the hardware and storage settings.

**Before:** an app that loses its local index whenever the Space restarts.

**After:** an app with a clear, durable place for its index and uploads.

**Learning objective towards:** choose Space hardware and persist state across restarts.

---

### Video 6: Handle Multiple Users and File Uploads

**Description:** A public Space is used by many people at once, so we make sessions independent and think hard about the Gradio upload, since anything a stranger uploads may be PII that should not be indexed into shared storage. We keep per user data separated and private.

**Explained with:** a Mermaid diagram of per session state and where uploads go, plus screenshots of two users not seeing each other's data.

**Before:** an app that assumed a single local user.

**After:** a hosted app that isolates each user's session and uploads.

**Learning objective towards:** handle concurrency and per user uploads safely in a hosted Space.

---

### Video 7: A Docker Space for Full Control

**Description:** When the managed Gradio runtime is too limiting, for custom system packages or a specific server setup, we switch to a Docker Space and write a Dockerfile that runs the same app. This is the escape hatch when the simple Space cannot do what you need.

**Explained with:** a markdown view of the Dockerfile, plus a Mermaid diagram comparing the managed Gradio Space with the Docker Space.

**Before:** an app constrained by the managed Gradio runtime.

**After:** the same app running in a Docker Space you fully control.

**Learning objective towards:** deploy the app as a Docker Space when more control is needed.

---

### Video 8: Go Live and Share, Scored

**Description:** We treat the public Space as the finished product, run the probe set inside the hosted app, and share the URL. The course promise, MedAssist working in a browser anyone can open, is now real.

**Explained with:** a markdown scoreboard of the probes run against the live Space, plus screenshots of the shared public app.

**Before:** a Space that is deployed but not yet validated as the product.

**After:** a public, shareable MedAssist confirmed on the probe set.

**Learning objective towards:** validate and share the deployed Space as the finished product.

---

## Module 7 Epilogue: A Public Space Backed by Bedrock

Goal of the epilogue: keep the convenience of a public Space while moving the model and retrieval into your AWS account, so the Space is a thin front end and the sensitive work happens in-account. We also face the security reality that a public Space holding cloud credentials needs careful, least privilege handling.

### Video E1 - Slide: A Public Front End, a Private Backend

**Topic to introduce:** A Space is great for reach but is not where regulated data should live. This slide sets up the pattern of a public Space that calls Claude on Bedrock and a Knowledge Base in your account, so the user facing app holds no protected data itself.

### Video E2: Point the Space at Bedrock

**Description:** We add scoped AWS credentials as Space secrets, route the model through LiteLLM to Bedrock, and point retrieval at the Knowledge Base, so the Space renders the chat while the model and data work happen inside AWS. The public app becomes a thin client.

**Explained with:** a Mermaid diagram of the Space calling into the AWS account for model and retrieval, plus a before and after of the configuration.

**Before:** a Space that called OpenAI and third party retrieval directly.

**After:** a Space whose model and retrieval run inside your AWS account.

**Learning objective towards:** back a public Space with Bedrock model and retrieval.

### Video E3: Least Privilege Keys and the Data Boundary

**Description:** Putting credentials in a public Space is risky, so we use tightly scoped keys, restrict what the Space may touch, and are honest that anything truly sensitive belongs in the AWS native deployment rather than a public Space. This sets up Module 8.

**Explained with:** a Mermaid diagram marking what the Space may and may not reach, plus a markdown checklist of least privilege settings.

**Before:** a Space with broad credentials and an unclear data boundary.

**After:** a Space with least privilege access and a clear line on what it may handle.

**Learning objective towards:** scope a Space's credentials and reason about what data it may touch.
