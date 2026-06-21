# MedAssist Course

## Module 5: Add Fine-Tuned Specialists and Teach the Agent to Delegate

Goal of the module: sometimes the general model is the wrong tool for a narrow, repeated task. We fine-tune two small specialists with PEFT and LoRA, a summarizer and a classifier, which between them teach the two main fine-tuning shapes, sequence to sequence and a classification head. We prepare the data, train each one, check it in isolation, then teach the agent to delegate the right task to the right specialist, and finally prove with numbers that the specialists earned their place. We keep the rhythm: one slide for the big concept, then notebooks that show the isolated demo before the real one inside MedAssist.

---

### Video 1 - Slide: Fine-Tuning and PEFT

**Topic to introduce:** A general model can be expensive and inconsistent on a narrow, repetitive task. With fine-tuning you teach a smaller model to do that one thing well, and with PEFT and LoRA you train only a tiny set of new parameters while the base weights stay frozen, which makes it cheap enough for modest hardware. This slide introduces fine-tuning and LoRA, and the two shapes we will build: a sequence to sequence summarizer and an encoder classifier.

---

### Video 2: When the Generalist Is the Wrong Tool

**Description:** We start from the felt problem, the integrated agent summarizing long passages and labeling questions with the big general model, which is slow, costly, and inconsistent on these narrow jobs. Seeing the generalist struggle is what motivates building dedicated specialists.

**Explained with:** screenshots of the generalist doing the summarize and classify tasks with their cost and latency, plus a diagram of where specialists would slot in.

**Before:** an agent that handles every narrow task with the general model.

**After:** a clear case for fine-tuning small specialists for the narrow tasks.

**Learning objective towards:** recognize when a fine-tuned specialist beats prompting the general model.

---

### Video 3: Prepare the Summarization Data

**Description:** A fine-tune is only as good as its data, so in a notebook we load and format a medical summarization dataset, MeQSum or a PubMed set, into input and target pairs. We inspect examples so the learner sees exactly what the model will learn from.

**Explained with:** diagrams inside the notebook of the data pipeline, plus a few formatted input and target pairs.

**Before:** a raw public dataset not yet usable for training.

**After:** a clean summarization dataset formatted for fine-tuning.

**Learning objective towards:** prepare and format a summarization dataset for LoRA fine-tuning.

---

### Video 4: Fine-Tune the Summarizer with LoRA (isolated demo)

**Description:** We fine-tune a small FLAN-T5 with LoRA adapters on that data, training only the adapters while the base stays frozen. This is the first half of the isolated demo, the specialist trained but not yet judged.

**Explained with:** diagrams inside the notebook of where the LoRA adapters attach to the frozen sequence to sequence base, plus the training loop and its output.

**Before:** a base model that summarizes generically.

**After:** a fine-tuned summarization specialist saved as LoRA adapters.

**Learning objective towards:** fine-tune a sequence to sequence summarizer with LoRA.

---

### Video 5: Check the Summarizer on Its Own

**Description:** Before wiring anything we run the summarizer alone on held out medical passages and read its output, the second half of the isolated demo. We look for faithful, concise summaries and note any failure patterns.

**Explained with:** a markdown set of passages with the specialist's summaries, and a short note on what good and bad outputs look like.

**Before:** a trained specialist we have not yet inspected.

**After:** a summarizer whose quality we have checked in isolation.

**Learning objective towards:** evaluate the summarizer on its own before integrating it.

---

### Video 6: Prepare the Classification Data

**Description:** We turn to the second specialist and, in a notebook, load and format a medical text classification dataset, such as abstracts grouped by condition, into text and label pairs. We inspect the label set so the task is concrete.

**Explained with:** diagrams inside the notebook of the labeling scheme, plus a few text and label pairs.

**Before:** a raw classification dataset not yet usable for training.

**After:** a clean, labeled dataset formatted for classification fine-tuning.

**Learning objective towards:** prepare and format a classification dataset for LoRA fine-tuning.

---

### Video 7: Fine-Tune the Classifier with LoRA (isolated demo)

**Description:** We fine-tune a compact encoder with a classification head using LoRA, which shows the other main fine-tuning shape next to the sequence to sequence summarizer. We train only the adapters and the head.

**Explained with:** diagrams inside the notebook contrasting the encoder plus classification head with the summarizer, plus the training loop.

**Before:** an encoder with no task specific head.

**After:** a fine-tuned classifier saved as LoRA adapters.

**Learning objective towards:** fine-tune an encoder classification specialist with LoRA.

---

### Video 8: Check the Classifier on Its Own

**Description:** We run the classifier alone on sample questions and read its labels and confidence, completing the isolated demo for the second specialist. We note where it is confident and where it is unsure.

**Explained with:** a markdown set of questions with predicted labels and scores, and a short note on its error patterns.

**Before:** a trained classifier we have not yet inspected.

**After:** a classifier whose behavior we have checked in isolation.

**Learning objective towards:** evaluate the classifier on its own before integrating it.

---

### Video 9: Delegate to the Specialists from the Agent (real demo)

**Description:** We expose both specialists as tools so the agent calls the classifier to tag and route a question and the summarizer to condense retrieved passages before answering. This is the real demo, both specialists working inside MedAssist in the Gradio UI, with the classifier's label also letting the agent flag sensitive topics for an extra care note.

**Explained with:** a Mermaid diagram of the orchestrator routing through the classifier and folding the summarizer into the answer step, plus screenshots in Gradio.

**Before:** specialists that only run standalone in notebooks.

**After:** an agent that classifies and summarizes through delegated specialists inside MedAssist.

**Learning objective towards:** wire both specialists in as tools the agent delegates to.

---

### Video 10: When to Delegate and to Which Specialist

**Description:** With two specialists the agent has to route, classify first, summarize at the answer step, or handle simple things inline, without over-calling either one. We show good and bad delegation side by side and tune the tool descriptions and the prompt until routing is reliable.

**Explained with:** a Mermaid decision diagram of which task goes to which specialist versus handled inline, plus screenshots of the corrected behavior.

**Before:** an agent that may call the wrong specialist or call one when it should answer directly.

**After:** an agent with a clear policy for routing each task to the right specialist.

**Learning objective towards:** define a delegation policy that routes each task to the correct specialist.

---

### Video 11: Did It Help, Measure Specialist vs Generalist

**Description:** We close by proving the specialists earned their place, using the DeepEval setup from Module 3 to compare the specialist backed answers against the generalist doing the same jobs inline. The decision to fine-tune is settled with numbers, not intuition.

**Explained with:** a markdown comparison of metric scores and cost for specialist versus generalist, plus a short read on the result.

**Before:** specialists adopted on the assumption they are better.

**After:** evidence showing whether the specialists beat the generalist on quality and cost.

**Learning objective towards:** measure specialist versus generalist with DeepEval to justify the fine-tune.

---

## Module 5 Epilogue: Serve the Specialists Inside AWS

Goal of the epilogue: run both specialists inside your AWS account, and learn that not every model takes the same path. The FLAN-T5 summarizer fits Bedrock Custom Model Import, but the encoder classifier is not a supported import architecture, so it is served from a SageMaker endpoint. Either way nothing runs on the laptop and nothing leaves the account.

### Video E1 - Slide: Two Specialists, Two AWS Paths

**Topic to introduce:** Bedrock Custom Model Import accepts a handful of generative architectures, FLAN-T5 among them, but not encoder only classifiers. This slide sets up the split: the summarizer becomes a managed Bedrock model, while the classifier is hosted as a SageMaker endpoint, both inside your account and both callable by the agent.

### Video E2: Import the Summarizer into Bedrock

**Description:** We merge the summarizer's LoRA adapters into the FLAN-T5 base, save safetensors, upload to S3, and run a Bedrock Custom Model Import job, since Flan is a supported architecture. The summarizer becomes a managed Bedrock model behind the same API as Claude.

**Explained with:** a Mermaid diagram of the merge, the S3 upload, and the import job inside the AWS boundary.

**Before:** a summarizer running only on the laptop.

**After:** the summarizer served as a managed Bedrock model.

**Learning objective towards:** merge LoRA adapters and import the summarizer into Bedrock.

### Video E3: Host the Classifier on SageMaker and Wire Both In

**Description:** Because the encoder classifier is not a supported Bedrock import architecture, we deploy it as a SageMaker endpoint, then point the agent at the Bedrock summarizer and the SageMaker classifier so both run in-account. The agent behaves the same, now fully inside AWS.

**Explained with:** a Mermaid diagram of the two paths inside the AWS boundary, the summarizer on Bedrock and the classifier on a SageMaker endpoint, both called by the agent.

**Before:** a summarizer on Bedrock and a classifier still local.

**After:** both specialists served inside AWS and called by the agent.

**Learning objective towards:** host the classifier on SageMaker and call both specialists from the in-account agent.
