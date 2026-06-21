# MedAssist Course

## Module 3: Giving the Agent Real Retrieval (RAG)

Goal of the module: the Module 2 file search matched keywords and missed meaning, so we replace it with real retrieval. We build from text embeddings to a local FAISS index, wire it into the agent as a retrieve tool, then split retrieval into local for private data and a managed remote store for the public corpus, compare the two, and finally evaluate and tune the whole thing with DeepEval. The line we draw throughout: public medical references can live in a cloud store, but anything carrying PII stays local. Everything keeps running in the Gradio UI.

---

### Video 1 - Slide: Representing Text as Vectors

**Topic to introduce:** The Module 2 file search matched words, so it missed anything phrased differently. To search by meaning we turn text into vectors, called embeddings, where passages with similar meaning sit close together no matter the wording. This slide introduces the shift from matching words to matching meaning, which is the whole basis of RAG.

---

### Video 2: Embeddings and Similarity with Sentence Transformers

**Description:** We use a sentence-transformers model to turn medical sentences into embeddings and compute cosine similarity, watching related phrases score high even when they share no words. This makes meaning based search something the learner can run and see, not just a concept.

**Explained with:** a Mermaid diagram of text going into an encoder and out as a vector, plus a 2D picture of embeddings clustering by meaning and a markdown list of sentence pairs with their similarity scores.

**Before:** a file search that only matches exact keywords.

**After:** a script that scores how similar two pieces of text are by meaning.

**Learning objective towards:** produce text embeddings with sentence-transformers and measure semantic similarity.

---

### Video 3: Store and Search with FAISS

**Description:** One by one comparison does not scale, so we load the medical corpus into a FAISS index and query it for the nearest passages to a question. The learner sees a real similarity search returning the most relevant chunks in milliseconds.

**Explained with:** a Mermaid diagram of documents being embedded, stored in FAISS, and queried, plus screenshots of a query and its top hits.

**Before:** a script that compares text similarity one pair at a time.

**After:** a local FAISS index that returns the most relevant passages for a query.

**Learning objective towards:** build a FAISS index over the corpus and run nearest neighbor search.

---

### Video 4: Integrate Retrieval into the Agent as a Retrieve Tool

**Description:** We replace the Module 2 keyword file search with a retrieve tool backed by FAISS, so the agent now grounds its answers in the passages it pulls back and can cite them. This is the moment the naive file search from earlier becomes real local RAG.

**Explained with:** a Mermaid diagram of the agent calling the retrieve tool, getting passages, and answering with citations, plus screenshots of a grounded answer.

**Before:** an agent whose file tool matched keywords and missed meaning.

**After:** an agent that retrieves by meaning and answers from the retrieved passages.

**Learning objective towards:** wire a FAISS backed retrieve tool into the agent for grounded answers.

---

### Video 5: Going Remote with Pinecone and Haystack

**Description:** A local index is fine on a laptop but does not scale or share across a team, so for the public medical corpus the better home is a managed remote store. We draw the key line first, public references can live in the cloud but anything with PII must stay local, then configure remote RAG with Pinecone and use Haystack to build the indexing and query pipeline.

**Explained with:** a Mermaid diagram contrasting the local FAISS index with a managed remote store, plus screenshots of the Pinecone index and a Haystack pipeline.

**Before:** an agent whose retrieval runs only from a local FAISS index.

**After:** an agent that can retrieve from a managed remote vector store holding the public corpus.

**Learning objective towards:** configure remote RAG with Pinecone and Haystack for the public corpus.

---

### Video 6: Attach Local Files from Gradio, Indexed Locally

**Description:** Users will want to ask about their own medical files, which may contain PII and must never leave the machine, so we add a Gradio upload that indexes attached files into a local store. The agent now carries two retrieval tools, a local one for private attached files and a remote one for the public corpus.

**Explained with:** a Mermaid diagram showing the upload feeding a local index while the public corpus stays remote, plus screenshots of attaching a file and querying it.

**Before:** an agent with a single remote retrieval source.

**After:** an agent with two retrieval tools, local for private files and remote for the public corpus.

**Learning objective towards:** index Gradio uploaded files locally and expose them as a second retrieval tool.

---

### Video 7: Compare Local RAG vs Remote RAG

**Description:** With both in place we compare them head to head on latency, cost, scale, privacy, and answer quality, so the learner can reason about when to reach for each. The privacy axis ties straight back to the public versus PII line that motivated the split.

**Explained with:** a markdown side by side of the two approaches across each axis, plus screenshots of the same question answered from each source.

**Before:** two retrieval tools used without a clear sense of their tradeoffs.

**After:** a clear rule of thumb for when to use local versus remote retrieval.

**Learning objective towards:** compare local and remote RAG across latency, cost, scale, privacy, and quality.

---

### Video 8: Evaluate RAG with DeepEval

**Description:** Up to now we judged answers by eye, which does not hold up, so we bring in DeepEval to score the agent's retrieval and answers on faithfulness, answer relevancy, and context precision and recall. The learner sees the RAG measured with real numbers instead of impressions.

**Explained with:** a Mermaid diagram of the evaluation flow over a set of medical questions, plus screenshots of a DeepEval report with metric scores.

**Before:** a RAG agent judged only by eyeballing answers.

**After:** a RAG agent scored on faithfulness, relevancy, and context quality with DeepEval.

**Learning objective towards:** evaluate the agent's RAG with DeepEval metrics.

---

### Video 9: Tune RAG Hyperparameters with DeepEval

**Description:** Now that we can measure, we change the knobs, chunk size, overlap, top k, and the embedding model, and watch which choices actually move the DeepEval scores. This turns RAG tuning from guesswork into evidence driven decisions.

**Explained with:** a markdown comparison of metric scores across different hyperparameter settings, plus a Mermaid view of the tune, measure, repeat loop.

**Before:** a RAG agent on default settings with no idea which knobs matter.

**After:** a RAG configuration chosen because the metrics show it is better.

**Learning objective towards:** tune chunking, top k, and embedding choices using DeepEval to guide the decisions.

---

## Module 3 Epilogue: Secure Retrieval with Bedrock Knowledge Bases

Goal of the epilogue: do the whole retrieval setup the managed, secure way inside AWS, by putting the corpus and the files in S3 and letting a Bedrock Knowledge Base handle indexing and retrieval. Nothing is processed on the local device, and this is the path that fits HIPAA for medical data.

### Video E1 - Slide: Why Bedrock Knowledge Bases

**Topic to introduce:** Running your own vector store is work, and for regulated medical data it also raises the question of where the data lives and who can touch it. A Bedrock Knowledge Base keeps the data and the retrieval inside your AWS account, off the local device and off third party services, which is the foundation for handling protected health information under HIPAA.

### Video E2: Upload the Corpus and Files to S3 and Build a Knowledge Base

**Description:** We put the public dataset and the medical files into an S3 bucket and create a Bedrock Knowledge Base over them, letting Bedrock handle the chunking, embedding, and indexing. Nothing runs on the laptop, it all happens inside the account.

**Explained with:** a Mermaid diagram of files flowing into S3 and a Knowledge Base building its index, plus screenshots of the bucket and the Knowledge Base setup.

**Before:** retrieval indexes that we built and hosted ourselves.

**After:** a managed Bedrock Knowledge Base indexing the corpus from S3 inside your account.

**Learning objective towards:** load data into S3 and build a Bedrock Knowledge Base over it.

### Video E3: Query the Knowledge Base from the Agent, the HIPAA Aligned Path

**Description:** We point the agent's retrieve tool at the Bedrock Knowledge Base so it fetches grounded passages without any data leaving the account, then walk through the HIPAA pieces, the business associate agreement, encryption, and access control, that make this suitable for protected health information.

**Explained with:** a Mermaid diagram drawing the trust boundary around S3, the Knowledge Base, and the model, plus screenshots of the agent answering from the Knowledge Base.

**Before:** an agent retrieving from local or third party remote stores.

**After:** an agent retrieving from a Bedrock Knowledge Base entirely within your AWS account.

**Learning objective towards:** query a Bedrock Knowledge Base from the agent and account for HIPAA requirements.
