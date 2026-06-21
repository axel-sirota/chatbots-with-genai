# Upload Topic / Module Materials to S3

Package and upload topic notebooks to S3 for student distribution.

This is the "Let's Build It: Chatbots with Generative AI" course (the medical-knowledge chatbot).
Distribution is per-topic or per-module, matching the canonical `topic_<N>_<slug>` layout. There is
no "week" concept in this course.

## Arguments

Takes one argument: the topic number or a topic range / module
- single topic: `4`
- a range (a module of several topics): `4-6`
- Optionally a second argument for the S3 folder display name (e.g., `Retrieval`, `Agents`,
  `Fine-Tuning`). If no display name is given, infer it from the topic slug(s).

## Instructions

### Step 1: Identify the files

Find all notebooks for the given topic(s) in both `exercises/` and `solutions/`:
```bash
ls exercises/topic_0X_*/
ls solutions/topic_0X_*/
```
For a range, list each topic in the range.

### Step 2: Create the zip

Create a single zip preserving directory structure (do NOT use `-j` - filenames collide between
exercises and solutions):
```bash
zip zips/topic_0X.zip \
    exercises/topic_0X_slug/*.ipynb \
    solutions/topic_0X_slug/*.ipynb
```
For a module range, include every topic dir in the range in one zip (e.g. `zips/topic_04-06.zip`).

Ship the EXERCISE notebooks (the `# None` versions students fill); include the SOLUTION notebooks
only if the distribution is meant to carry the filled reference too. When in doubt, ask Axel whether
solutions go in the student bundle.

### Step 3: Upload to S3

Upload to this course's folder on `courses.axel.net`:
```bash
aws s3 cp zips/topic_0X.zip "s3://courses.axel.net/Chatbots with Generative AI/Topic 0X DisplayName/topic_0X.zip"
```

### S3 Folder Naming Convention

Use the pattern `Topic 0X DisplayName/` (or `Topics 0X-0Y DisplayName/` for a module range):
- `Topic 01 Foundations/`
- `Topic 04 Retrieval/`
- `Topics 04-06 RAG/`
- `Topic 09 Deployment/`

### Step 4: Generate presigned URL

Generate a 7-day presigned URL and show it to the user:
```bash
aws s3 presign "s3://courses.axel.net/Chatbots with Generative AI/Topic 0X DisplayName/topic_0X.zip" --expires-in 604800
```

### Step 5: Confirm

Show the user:
- Files included in the zip
- Zip size
- S3 location
- Public presigned URL (7-day expiry)

## Existing Uploads

| Topic | S3 Folder | Zip |
|-------|-----------|-----|
| (none yet) | | |

Record each upload here as it happens so the manifest stays current.

---

## Notebook Edit Protocol (awareness)

If this skill ends up editing notebook cells (not just reading them), follow
the canonical procedure in `~/.claude/NOTEBOOK_EDIT_PROTOCOL.md`: normalize
cell ids, size-gate the mechanism, locate cells by id + content, read back and
assert after every edit, and run the structural + static code gates. Blind
bulk index-based rewrites are forbidden.
