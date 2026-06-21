# Plan: Port validate_notebooks.py + sweep 6 support commands

Date: 2026-06-20
Target repo: /Users/axelsirota/repos/chatbots-with-genai
Status: scope approved by Axel ("sweep all 6 now"; "bring validator from prompt_engineering repo").

## Part A - validate_notebooks.py (bring from prompt_enginerring, ADAPT to new contract)

Source: /Users/axelsirota/repos/prompt_enginerring/validate_notebooks.py (483 lines).
It is written for the OLD methodology and CANNOT be copied verbatim:
- validate_exercise_placeholders() keys on `'Lab' in source and 'YOUR CODE' in source` and the
  regex `\w+ = None  # ... YOUR CODE`. New contract has NO `# YOUR CODE` and NO `= None` assignment -
  teaching cells are a bare `# None` comment line.
- validate_solution_completeness() keys on `'Lab' and 'SOLUTION'`. New contract has no SOLUTION marker.
- Pair check exists (cell count + cell types) and is REUSABLE as-is (cell-for-cell parity is exactly
  what the new contract wants). Keep it; strengthen it to also compare markdown-cell source equality
  for non-teaching cells.

### What to KEEP from the source
- load_notebook, _get_cell_source, validate_syntax (bare `# None` is valid Python, passes ast.parse).
- extract_imports / generate_requirements (still useful for the Colab stack).
- validate_paired_notebooks (cell count + type match) - the core of the new pair gate.
- Colors, print_summary, argparse skeleton, exit codes.

### What to REPLACE (new detection model)
A "teaching cell" in the new contract = a code cell whose stripped source is exactly `# None`
(the exercise) or, in the solution, the same cell position filled with real code. We cannot rely on
text markers. Detection strategy (the design decision):
  - PRIMARY: pair-based. Given exercise+solution, a teaching cell is any code cell that differs
    between the two. In the exercise that cell MUST be exactly `# None` (possibly with the
    lead-in comment lines that are all `#`-comments, but the operative line is `# None`). In the
    solution the SAME position MUST be non-trivial runnable code (more than just `# None`).
  - SINGLE-FILE fallback (when only one notebook is given):
    - --type exercise: every code cell that is a teaching cell (heuristic: its last
      non-comment-stripped content is `# None`, i.e. the cell has no executable statement, only
      `#`-comments incl. `# None`) is reported; FAIL if a cell that looks like a teaching cell
      contains executable code (leaked solution). Setup cells (install/imports) legitimately have
      executable code and are NOT teaching cells - distinguish by: setup cells appear before the
      first concept / contain `pip install`, `import`, `getpass`, client init.
    - --type solution: FAIL if any teaching-position cell is still bare `# None`.

New checks to ADD (replace the Tier/safety-net ones):
  1. exercise_teaching_blank(): every teaching cell is bare `# None` and genuinely blank (no
     executable statement). No `# YOUR CODE`, no `= None` assignment, no Tier text.
  2. solution_teaching_filled(): every teaching cell is filled with runnable code (an executable
     statement exists), no bare `# None` left.
  3. setup_runnable(): the install + imports + client + getpass cells are NOT `# None` (they must
     be fully runnable). Heuristic detection as above.
  4. ai_tells_scan(): port the em/en-dash + Unicode-x + bare `---` scan from validate-notebooks.md
     into the script so one command does it. (Currently only in the .md.)
  5. pair: extend validate_paired_notebooks to assert, for each non-teaching cell, markdown/source
     EQUALITY (cell-for-cell identical except teaching cells). Teaching cells: exercise==`# None`,
     solution!=`# None`.

### Stack/branding cleanups in the script text
- Docstring/epilog/argparse description mention "Barclays", "Bread Financial Academy",
  "prompt_engineering", topic_04_prompt_engineering examples. Replace with chatbots-with-genai /
  medical-chatbot examples. Remove Anthropic-key assumptions in any sample text (OpenAI is the LLM).
- IMPORT_TO_PACKAGE: add faiss-cpu (faiss), and keep the existing map.

### Where it goes
- /Users/axelsirota/repos/chatbots-with-genai/validate_notebooks.py (repo root - matches the path
  validate-notebooks.md and build-topic-notebook.md already reference: `python validate_notebooks.py`).
- After porting, flip the "script not yet ported" note in validate-notebooks.md to "script present".
- Add any new dep (none expected - stdlib only: json, ast, re, argparse, pathlib) so requirements
  unaffected. If nbformat is used, add it; current plan uses stdlib json+ast only, so no new dep.

## Part B - sweep 6 support commands (LIGHT, residue only)

For each: replace old-course residue with the new course's vocabulary. Do NOT restructure the
command's behavior - only swap stack/branding nouns.

1. read.md            - SageMaker, Barclays -> Colab, medical-chatbot; drop S3 bucket mention.
2. dissect-topics.md  - Barclays -> medical-chatbot course; keep TOPICS.md behavior.
3. fixes.md           - Barclays -> medical; "safety-net" mention -> remove/neutralize (no safety
                        nets in this course); keep the log+research+fix+AUDIT.md flow.
4. start-session.md   - Barclays -> medical-chatbot; SageMaker -> Colab if present.
5. resume.md          - gpt-4o -> OpenAI (model from manifest).
6. save-state.md      - gpt-4o, Barclays, safety-net -> OpenAI / medical / (drop safety-net).

Method: read each file, Edit only the residue lines (one file at a time, sequential). Do not blind
find/replace; review each hit in context (some may be legitimate, e.g. "no safety-net" prohibitions).

## Execution order (sequential, one tool call per block)
B first (quick, decided, low-risk), then A (the real work):
  1-6. Sweep the 6 support commands, one at a time (read -> edit per file).
  7.   Write adapted validate_notebooks.py to repo root.
  8.   Smoke-test the script: run `--help`; run syntax check on an existing notebooks/*.ipynb to
       confirm it loads and the argparse works (no real exercise/solution pair exists yet).
  9.   Flip the "script not yet ported" note in validate-notebooks.md.

## Verification
- `python3 validate_notebooks.py --help` works.
- `python3 validate_notebooks.py notebooks/Chapter2_Demo1_LLM.ipynb --type exercise` runs without
  crashing (it will report no teaching cells found / warnings - fine, it is an old flat notebook).
- grep the 6 support commands: no SageMaker / Barclays / gpt-4o residue remains (only negative
  mentions if any).
- validate-notebooks.md no longer says the script is unported.
