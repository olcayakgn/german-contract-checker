# Contract Checker

A local-first Streamlit app that reads a German residential tenancy contract or employment
contract (PDF, scan or image), removes personal data on your machine, and lets an AI agent
check each clause against the actual text of German statutes and selected court decisions,
and nothing else. Built on the Sprint 2 project (RAG and tool
calling) developed into the Sprint 3 project (an agent built with LangGraph).

## What it does

1. **Upload** a PDF, an image file. Text is rebuilt from glyph geometry
   (PyMuPDF) or OCR (Tesseract, German), then split into clauses (`§ 1`, `§ 2`, …).
2. **Redact locally.** Presidio + spaCy `de_core_news_lg` + German regex recognizers replace
   names, addresses, postcodes, IBANs, phone numbers, e-mails, birth dates, companies and
   ID numbers with stable placeholders (`[PERSON_1]`, `[ADRESSE_2]`). Amounts, dates and
   durations stay, because the legal check needs them. You see the result and approve it
   before anything leaves the machine. A visually redacted copy of the PDF is produced too.
3. **Analyse.** Only the redacted clause text goes to a model via OpenRouter. The agent
   first plans (which contract type is this, which clauses are purely descriptive), then
   checks the clauses in parallel: it searches the statutes, fetches provisions, runs
   calculators, may search court decisions, may ask you for a missing fact, and records one
   finding per clause (*compliant*, *questionable*, *likely_invalid* or *no_basis*), each
   with a verbatim quote from its source. A last pass looks for clauses that interact.
4. **React to the result.** Mark a finding as wrong (the note is remembered for similar
   clauses in later contracts), and have a letter to the other party drafted from the
   findings you select. You approve or edit the draft; nothing is sent.
5. **Document view.** The redacted pages are shown with each clause highlighted in its
   verdict colour; hover for the short reason, click to open the full analysis.
6. **Ask.** A chat over the analysed contract with the same grounding rules.
7. **Memory.** A page that shows and deletes what the app keeps across contracts: your
   settings, short summaries of past analyses, and your feedback.

## What changed in Sprint 3

Sprint 2 was a fixed loop: one clause, one model conversation with tools, repeat. Sprint 3
turns it into an agent that decides what to do next, while the rule "the model's only
source of law is what the tools return" stays enforced in code.

| Area | Sprint 2 | Sprint 3 |
|---|---|---|
| Control flow | A Python `for` loop per clause | LangGraph graphs with explicit state: a contract graph (plan → parallel clauses → whole-contract check) around a clause graph (model ⇄ tools) |
| Planning | None | Triage detects the contract type and sets descriptive clauses aside |
| Speed | One clause at a time | Four clauses at a time, within one shared budget |
| Short-term memory | None; closing the app lost the run | SQLite checkpoints: a run resumes where it stopped; chat history survives a restart |
| Human in the loop | None | The agent can ask for a missing fact; you can mark findings as wrong; the letter waits for approval |
| Law sources | Selected sections of six tenancy statutes | Whole statutes with a search focus, plus headnotes of federal court decisions as a second source |
| Contract types | Tenancy | Tenancy and employment, with separate statutes, calculators and prompt wording |
| Long-term memory | None | Settings, summaries of past contracts, and feedback that reaches later analyses |
| Action | None | A letter to the other party, drafted from the findings |
| Observability | Request log in developer mode | Optional Langfuse tracing; an evaluation report (`make eval`) |

the measured results are in
[`docs/EVALUATION.md`](docs/EVALUATION.md).

## Why the model cannot make law up

Grounding is enforced in code, not just requested in the prompt:

- The only source of law is the tool set. Statutes are downloaded whole from
  gesetze-im-internet.de: for tenancy the BGB, BetrKV, HeizkostenV, WoFlV, WiStrG and
  WoVermRG; for employment the BGB, KSchG, TzBfG, ArbZG, BUrlG, MiLoG with its wage
  regulations, NachwG, EntgFG, AGG and GewO. They are parsed per paragraph, embedded with
  `BAAI/bge-m3` into a local ChromaDB and indexed with BM25; queries use both
  (reciprocal-rank fusion) plus a contract→statute synonym table. Search looks at the part
  of each statute that matters for the contract type; any section can be fetched by number.
- Court decisions are a second, separate source: headnotes of Federal Court of Justice
  decisions on tenancy and Federal Labour Court decisions on standard contract terms, from
  rechtsprechung-im-internet.de (2010 onward).
- `record_finding` rejects any finding whose source ids were not returned by a tool in that
  run, or whose quote is not found word for word in the cited source. It also rejects
  *likely_invalid* when the finding rests only on the control of standard terms
  (§§ 305–310 BGB) or only on court decisions: those support *questionable* at most.
- Clauses that fix a figure (deposit, notice period, probation, holiday, wage) cannot be
  recorded until the matching calculator has run. The calculators read their figures from
  the statute text, not from constants.
- A clause that ends without a verified finding is shown as *no_basis* and its summary is
  marked unverified.
- What you type (answers, feedback, change requests for the letter) is treated as data: it
  is scanned for instructions, redacted, and cannot change these rules.

The tools: `search_law`, `get_provision`, `list_indexed_laws`, `search_case_law`,
`get_decision`, `record_finding`, `ask_user`, and the calculators (`check_deposit_limit`,
`statutory_notice_period` for tenancy; `employment_notice_period`,
`check_probation_period`, `minimum_holiday_entitlement`, `check_minimum_wage` for
employment).

## Security

Contract text is wrapped in data tags and treated as data; an injection scanner flags
instructions hidden in documents or questions; a canary token and a shingle check catch
system-prompt leaks in model output; size, page, clause, turn and token budgets are
enforced, also when clauses run in parallel; Streamlit binds to localhost only. Original
personal data never leaves the machine and is never written to disk: saved sessions, the
long-term memory and (if switched on) traces hold redacted text only.

## Your OpenRouter API key (required)

The analysis and the chat call a language model through [OpenRouter](https://openrouter.ai).
You need your own key; it is **not** included in this repository.

1. Create an account at <https://openrouter.ai>, add some credit, and create a key under
   <https://openrouter.ai/keys> (it starts with `sk-or-`).
2. In the project folder, copy `.env.example` to a new file called `.env`
   (macOS/Linux: `cp .env.example .env`, Windows: `copy .env.example .env`).
3. Open `.env` in a text editor and replace the placeholder:

   ```
   OPENROUTER_API_KEY=sk-or-v1-your-key-here
   ```

   Optionally set `OPENROUTER_MODEL` to any model id from <https://openrouter.ai/models>.
4. Restart the app after changing `.env`.

`.env` is listed in `.gitignore` and must never be committed — it holds your private key.

## Setup

All platforms need Python 3.11–3.13 (uv installs it automatically if missing),
[uv](https://docs.astral.sh/uv/), and Tesseract OCR with German language data (only used
for scans and images; PDFs with a text layer work without it). The first `uv sync`
downloads about 1–2 GB (PyTorch, the spaCy German model); the first `make index`
downloads the `bge-m3` embedding model (~2 GB) and takes about seven minutes on an Apple
Silicon laptop, because whole statutes are embedded for two contract types.

### macOS

```bash
brew install tesseract tesseract-lang   # OCR + German language data
make setup      # venv, dependencies, spaCy German model   (or double-click start.command)
cp .env.example .env   # then add your OPENROUTER_API_KEY (see above)
make laws       # download and parse the statutes (tenancy and employment)
make caselaw    # download court decisions since 2010 (about 8,000 small files, optional)
make index      # build the local indexes (first run downloads bge-m3)
make doctor     # check tesseract, models, key, corpus, index
make run        # open the app
```

`start.command` does all of the above in one go (macOS only, uses Homebrew).

### Linux

```bash
# Tesseract + German data, and make
sudo apt install tesseract-ocr tesseract-ocr-deu make         # Debian / Ubuntu
# sudo dnf install tesseract tesseract-langpack-deu make      # Fedora
# sudo pacman -S tesseract tesseract-data-deu make            # Arch

curl -LsSf https://astral.sh/uv/install.sh | sh   # install uv, then open a new terminal

make setup
cp .env.example .env   # then add your OPENROUTER_API_KEY (see above)
make laws
make index
make doctor
make run
```

### Windows

Windows has no `make` by default, so run the underlying commands directly in PowerShell.

1. **Install uv:**

   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

   Close and reopen PowerShell afterwards.
2. **Install Tesseract:** download the installer from
   <https://github.com/UB-Mannheim/tesseract/wiki>. During setup, open
   *Additional language data* and tick **German**. Tesseract is usually not added to `PATH`,
   so add this line to your `.env`:

   ```
   TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe
   ```
3. **Install and run** (from the project folder):

   ```powershell
   uv sync --extra dev                          # = make setup
   copy .env.example .env                       # then add your OPENROUTER_API_KEY
   uv run python scripts/download_laws.py       # = make laws
   uv run python scripts/build_index.py         # = make index
   uv run python -m contract_checker.doctor     # = make doctor
   uv run streamlit run app.py                  # = make run
   ```

### Other commands

`make analyze` (end-to-end run on the sample contract, writes `data/samples/*.analysis.json`;
pass another file with `uv run python scripts/analyze_sample.py path/to/contract.pdf`),
`make eval` (runs the labelled clauses through the agent and writes `docs/EVALUATION.md`),
`make eval-contracts` (runs 16 composed employment contracts through the whole pipeline and
writes `docs/EVALUATION_CONTRACTS.md`; about 2.50 USD),
`make samples` (regenerates the fictional sample contracts), `make test`, `make lint`,
`make audit`. `make analyze` and `make eval` call the model and cost a few cents. On
Windows use the matching line from the `Makefile` with `uv run …`.

### Optional: tracing with Langfuse

Off by default. To see every step of a run (nodes, model calls, tool results, timings) in
[Langfuse](https://langfuse.com), install the extra with `uv sync --extra dev --extra tracing`
and set `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` in `.env` (plus `LANGFUSE_HOST` for
a self-hosted server). Only redacted text is traced.

## How to use it — walkthrough with the sample contract

The repository ships one fictional contract, `data/samples/sample_mietvertrag.pdf` — a
three-page German sublease (*Untermietvertrag*) with placeholder names such as
"Max Mustermann". Use it for your first run.

1. **Start the app** with `make run` (Windows: `uv run streamlit run app.py`). Your browser
   opens <http://localhost:8501>. The steps are along the top: *1 · Upload*,
   *2 · Redaction*, *3 · Analysis*, *4 · Document*, *5 · Ask*. A short guide opens on each
   new session. Click through it or press *Skip guide*, and reopen it any time with
   **Show guide** in the sidebar. The sidebar also has the **AI model** picker, which lists
   five tool-capable models from OpenRouter with their prices. The session's token usage
   and cost are shown top right.

2. **Upload** (*1 · Upload*)
   - Click **Browse files** and pick `data/samples/sample_mietvertrag.pdf`.
   - Click **Extract text**. You should see *"9 clauses found"*: a preamble plus § 1 *Mietsache*
     through § 8 *Schlussbestimmungen*.
   - Check the clause list and the security-scan line. *Show the text we read* lets you
     check what was extracted. Nothing has left your computer yet.
   - Click **Continue to redaction →**.

3. **Redaction** (*2 · Redaction*)
   - Keep the default data types, or add or remove some. Anything the detector missed
     (for example a company name) can go into *Additional terms to redact*, comma-separated.
   - Click **Redact locally**.
   - The *What was replaced* table shows each original value and its placeholder, e.g.
     `Max Mustermann → [PERSON_1]`. It stays on your computer. Below it is the redacted text
     of every clause. That is all the AI model will ever see.
   - If a *Possible leaks* warning appears, add the value under *Additional terms* and redact
     again.
   - Optional: scroll down to *Redacted document* and click **Create redacted PDF**, then
     **Download redacted PDF**, for a blacked-out copy of the file.
   - Click **Approve redaction and continue**.

4. **Analysis** (*3 · Analysis*)
   - All clauses except the preamble are pre-selected. Click **Analyse selected clauses**.
     The agent first plans, then checks four clauses at a time; a contract of this size
     takes under a minute.
   - If the agent needs a fact the contract does not state (for example when the tenancy
     started), a card asks you for it. Answer, or click **I don't know**.
   - If you close the app in the middle, open the same contract again and click
     **Continue the saved analysis**.
   - A summary row counts the clauses per verdict:

     | Verdict | Meaning |
     |---|---|
     | 🔴 Likely invalid | A statute clearly contradicts the clause. |
     | 🟠 Questionable | The clause may disadvantage you; a lawyer should look at it. |
     | 🟢 Compliant | Consistent with the cited statute. |
     | ⚪ No basis in indexed statutes | The sources say nothing on this; no guess is made. |

   - *Whole contract* at the top reports clauses that interact. Each clause below opens to
     show the clause text, the verdict, the cited source (expand it to read the statute, or
     the court decision with its date and file number), a verbatim quote and the reasoning.
   - **This is wrong** under a finding lets you disagree, with an optional comment. The
     finding stays visible but no longer decides the clause's verdict.
   - **Letter to the other party**, below the results: choose the findings, click
     **Draft a letter**, edit the draft or ask for a rewrite, then **Approve this letter**
     and copy or download it. Nothing is sent.
   - **Download report** saves the findings as a JSON file.

5. **Document** (*4 · Document*)
   - Shows the redacted pages with each clause highlighted in its verdict colour.
   - Hover a clause for the short reason. Click it to jump to its full analysis.

6. **Ask** (*5 · Ask*)
   - Ask questions about the contract in English or German, e.g.
     *"Welche Klauseln benachteiligen den Untermieter am stärksten?"* or
     *"Is the notice period in § 6 allowed?"*.
   - Answers cite their sources. If the statutes don't cover the question, the answer says
     so.

7. **Memory**
   - Set the language of the explanations and your side of the contract, and see or delete
     the summaries of past contracts and your feedback.

To try an employment contract, run `make samples` and upload
`data/samples/sample_arbeitsvertrag.pdf`: the agent detects the type and switches to the
employment statutes and calculators. To check your own contract, go back to *1 · Upload*
and upload a PDF, a scan or a photo of it. Scans need Tesseract. The **Developer mode** switch in the sidebar shows technical
details (environment checks, token usage, tool traces, raw requests); keep it off for
normal use.

## Project layout

```
app.py                      Streamlit UI (Upload · Redaction · Analysis · Document · Ask · Memory)
contract_checker/
  ingest/                   statute and court-decision download, parsers, corpus files
  rag/                      chunking, embeddings, Chroma store, BM25, hybrid retriever
  intake/                   PDF/OCR text extraction, clause segmentation, page layout
  redact/                   Presidio engine, German recognizers, visual PDF redaction
  analysis/
    graph.py                the clause graph and the contract graph (LangGraph)
    agent.py                prompts and the ClauseAnalyzer that runs the graphs
    triage.py               planning step: contract type, descriptive clauses
    tools.py, calculators.py  the tools and the grounding checks
    profiles.py             what differs between tenancy and employment
    sessions.py             short-term memory (checkpoints)
    chat.py, letter.py      follow-up chat; letter draft with approval
  memory.py                 long-term memory (settings, past contracts, feedback)
  tracing.py                optional Langfuse tracing
  safety/                   injection scanner, output guard, limits and budget
  ui/                       document viewer, guide, memory page, letter panel
scripts/                    download_laws, download_caselaw, build_index, analyze_sample, evaluate
tests/                      197 tests (pytest); offline via a scripted model and small corpora
docs/                       DECISIONS, ARCHITECTURE, EVALUATION, REVIEW_QA, TECHNICAL_NOTES
```

## Known limitations and next steps

What it cannot do, stated plainly:

- **On realistic employment contracts it misses most problems.** Sixteen contracts composed
  from a lawyer-annotated dataset (`docs/EVALUATION_CONTRACTS.md`) gave: 5 of 26 void
  sections flagged, 4 of 18 unfair ones, and 16 false alarms on 133 valid sections. The
  26-of-26 score on the project's own clause set (`docs/EVALUATION.md`) does not carry over.
  Most missed problems rest on case law or on subjects the model did not search for, and
  triage wrongly set aside final-provision sections that contained void form clauses.
- **It is not legal advice and has not been checked by a lawyer.** The evaluation set was
  labelled from the statute text by the developer's AI assistant. A real deployment would
  need a lawyer to label a test set and to review the prompts.
- **Case law is thin.** Only decisions from 2010 on that have headnotes are indexed, and only
  their headnotes. Older leading cases are missing, and the agent cannot tell whether a
  decision has since been overturned. A decision alone never gives *likely_invalid*.
- **The model can still reason badly inside the rules.** The code checks that a quote is
  real and comes from a source a tool returned. It does not check that the quote supports
  the conclusion. In a real run one finding called a two-week notice period for the employer
  "allowed" while flagging the same clause for another reason.
- **Triage can skip a clause.** A clause wrongly classed as descriptive gets no check. It is
  shown as not checked, but there is no button to check just that one.
- **The whole-contract check is the weakest step.** With the tested model it tends to repeat
  the single-clause findings instead of finding real interactions.
- **Feedback matching is by shared words.** A clause that says the same thing in different
  words gets no past feedback.
- **Only tenancy and employment contracts.** Everything else is reported as unsupported.
- **Tracing was built and tested with a stand-in recorder, not against a Langfuse server.**
  No account or self-hosted instance was available during development.
- **Redaction is tuned for German contracts**; unusual layouts or name spellings can slip
  through. The leak check and the manual terms field exist for that, and the app refuses to
  send text in which the leak check finds something.
- **Saved sessions grow** with every step of every clause and are only removed when deleted
  in the app. A session saved before a change to the graph may not resume.

Next steps, in the order they would pay off: a lawyer-labelled evaluation set with real
(redacted) contracts; indexing reasoning passages of decisions with a currency check; a
re-ranking step so plain search finds the right provision more often than 20 of 24; a
"check this clause again" button; replacing word overlap in the feedback memory by
embeddings.

See [`docs/TECHNICAL_NOTES.md`](docs/TECHNICAL_NOTES.md) for the intake, redaction and
retrieval design from Sprint 2, which Sprint 3 kept.
