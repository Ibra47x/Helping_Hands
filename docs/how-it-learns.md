# How the local models learn (Dec 17 2026)

The goal: whatever you ask for, the answer you get is Claude-quality, every time. The local models (Qwen4-35B-A3B and
the smaller ones on llama.cpp, on your own GPU) do the token-heavy first draft of routine jobs. Claude checks every draft, fixes or redoes it
before anyone uses it, and then teaches the model, so the next job of that kind starts from everything learned so far.
Nothing starts over.

## The loop, as built now (local.py and harness.py, standard library only)

1. **A job comes in.** Claude picks the kind of job (`summarize`, `extract`, `rename-list`, `classify`, `condense`,
   `commit-message`, or `text` for anything free-form).
2. **The model gets the best start Claude can give it:**
   - that job type's rules file, in force (instructions plus every lesson so far)
   - the two most similar past answers that Claude passed or corrected, plus one hand-written example, as worked examples
   - a strict answer shape (JSON schema), which llama.cpp enforces token by token, so the answer always parses
3. **Python checks the answer before Claude sees it.** Every quote must be in the source, every number must be in the
   source, no item may be filed twice, file names must be safe and keep their extension, a total is added up by
   Python, never by the model. A failed check sends the answer back with the list of errors, up to three tries.
   After that the job goes straight to Claude (exit code 3).
4. **The model checks its own hardest call.** For summaries, each "decision" gets a second look: is it really a
   decision, or information (like the crew parking line in the trial notes)?
5. **Claude reviews it** (the review gate) and records the result: passed, fixed or redone. For fixed or redone,
   Claude must give the lesson (`--note`) and the answer actually delivered (`--corrected`).
6. **The correction becomes three things at once:** a worked example for future jobs, a test case, and a lesson owed.
   That job type will not run again until Claude has written the lesson into its rules, or recorded why the rules
   don't need to change.
7. **A rules change has to earn its place.** The new version is tested on every case of that job type. If any case
   that passed before now fails, or fewer pass, the change is refused and kept aside. Every adopted version is kept as
   its own file, with why it changed and which corrections taught it.
8. **Everything is logged** in Documents\Claude Archive\Local model log by default (set `LOCAL_MODEL_LOG` to move it) as JSON lines, an open format any tool can
   read. `local.py board` shows each job type over time (passed as written, fixed, redone) beside its rules versions
   and test scores.
9. **The cheapest model that has earned a job type does it.** A smaller model starts a job type once it passed 9 of
   its last 10 runs of it under the rules in force; a job it fails steps up to the main model, then to Claude.
10. **Less checking is earned, never given.** Spot checks start only after 20 passes in a row and a clean test run of
   the rules in force, with no lesson owed. One rejection sends it back to full checks. Free-form `text` jobs are
   always checked in full.

The test set ships with 11 cases (three trial jobs, including a parking line that is easy to mistake for a decision, and eight harder ones: a
logistics-only call, tentative wording, a missing value and a total row, an email in prose, near-duplicate names,
mail subjects, a pytest log, a zero-step commit). It grows by one case with every correction.

## Next stages

| Stage | What | Needs |
|---|---|---|
| Now | The loop above: rules, examples, schema, self-checks, review gate, test gate, scoreboard, router | Nothing new |
| 2. Rules that tune themselves | Claude proposes rules changes from the week's corrections in one batch and keeps the one that scores best on the test set | Nothing new |
| 3. Fine-tune (LoRA) | `local.py export-training` already writes every checked answer as training pairs. Once there are a few hundred, train a small adapter on them | A training package (for example Unsloth or PEFT with PyTorch), installed only when you choose to. A 35B mixture-of-experts model may not fit for training in 24 GB, so a dry run comes first; if it doesn't fit, train on a rented GPU or on a smaller model that the adapter then serves |
| 4. Keep only what wins | An adapter is used only if it beats the plain model on the whole test set with no case getting worse, the same gate as rules | Nothing new |

## Where it will fall short (honestly)

- It will get very good at routine, checkable jobs: pulling rows, listing decisions, naming files, condensing logs,
  sorting. Those are the jobs it is for.
- It will not match Claude on judgement: design choices, what matters in a messy thread, anything where being plausible
  and being right look the same. Those stay with Claude, and the job types are chosen so the model never gets them.
- Its quality on any given day is never assumed. Claude reviews every answer before you see it, so the bar for what
  you receive does not depend on the model. What the loop improves is how often the first draft is already right,
  which is what saves tokens.
