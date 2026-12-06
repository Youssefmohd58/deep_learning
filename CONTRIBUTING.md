# How we work on this repo (Milestone 2)

In Milestone 1 each member worked on a personal branch for weeks. At the end, the branches
had different layouts and function names, could not be merged cleanly, and failed when
combined. These rules exist so that never happens again: **small pieces, merged into `main`
often, each one tested.**

## The five rules

1. **`main` always works.** Nobody pushes to `main` directly. Every change goes through a
   pull request (PR) that passes the automatic tests and is approved by one other member.
2. **One branch per task, not per person.** Name it `m2/<task-number>-<short-name>`, for
   example `m2/1.3-vocabulary` or `m2/3.2-lstm-decoder`. A branch lives 1-3 days, then it is
   merged and deleted.
3. **Fill in the agreed interfaces; don't rename them.** `src/colorization/` and
   `src/captioning/` already contain every file, function name, argument and shape we agreed
   on. Each file says who owns it. If you need to change an interface, say so in the team
   chat first, because someone else is coding against it.
4. **Every PR has tests that run in seconds on fake data.** `tests/test_milestone2_contracts.py`
   already checks the agreed shapes; it skips a function until you implement it, then runs it.
   Add your own tests too. No GPU, dataset download or checkpoint may be needed by a test.
5. **Only code goes in git.** Never commit checkpoints, cached features, datasets or
   `mlflow.db` (they are in `.gitignore`); share them through the team Drive folder. If you
   add a Python package, add it to `requirements.txt` in the same PR.

## Daily routine (PowerShell)

Start of the day: get the latest `main`, then make or update your task branch.

```powershell
git switch main
git pull
git switch -c m2/1.3-vocabulary        # new task; for an existing branch: git switch m2/1.3-vocabulary, then git merge main
```

While working: commit small steps with clear messages.

```powershell
git add src/captioning/vocab.py tests/test_vocab.py
git commit -m "Vocabulary: build from training captions with min_freq 5"
```

Before pushing: run the tests. Everything must pass ('s' = skipped stub, that's fine).

```powershell
python -m pytest -q
```

Push and open a PR (the same day, or the next at the latest):

```powershell
git push -u origin m2/1.3-vocabulary
```

Then on GitHub: **Compare & pull request**, fill in the template, and ask a teammate to review.

## Reviewing a teammate's PR (10 minutes)

- The **tests** check is green.
- The PR touches only that task's files (plus `requirements.txt` or configs if needed).
- No checkpoints, features, datasets or `mlflow.db` in the file list.
- You understand what it does well enough to explain it in the discussion.

Approve, then the author clicks **Squash and merge** and **Delete branch**.

## If git says there is a conflict

It means `main` changed the same lines you changed. On your branch:

```powershell
git merge main
```

Open each file git lists, keep the right lines between `<<<<<<<` and `>>>>>>>`, delete the
markers, then:

```powershell
python -m pytest -q
git add <the files you fixed>
git commit
git push
```

If you are unsure, ask the person who wrote the other side before choosing.
Never use `git push --force` on a branch someone else uses.

## Who runs what

- Member 2 (RTX 5060) runs every GPU job **from `main`**, after `git pull`: colourisation
  training and all of Member 3's captioning commands. Code that is not merged is not run.
- Member 3 hands over captioning jobs as one CLI command plus a config in `configs/`, already
  checked by the tests on tiny fake data.
- Member 2 shares `mlflow.db`, logs and checkpoints through Drive, never through git.

## Module owners

| Area | Files | Owner |
| --- | --- | --- |
| Colourisation data | `src/colorization/data.py` | Member 1 |
| Typo map, vocabulary, caption dataset | `src/captioning/typos.py`, `vocab.py`, `dataset.py` | Member 1 |
| Metrics | `src/evaluation/generation_metrics.py` | Member 1 |
| U-Net, colorize, training | `src/colorization/model.py`, `train.py`, `configs/colorization.yaml` | Member 2 |
| Feature caching, decoders, generation, training | `src/captioning/features.py`, `decoder.py`, `generate.py`, `train.py`, `configs/caption.yaml` | Member 3 |
| CLI (`--task colorization`, `--task caption`) | `src/cli.py` | Member 3 |
