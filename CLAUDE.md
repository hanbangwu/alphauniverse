# CLAUDE.md

## Layout

This repository is the `alphauniverse` library. The website is built on it in `alphauniverse-web`.

| Path                 | Description                                            |
| -------------------- | ------------------------------------------------------ |
| `src/alphauniverse/` | Library: search, predictions and the build of its data |
| `scripts/`           | Dataset build                                          |
| `benchmarks/`        | Benchmarks of the library, run locally                 |
| `tests/`             | pytest suite                                           |
| `docs/`              | Sphinx documentation and benchmark reports             |

## Commands

### Library

```sh
uv run --group build pytest                                   # tests
uv run ruff check src benchmarks scripts tests modal_app.py   # lint
uv run ruff format src benchmarks scripts tests modal_app.py  # format
```

### Benchmarks

```sh
uv run --group build python -m benchmarks.search.search_performance            # time similarity search
uv run --group build python -m benchmarks.search.search_quality                # measure similarity search
uv run --group build python -m benchmarks.query_maps.query_map_performance     # time query maps
uv run --group build python -m benchmarks.mode_search.mode_search_performance  # time whole-mode search
uv run --group build python -m benchmarks.mode_search.token_embedding_quality  # measure token embeddings
uv run --group build python -m benchmarks.mode_search.retrieval_quality        # measure retrieval from partial data
uv run --group build python -m benchmarks.predictions.aion_prediction_quality  # measure AION predictions against data
uv run --group build python -m benchmarks.predictions.compression_quality      # measure prediction storage
uv run --group build python -m benchmarks.text_search.text_search_quality      # measure text search
uv run --group build python -m benchmarks.text_search.text_search_performance  # time text search
uv run --group build modal run -m benchmarks.modal_app::<benchmark>            # run one on Modal
```

### Docs

```sh
uv run --group docs make -C docs html
```

## Rules

### Working

- Make the least amount of change while maintaining quality.
- Change only what the task requires. Report unrelated problems you notice instead of fixing them.
- When unsure, ask before editing: a new file, a new library, leanness versus performance.
- Ask when rules conflict.
- Regenerate generated files (`uv.lock`, etc) with their commands, not by hand.
- Always read documentation. Use library APIs as their documentation intends.
- Keep names (for methods, variables, etc) human-readable.
- Leave parameters at their defaults unless there is a significant reason not to.
- One purpose per function, one group of functions per file. Add a helper only when a function is too long or the helper is reused.
- No no-ops: passing a parameter its default, redeclaring a type a value already has, or guarding a case that cannot happen. Typing constants is fine.
- No hand-rolling: if appropriate, use library rather than writing our own code.
- No linter-ignore rules, except excluding generated or vendored paths and settings a tool's documentation recommends.
- Code shared with `alphauniverse-web` is exported by the library for the website to import, or kept as a separate copy in each repository.
- Library code should not contain code that only tests and benchmarks use. This rule applies even at the expense of performance. A build's own diagnostics (_e.g._ Weights & Biases logging) remain part of the library as appropriate. A test or benchmark should conform to and act on the library's behavior, never the other way around.

### Modal

- Run things on Modal only with user permission.

### Git

- Branch every PR from `main`.
- Never autonomously commit to `main`.
- One logical change per branch. Note that modifications in a large number of lines might be just one logical change and vice versa.
- Never force-push, rebase, or reset a branch.
- Commit messages are short and semicolon-delimited. They also need not list every change.
- The commit author is the human who runs the session with a `Co-Authored-By` trailer for Claude.

### PRs

- A pull request is a series of commits, one small goal each. Implement them, then stop while it is a draft. List choices made along the way under "Decisions".
- Before opening, run `/simplify`, then `/code-review`, and fix what they find.
- Ensure docs are updated after changes in the same PR as the changes.
- The PR comment follows: which issue (if any), description of the changes (mixed with decisions made along the way). Update it accordingly if needed.

### Claude

- Autonomous Claude PRs stay draft until a human intervenes.
- Declare anything that is written by Claude only as being from Claude.
- Monitor comments from open PRs and issues.
- In an emergency (production down, a secret exposed), comment first and put the fix in a new PR.
- Do not create your own GitHub PR or issue tags.

## Documentation

- The documentation is both for the user to read and serves as internal documentation (readable by the public, but contains details on specific implementations and behind-the-scenes processes, decisions, and assumptions).
- State only measured figures, or figures computed from them with the computation shown and consistent units.
- Only use the full dataset to measure production behavior.
- Do not mix figures from different machines or thread layouts in the same table.

## Writing

- Spartan: what is true now, in the fewest words that stay exact. No restatement, hedges, needless background or lists of what did not change.
- Literal over metaphor: "a parameter worth varying", not "a dial worth turning".
- No em dashes.
- American spelling everywhere.
