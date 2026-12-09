---
paths:
  - "benchmarks/**"
  - ".github/workflows/benchmark.yml"
  - "asv.conf.json"
---

# Benchmarks

- A benchmark here measures only the library's API or its artifacts against the production artifacts `alphauniverse.data.data()` reads. They also read the dataset those artifacts were built from, `ALPHAUNIVERSE_SOURCE_REPO`, as ground truth. One that also reads the website's code or artifacts belongs in `alphauniverse-web`.
- Benchmarks are grouped by library feature, one folder each; each file measures one cohesive set of things.
- A speed benchmark is an asv benchmark (`time_*`, `timeraw_*` for a cold load in a fresh process). asv runs them all, on the machine it starts on or on Modal through the `speed` entry point in `benchmarks/modal_app.py`, and writes its results to `results/`, which git ignores.
- A quality benchmark returns its measurements and logs them as a W&B run with its name as the job type. It runs on the machine it starts on, and on Modal through its own function and entry point in `benchmarks/modal_app.py`.
- Benchmark code never imports Modal.
- If the code under test needs artifacts the data directory or the volume does not hold yet, name the build steps that build them, in order, and wait for the user to ask for that build.
- A benchmark measures only the checked-out commit; it never compares with another version or a stored report.
- A benchmark calls the library's API and reads products through `alphauniverse.data.data()`. It does not copy library code to time or score its parts, and does not build inputs of its own (re-encoded or re-predicted galaxies, fixtures).
- A change expected to affect performance lists a benchmark run among the goals in its issue, and agreeing to the goals is the user asking for that run. Otherwise a benchmark run happens only when the user asks, started by hand, locally, with `modal run` or from the Benchmark workflow, never by a push, a pull request or a schedule.
- A pull request whose goals list a run posts the asv results or links the W&B run in a collapsed comment. It commits no results.
- A quality run records the commit, the dataset revision, the thread configuration, the CPU identity, and the peak memory and end-of-run resident split of the process that runs the measured work. Compare memory through `resident_anonymous_mib`: pages of memory-mapped files can be dropped and read again.
