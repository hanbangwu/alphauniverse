---
paths:
  - "benchmarks/**"
  - "docs/dev/benchmarks.rst"
  - "docs/benchmarks/**"
  - "docs/benchmark_plots.py"
---

# Benchmarks

- A benchmark here measures only the library's API or its artifacts against the production artifacts in `ALPHAUNIVERSE_DATA_DIR`. It runs on the machine it starts on and never depends on Modal or the environment. One that also reads the website's code or artifacts belongs in `alphauniverse-web`.
- If the code under test needs artifacts the data directory does not hold yet, name the build steps that build them, in order, and wait for the user to ask for that build.
- `search_performance` times the `search()` stages of the checked-out commit, and the stored report's best version when its code differs, on one machine, so they compare on the same host. Compare versions only within one report, and loads only round by round, since they depend on which version loaded the artifacts first.
- Each version's subprocess calls that version's `stages(runs)`, so its name, its first argument and the `total_p50_ms` it returns stay as they are.
- A change expected to affect performance lists a benchmark run among the goals in its issue, and agreeing to the goals is the user asking for that run. Otherwise a benchmark run happens only when the user asks, started by hand, never by a push, a pull request or a schedule.
- A pull request whose goals list a run posts the comparison of its versions in the description and the report in a collapsed comment. It commits no report. After a round of such pull requests, one docs pull request reruns the scripts on `main` and replaces the reports.
- A run's report records the commits, the dataset revision, the thread configuration, the CPU identity, the date, and the peak memory and end-of-run resident split of the process that runs the measured work.
- Compare memory through `resident_anonymous_mib`: pages of memory-mapped files can be dropped and read again.
- `docs/dev/benchmarks.rst` draws every figure from the reports in `docs/benchmarks/` when the docs build, and names each report's commit and date; it never types a figure. It does not show figures from code that no longer exists.
- Committing a report is the only step that updates the page: each script's plot, a function in `docs/benchmark_plots.py` that `docs/dev/benchmarks.rst` calls, reads only its report's keys and shows whatever the report holds. A change to a script that renames or drops a key its plot reads updates the plot in the same pull request, and the docs build in CI checks it against the committed report.
