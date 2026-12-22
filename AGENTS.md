# AGENTS.md

This repository is public. It publishes the code under `kit/`, `README.md`, this file, and `results/`.

- Tracked files never carry people's names, emails, host names or addresses (write `RANK0_HOST`), personal paths, account ids, keys or tokens.
- Working notes (`docs/`), logs and raw captures (server logs, system snapshots, profiler traces) stay untracked, and `.gitignore` holds them. A new kind of private file gets its ignore line in the same change.
- Every number in `README.md` comes from a file under `results/`, and results are compact JSON, CSV or text that a reader can check it against.
- Speedups name their baseline: the run and the setup they divide by. Proxy-box speeds are relative only; they never stand for the Sparks.
- Commits use conventional subjects (`type(scope): what changed`), one logical change each.
