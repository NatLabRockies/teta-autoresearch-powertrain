# teta-autoresearch-powertrain

Experiment provenance for applying [`teta-autoresearch`](https://github.com/NatLabRockies/teta-autoresearch)
to vehicle powertrain energy modeling.

Each run of the harness is a **session**: an agent proposing, running and judging experiments in
its own tree, with every experiment recorded as a commit. Sessions are grouped into **studies**.
A study is one question, the sessions run to answer it, and any analysis or audit built on them.
Each study pins the `teta-autoresearch` version that produced its sessions, so a result can be
traced back to the exact harness that made it as the harness keeps changing.

## Studies

| study | question | sessions | teta-autoresearch | status |
| --- | --- | --- | --- | --- |
| [usrse26-domain-context](studies/usrse26-domain-context/README.md) | Without domain constraints, does the agent optimize metric shortcuts instead of deployable models? (US-RSE 2026 talk) | `unguided`, `domain-guided` | `v0.1.0` (`4cc0f77`) | complete |
| [bev-physics-study](studies/bev-physics-study/README.md) | Can the agent produce a model that passes physical-law checks, not just a low error? | `bev-aug31` | `v0.2.0` (`c4dcd72`) | complete |
| [powertrain-architecture](studies/powertrain-architecture/README.md) | Does each vehicle and powertrain need its own model architecture, or do architectures carry across them? | 8 planned, one per vehicle | `v0.4.0` (`3b2459b`) | planned |

## Layout

```
README.md                 this index
data/README.md            datasets used by studies (the data itself is never in a git repo)
tools/check_studies.py    checks every study.toml against its sessions and tags
studies/<study>/
  README.md               the study's question, setup and findings
  study.toml              harness version + commit, dataset checksum, sessions
  launch.toml             optional: the harness `study` runner's manifest, to create and start sessions
  overlay/                optional: files laid over every session's scaffold (contract, metrics, domain.md, ...)
  <session>/              imported session tree, with PROVENANCE.md and TEMPLATE_COMMIT
  ...                     study-level analysis or audit, e.g. audit/, img/
```

## Conventions

- **Sessions never run inside this repository.** Each runs in its own directory on Kestrel
  scratch (e.g. `/scratch/$USER/routee-autoresearch-runs/<session>`), not in home, since each tree
  holds a large pixi environment. It is imported once complete. The tree stays where it ran. Never add this repository as a remote inside a tree: that exposes every other session's
  history to it.
- **History is kept.** A session's commits are merged into this repository and tagged
  `import/<session-dir>-<session-tag>`. Its commits carry paths at the tree root, so read its
  history through the tag (`git log --oneline import/unguided-bev-aug25`), not with `git log <dir>`.
- **Version pin.** `teta-autoresearch` writes its own commit into each new tree's
  `TEMPLATE_COMMIT`, and in trees made after `v0.2.0` its release tag into `TEMPLATE_VERSION`. Releases
  are `vX.Y.Z` tags in teta-autoresearch. A study's `study.toml` records the release tag and full
  commit, and `tools/check_studies.py` checks them against every session's `TEMPLATE_COMMIT` and
  `TEMPLATE_VERSION`.
  Sessions in one study should share a harness version. If one must differ, give it a
  `harness_commit` in its `[[sessions]]` entry and say why in the study README.
- **Provenance per session.** Each imported tree gets a `PROVENANCE.md`. It records the scaffold
  commit, what the session was given, operator prompts, the dataset checksum, and the limits of
  what it shows.
- Raw session transcripts are committed verbatim through Git LFS, so cloning needs `git lfs`.
- **Images only when shown.** Commit a PNG only if a markdown file displays it, and put it in
  `studies/<study>/img/`. `.gitignore` ignores every other PNG under `studies/`, so figures a script
  can regenerate stay out of the repository.

## Adding a study

1. Tag the harness version you will use, if it is not tagged yet. Then scaffold each session from
   that tag (`new_tree.sh` warns if HEAD is not a tagged release and refuses a dirty template):
   ```bash
   git -C ~/repos/teta-autoresearch switch --detach v0.2.0
   ~/repos/teta-autoresearch/tools/new_tree.sh /scratch/$USER/routee-autoresearch-runs/<session-dir> --data ~/data/routee-bev
   ```
2. Run each session in its own directory, outside this repository.
3. Import each finished tree under the study folder, keeping its history:
   ```bash
   git remote add <session-dir>-src /scratch/$USER/routee-autoresearch-runs/<session-dir>
   git fetch <session-dir>-src main
   git merge -s ours --no-commit --allow-unrelated-histories <session-dir>-src/main
   git read-tree --prefix=studies/<study>/<session-dir>/ -u <session-dir>-src/main
   git commit -m "import <session-dir> (<session-tag>)"
   git tag -a import/<session-dir>-<session-tag> <session-dir>-src/main -m "..."
   ```
   Later re-syncs use `git merge -X subtree=studies/<study>/<session-dir> <session-dir>-src/main`.
4. Write `studies/<study>/study.toml` (copy an existing one), the study `README.md`, and a
   `PROVENANCE.md` per session. Add the study to the table above. If the study uses a new
   dataset, describe it in [data/README.md](data/README.md).
5. Check (needs Python 3.11+; any study's pixi env works):
   ```bash
   pixi run --manifest-path studies/usrse26-domain-context/audit/pixi.toml \
     python tools/check_studies.py --harness ~/repos/teta-autoresearch
   ```

## Acknowledgments

This software is built on the "autoresearch" software by github user karpathy available
[here](https://github.com/karpathy/autoresearch) and distributed under the MIT license.

## Metadata

NLR Software Record # SWR 26-090.
