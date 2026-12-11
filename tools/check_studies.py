"""Check every studies/*/study.toml against the sessions it describes.

For each study:
  - every session directory exists and its TEMPLATE_COMMIT matches the
    harness commit in study.toml (prefix match, in case of a short hash);
  - where a session has a TEMPLATE_VERSION (newer trees), it equals the
    harness version in study.toml;
  - every session's import tag exists in this repository;
  - the study is listed in the root README.

A study with status "planned" and no harness commit or sessions yet is
checked only for its name and its README listing.

With --harness PATH (a teta-autoresearch checkout), also check that each
study's harness version tag resolves to its harness commit.

Usage:
  python3 tools/check_studies.py [--harness ~/repos/teta-autoresearch]

Needs Python 3.11+ (tomllib). Any study's pixi env works, e.g.
  pixi run --manifest-path studies/usrse26-domain-context/audit/pixi.toml \
    python tools/check_studies.py --harness ~/repos/teta-autoresearch

Exits non-zero on any failure.
"""

import argparse
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def git(repo: Path, *args: str) -> str | None:
    r = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True
    )
    return r.stdout.strip() if r.returncode == 0 else None


def check_study(manifest: Path, readme: str, harness: Path | None) -> list[str]:
    study_dir = manifest.parent
    rel = study_dir.relative_to(ROOT).as_posix()
    errors: list[str] = []
    cfg = tomllib.loads(manifest.read_text())

    name = cfg.get("study", {}).get("name")
    if name != study_dir.name:
        errors.append(f"study.name {name!r} does not match directory {study_dir.name!r}")

    if f"studies/{study_dir.name}" not in readme:
        errors.append(f"not listed in the root README (expected a link to {rel})")

    # A planned study has no sessions yet, and may not have its harness
    # release yet either: only its name and README listing can be checked.
    planned = cfg.get("study", {}).get("status") == "planned"
    h = cfg.get("harness", {})
    if planned and not h.get("commit") and not cfg.get("sessions"):
        return errors

    commit, version = h.get("commit", ""), h.get("version", "")
    if len(commit) != 40:
        errors.append(f"harness.commit must be a full 40-char hash, got {commit!r}")

    sessions = cfg.get("sessions", [])
    if not sessions:
        errors.append("no [[sessions]] listed")
    for s in sessions:
        d = study_dir / s["dir"]
        want = s.get("harness_commit", commit)
        if not d.is_dir():
            errors.append(f"session dir {s['dir']}/ missing")
            continue
        tc = d / "TEMPLATE_COMMIT"
        if not tc.is_file():
            errors.append(f"{s['dir']}/TEMPLATE_COMMIT missing")
        else:
            got = tc.read_text().strip()
            if len(got) < 7 or not want.startswith(got):
                errors.append(
                    f"{s['dir']}/TEMPLATE_COMMIT is {got}, study.toml says {want}"
                )
        # Trees made by teta-autoresearch after v0.2.0 also record the release tag.
        tv = d / "TEMPLATE_VERSION"
        want_v = s.get("harness_version", version)
        if tv.is_file() and tv.read_text().strip() != want_v:
            errors.append(
                f"{s['dir']}/TEMPLATE_VERSION is {tv.read_text().strip()}, "
                f"study.toml says {want_v}"
            )
        tag = s.get("import_tag")
        if tag and git(ROOT, "rev-parse", "--verify", "--quiet", f"refs/tags/{tag}") is None:
            errors.append(f"import tag {tag} not found (git fetch --tags?)")

    if harness is not None:
        if not version:
            errors.append("harness.version is empty")
        else:
            resolved = git(harness, "rev-parse", "--verify", "--quiet", f"{version}^{{commit}}")
            if resolved is None:
                errors.append(f"tag {version} not found in {harness}")
            elif resolved != commit:
                errors.append(f"tag {version} is {resolved}, study.toml says {commit}")

    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--harness", type=Path, help="teta-autoresearch checkout")
    args = ap.parse_args()
    harness = args.harness.expanduser() if args.harness else None

    readme = (ROOT / "README.md").read_text()
    manifests = sorted(ROOT.glob("studies/*/study.toml"))
    dirs = sorted(p for p in (ROOT / "studies").iterdir() if p.is_dir())
    failed = False
    for d in dirs:
        if not (d / "study.toml").is_file():
            print(f"FAIL {d.name}: no study.toml")
            failed = True
    for m in manifests:
        errors = check_study(m, readme, harness)
        print(f"{'FAIL' if errors else 'ok  '} {m.parent.name}")
        for e in errors:
            print(f"       - {e}")
        failed |= bool(errors)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
