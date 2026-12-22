"""`naga skill`: the simulation-study guide and its folder (an Agent Skills folder), or a copy of the
engine's skills (the study guide and the PLC-emulation guide)."""
from __future__ import annotations

import argparse
import shutil
import sys
from importlib import resources
from pathlib import Path

from nagasim import study

# The study guide first: a bare `naga skill` prints its folder, which agents read as line one, then
# the guide itself, so reading it takes no second step (#2504, D2262).
SKILLS = ("simulation-study", "emulating-plc-logic-in-oip")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="naga skill",
        description="Show the simulation-study guide and the folder it is in, or copy the engine's skills so an "
                    "assistant that reads Agent Skills (a skills folder) can use them.")
    parser.add_argument("--copy", metavar="DIR",
                        help="copy " + " and ".join(SKILLS) + " into DIR (writes only there)")
    parser.add_argument("--force", action="store_true",
                        help="replace those folders in DIR if they exist")
    args = parser.parse_args(argv)
    if not args.copy:
        sys.stdout.write(f"{study.skill_dir()}\n"
                         "Copy it into an assistant's skills folder with: naga skill --copy DIR\n\n"
                         f"{study.skill_text().rstrip()}\n")
        return 0
    dests = [Path(args.copy) / name for name in SKILLS]
    # Refuse before writing anything, so a refusal never leaves half the skills replaced.
    existing = [d for d in dests if d.exists()]
    if existing and not args.force:
        sys.stderr.write(f"naga skill: {existing[0]} exists; use --force to replace it\n")
        return 1
    for name, dest in zip(SKILLS, dests):
        if dest.exists():
            shutil.rmtree(dest)
        with resources.as_file(resources.files("nagasim") / "skills" / name) as src:
            shutil.copytree(src, dest, ignore=shutil.ignore_patterns("__pycache__"))
        sys.stdout.write(f"{dest}\n")
    return 0