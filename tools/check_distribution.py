"""Check built distributions for accidental inclusion of private work files."""

import argparse
import tarfile
import zipfile
from pathlib import Path, PurePosixPath


def check_distribution(path: Path) -> None:
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as wheel:
            names = wheel.namelist()
        contains_package = "py6sigma/__init__.py" in names
    elif path.name.endswith(".tar.gz"):
        with tarfile.open(path, "r:gz") as source:
            names = source.getnames()
        contains_package = any(
            name.endswith("/src/py6sigma/__init__.py") for name in names
        )
    else:
        raise ValueError(f"{path}: expected a .whl or .tar.gz distribution")

    forbidden = [
        name for name in names
        if {"benchmarks", "docs", "examples"}.intersection(
            PurePosixPath(name.replace("\\", "/")).parts
        )
    ]
    if forbidden:
        raise ValueError(f"{path}: private paths in distribution: {', '.join(forbidden)}")
    if not contains_package:
        raise ValueError(f"{path}: py6sigma package is missing from distribution")


def check_distributions(directory: Path) -> None:
    wheels = sorted(directory.glob("*.whl"))
    sources = sorted(directory.glob("*.tar.gz"))
    if not wheels or not sources:
        raise ValueError(f"{directory}: expected both wheel and source distributions")
    for path in [*wheels, *sources]:
        check_distribution(path)
        print(f"Checked {path.name}: package present, no private paths")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    arguments = parser.parse_args()
    check_distributions(arguments.directory)


if __name__ == "__main__":
    main()
