import io
import tarfile
import zipfile

import pytest

from tools.check_distribution import check_distribution, check_distributions


def make_distribution(directory, kind, extra=(), include_package=True):
    path = directory / f"py6sigma-0.0.0.{kind}"
    prefix = "py6sigma-0.0.0/" if kind == "tar.gz" else ""
    package = "src/py6sigma/__init__.py" if prefix else "py6sigma/__init__.py"
    names = ([package] if include_package else ["metadata.txt"]) + list(extra)
    if kind == "whl":
        with zipfile.ZipFile(path, "w") as archive:
            for name in names:
                archive.writestr(prefix + name, b"fixture")
    else:
        with tarfile.open(path, "w:gz") as archive:
            for name in names:
                member = tarfile.TarInfo(prefix + name)
                member.size = len(b"fixture")
                archive.addfile(member, io.BytesIO(b"fixture"))
    return path


@pytest.mark.parametrize("kind", ["whl", "tar.gz"])
def test_distribution_check_accepts_package_without_private_paths(tmp_path, kind):
    check_distribution(make_distribution(tmp_path, kind))


@pytest.mark.parametrize("kind", ["whl", "tar.gz"])
@pytest.mark.parametrize("private", [
    "benchmarks/data.mwx", "docs/private.md", "examples/reference.png",
])
def test_distribution_check_rejects_private_content(tmp_path, kind, private):
    with pytest.raises(ValueError, match="private paths"):
        check_distribution(make_distribution(tmp_path, kind, [private]))


@pytest.mark.parametrize("kind", ["whl", "tar.gz"])
def test_distribution_check_rejects_missing_package(tmp_path, kind):
    with pytest.raises(ValueError, match="package is missing"):
        check_distribution(make_distribution(tmp_path, kind, include_package=False))


def test_distribution_directory_requires_both_formats_and_checks_every_archive(tmp_path):
    make_distribution(tmp_path, "whl")
    with pytest.raises(ValueError, match="both wheel and source"):
        check_distributions(tmp_path)
    make_distribution(tmp_path, "tar.gz")
    check_distributions(tmp_path)
    make_distribution(tmp_path, "tar.gz", ["benchmarks/data.mwx"])
    with pytest.raises(ValueError, match="private paths"):
        check_distributions(tmp_path)
