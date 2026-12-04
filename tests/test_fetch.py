from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from fetch import _member, digest, members  # pyright: ignore[reportPrivateUsage]
from structures import REFERENCE


def _write_case(
    archive: zipfile.ZipFile,
    case: str,
    *,
    prefix: str = "",
    skip_label: str | None = None,
) -> None:
    archive.writestr(f"{prefix}{case}/ct.nii.gz", b"")
    for structure in REFERENCE:
        if structure.label == skip_label:
            continue
        archive.writestr(f"{prefix}{case}/segmentations/{structure.label}.nii.gz", b"")


def _build_zip(path: Path, *, prefix: str = "", skip_label: str | None = None) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        _write_case(archive, "s0001", prefix=prefix, skip_label=skip_label)
        _write_case(archive, "s0002", prefix=prefix)
    return path


def test_digest_matches_known_sha256_and_md5(tmp_path: Path) -> None:
    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"abc")

    assert digest(sample, "md5") == "900150983cd24fb0d6963f7d28e17f72"
    assert (
        digest(sample, "sha256")
        == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_members_returns_only_asked_for_case_files(tmp_path: Path) -> None:
    zip_path = _build_zip(tmp_path / "cases.zip")
    expected = {"s0001/ct.nii.gz"} | {
        f"s0001/segmentations/{structure.label}.nii.gz" for structure in REFERENCE
    }

    with zipfile.ZipFile(zip_path) as archive:
        found = members(archive, "s0001")

    assert len(found) == len(expected)
    assert set(found) == expected


def test_members_supports_top_level_folder(tmp_path: Path) -> None:
    zip_path = _build_zip(tmp_path / "prefixed.zip", prefix="dataset/")
    expected = {"dataset/s0001/ct.nii.gz"} | {
        f"dataset/s0001/segmentations/{structure.label}.nii.gz" for structure in REFERENCE
    }

    with zipfile.ZipFile(zip_path) as archive:
        found = members(archive, "s0001")

    assert len(found) == len(expected)
    assert set(found) == expected


def test_members_exits_when_segmentation_is_missing(tmp_path: Path) -> None:
    missing = REFERENCE[0].label
    zip_path = _build_zip(tmp_path / "incomplete.zip", skip_label=missing)

    with zipfile.ZipFile(zip_path) as archive:
        with pytest.raises(SystemExit, match="s0001"):
            members(archive, "s0001")


def test_member_finds_label_path(tmp_path: Path) -> None:
    zip_path = _build_zip(tmp_path / "cases.zip")
    label = REFERENCE[0].label

    with zipfile.ZipFile(zip_path) as archive:
        assert _member(archive, "s0002", label) == f"s0002/segmentations/{label}.nii.gz"
