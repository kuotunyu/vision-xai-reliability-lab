from pathlib import Path
from unittest.mock import patch

import pytest
from tools import verify_release as gate


def test_pr_history_requires_exact_merge_and_ordered_parents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = Path(".")
    base, head, merge = "1" * 40, "2" * 40, "3" * 40
    for key, value in {
        "GITHUB_EVENT_NAME": "pull_request",
        "GITHUB_REPOSITORY": gate.PROJECT,
        "GITHUB_BASE_REF": "main",
        "GITHUB_REF": "refs/pull/4/merge",
        "PR_BASE_SHA": base,
        "PR_HEAD_SHA": head,
        "GITHUB_SHA": merge,
    }.items():
        monkeypatch.setenv(key, value)
    with patch.object(gate, "_git", side_effect=["", merge, f"{base} {head}"]):
        assert gate._history_tips(root) == [base, head]
    for responses in [["", head], ["", merge, f"{head} {base}"], ["other"]]:
        with (
            patch.object(gate, "_git", side_effect=responses),
            pytest.raises(gate.VerificationError),
        ):
            gate._history_tips(root)
    monkeypatch.setenv("GITHUB_EVENT_NAME", "push")
    with patch.object(gate, "_git", return_value=""), pytest.raises(gate.VerificationError):
        gate._history_tips(root)


def test_squash_requires_signed_commit_and_matching_merged_pr() -> None:
    sha = "4" * 40
    record = {
        "sha": sha,
        "author": {"login": "kuotunyu"},
        "committer": {"login": "web-flow"},
        "commit": {"verification": {"verified": True}},
        "parents": [{}],
    }
    pr = {"merged": True, "base": {"ref": "main"}, "merge_commit_sha": sha}
    with patch.object(gate, "_github_record", side_effect=[record, pr]):
        assert gate._verified_squash(sha, "Update dependencies (#4)")
    bad_records: list[dict[str, object]] = [
        {"author": None},
        {"committer": {"login": "other"}},
        {"commit": {"verification": {"verified": False}}},
        {"parents": [{}, {}]},
    ]
    for bad in bad_records:
        with patch.object(gate, "_github_record", side_effect=[record | bad, pr]):
            assert not gate._verified_squash(sha, "Update dependencies (#4)")
    bad_pulls: list[dict[str, object]] = [
        {"merged": False},
        {"base": {"ref": "other"}},
        {"merge_commit_sha": "other"},
    ]
    for invalid in bad_pulls:
        with patch.object(gate, "_github_record", side_effect=[record, pr | invalid]):
            assert not gate._verified_squash(sha, "Update dependencies (#4)")
    assert not gate._verified_squash(sha, "No PR")


def test_only_original_release_tag_is_allowed() -> None:
    original = "refs/tags/v0.1.0 99162b66dfb1fb1b051a1f851f17a62ccb8c24ae"
    for tags in ["", original + "\n"]:
        with patch.object(gate, "_git", return_value=tags):
            gate._verify_release_tags(Path("."))
    for tags in [
        original[:-1] + "0",
        original.replace("v0.1.0", "v0.1.1"),
        original + "\n" + original.replace("v0.1.0", "extra"),
    ]:
        with patch.object(gate, "_git", return_value=tags), pytest.raises(gate.VerificationError):
            gate._verify_release_tags(Path("."))
