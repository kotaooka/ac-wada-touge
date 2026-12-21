import hashlib

import pytest

from wadatouge.assets import fetch


def test_good_file_is_saved_and_not_fetched_again(tmp_path):
    calls = []

    def get(url):
        calls.append(url)
        return b"data"

    md5 = hashlib.md5(b"data").hexdigest()
    path = fetch("https://example.test/a.jpg", tmp_path / "a.jpg", md5, get)
    fetch("https://example.test/a.jpg", tmp_path / "a.jpg", md5, get)
    assert path.read_bytes() == b"data" and len(calls) == 1


def test_network_failure_names_the_file_and_leaves_nothing(tmp_path):
    def get(url):
        raise OSError("no network")

    with pytest.raises(RuntimeError, match=r"a\.jpg"):
        fetch("https://example.test/a.jpg", tmp_path / "a.jpg", None, get, tries=2, wait=0)
    assert list(tmp_path.iterdir()) == []


def test_damaged_download_is_rejected(tmp_path):
    with pytest.raises(RuntimeError):
        fetch("https://example.test/a.jpg", tmp_path / "a.jpg", "0" * 32, lambda u: b"half", tries=2, wait=0)
    assert list(tmp_path.iterdir()) == []
