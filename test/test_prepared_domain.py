import hashlib
from pathlib import Path

import pytest

from trainlib.domains.prepared import ArtifactDomain, PreparedDomain


class BytesExample(PreparedDomain):
    calls = 0

    def prepare(self, preparation):
        type(self).calls += 1
        yield preparation["value"].encode()
        yield b"second resource"


def test_cache_hit_and_metadata_only_inventory(tmp_path, monkeypatch):
    BytesExample.calls = 0
    first = BytesExample(tmp_path, {"version": 1, "value": "one"})
    second = BytesExample(tmp_path, {"value": "one", "version": 1})
    assert BytesExample.calls == 1
    assert first.path == second.path
    assert not first.cache_hit and second.cache_hit

    read = Path.read_bytes

    def metadata_only(path):
        assert path.name == "manifest.json"
        return read(path)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_bytes", metadata_only)
        opened = ArtifactDomain(first.path, expected_digest=first.digest)
        assert len(opened) == 2
        assert list(opened) == [0, 1]
    assert opened[0] == b"one"
    assert (
        BytesExample(tmp_path, {"version": 2, "value": "one"}).key != first.key
    )


def test_resource_and_manifest_digests(tmp_path):
    domain = BytesExample(tmp_path, {"value": "one"})
    with pytest.raises(ValueError, match="Artifact digest mismatch"):
        ArtifactDomain(domain.path, expected_digest="0" * 64)
    assert (
        domain.digest
        == hashlib.sha256(
            (domain.path / "manifest.json").read_bytes()
        ).hexdigest()
    )
    (domain.path / "00000000.bin").write_bytes(b"two")

    # The inventory remains readable; content integrity is checked when read.
    reopened = ArtifactDomain(domain.path)
    assert len(reopened) == 2
    with pytest.raises(ValueError, match="resource digest mismatch"):
        reopened[0]
    with pytest.raises(KeyError):
        reopened[-1]


def test_failed_preparation_is_not_published(tmp_path):
    class Broken(PreparedDomain):
        def prepare(self, preparation):
            yield b"partial"
            raise RuntimeError("failed producer")

    with pytest.raises(RuntimeError, match="failed producer"):
        Broken(tmp_path, {})
    assert list(tmp_path.iterdir()) == []


def test_missing_explicit_artifact_is_not_generated(tmp_path):
    with pytest.raises(FileNotFoundError):
        ArtifactDomain(tmp_path / "missing")


def test_corrupt_cache_is_not_regenerated(tmp_path):
    domain = BytesExample(tmp_path, {"value": "one"})
    calls = BytesExample.calls
    (domain.path / "manifest.json").write_text('{"schema": 99}')
    with pytest.raises(ValueError, match="schema"):
        BytesExample(tmp_path, {"value": "one"})
    assert BytesExample.calls == calls
