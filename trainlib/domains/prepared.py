"""
Domains for operations with indexed byte resources.

optionally prepared into an immutable disk cache.
"""

import os
import json
import hashlib
import tempfile
from abc import abstractmethod
from copy import deepcopy
from typing import Any
from pathlib import Path
from collections.abc import Mapping, Iterable, Iterator

from trainlib.domain import Domain


def _json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


class ArtifactDomain(Domain[int, bytes]):
    """
    Domain for indexed byte resources managed via a simple manifest.

    This is a simple domain for storing artifacts with provenance in mind. The
    key piece of content is a JSON manifest file, which contains paths to
    resource data (each having filenames with their content hashes) that are
    read and returned from URI requests. Along with manifest digest checks, the
    core aim here is to be able to produce an artifact (e.g., records for a
    dataset) once and notice if it gets altered.

    For instance, a pre-generated collection of samples might be produced
    during a training experiment, to be used across many runs or sessions.
    Across sessions, it's possible that another process may attempt to
    overwrite those samples (could be perfectly intentional), and this would
    invalidate subsequent tests we might be running to compare with runs on the
    samples before the overwrite. When the earlier runs have verified the
    resource and provide an expected digest for the samples they used (e.g., to
    an experiment config file), the subsequent runs can check that digest
    against the manifest content (or the individual resource digests, if they
    were overwritten directly w/o a manifest update) and a mismatch exception
    will be thrown.

    Note that this is not at all a "security" layer against intentional
    tampering; you could absolute overwrite recorded digests and replace
    everything that gets stored from, e.g., an Experiment, and all of the
    digest checks here would be happy. It's just a sanity check against
    accidentally changing data that we may want to keep constant across many
    sessions, and under normal dataset/experiment/etc operations across the
    ``trainlib`` package, the digest checks here will indicate if something
    changes.
    """

    def __init__(
        self, path: str | Path, expected_digest: str | None = None
    ) -> None:
        self.path = Path(path)
        content = (self.path / "manifest.json").read_bytes()
        self.digest = hashlib.sha256(content).hexdigest()
        if expected_digest is not None and self.digest != expected_digest:
            raise ValueError(f"Artifact digest mismatch: {self.path}")

        manifest = json.loads(content)
        if not isinstance(manifest, dict) or manifest.get("schema") != 1:
            raise ValueError("Unknown artifact manifest schema")

        resources = manifest.get("resources")
        if not isinstance(resources, list):
            raise ValueError("Artifact requires a resource index")

        for entry in resources:
            if (
                not isinstance(entry, dict)
                or type(entry.get("size")) is not int
                or entry["size"] < 0
                or not isinstance(entry.get("sha256"), str)
                or len(entry["sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in entry["sha256"])
            ):
                raise ValueError("Invalid artifact resource metadata")

        self._manifest = manifest

    @property
    def metadata(self) -> dict[str, Any]:
        return deepcopy(self._manifest)

    def __len__(self) -> int:
        return len(self._manifest["resources"])

    def __iter__(self) -> Iterator[int]:
        return iter(range(len(self)))

    def __getitem__(self, uri: int) -> bytes:
        if type(uri) is not int or not 0 <= uri < len(self):
            raise KeyError(uri)

        entry = self._manifest["resources"][uri]
        content = (self.path / f"{uri:08d}.bin").read_bytes()
        if (
            len(content) != entry["size"]
            or hashlib.sha256(content).hexdigest() != entry["sha256"]
        ):
            raise ValueError(
                f"Artifact resource digest mismatch: {self.path}, key {uri}"
            )

        return content

    def verify(self) -> None:
        """
        Check all resources now instead of waiting for individual reads.
        """

        for uri in self:
            self[uri]


class PreparedDomain(ArtifactDomain):
    """
    Resolve a cached, recipe-keyed artifact.

    Subclasses are expected to yield serialized resources from ``prepare``,
    operating on the core ``preparation`` config. The cache directory for the
    artifact storage is determined by the serialization of the JSON-compatible
    preparation config and the producer name (which get hashed).

    Writes to the artifact cache are managed explicitly by a lock, and are
    first handled first in a temporary directory.
    """

    def __init__(
        self, cache_dir: str | Path, preparation: Mapping[str, Any]
    ) -> None:
        recipe = json.loads(_json_bytes(dict(preparation)))
        identity = {
            "producer": f"{type(self).__module__}.{type(self).__qualname__}",
            "preparation": recipe,
        }
        self.key = hashlib.sha256(_json_bytes(identity)).hexdigest()

        root = Path(cache_dir)
        root.mkdir(parents=True, exist_ok=True)
        destination = root / self.key

        self.cache_hit = destination.exists()
        if not self.cache_hit:
            lock = root / f".{self.key}.lock"
            try:
                descriptor = os.open(
                    lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600
                )
            except FileExistsError as error:
                raise RuntimeError(
                    f"Artifact preparation already locked: {lock}"
                ) from error

            try:
                with os.fdopen(descriptor, "w") as stream:
                    stream.write(str(os.getpid()))

                if not destination.exists():
                    with tempfile.TemporaryDirectory(
                        dir=root, prefix=f".{self.key}."
                    ) as temporary:
                        staging = Path(temporary)
                        resources = []

                        for index, content in enumerate(
                            self.prepare(deepcopy(recipe))
                        ):
                            (staging / f"{index:08d}.bin").write_bytes(content)
                            resources.append(
                                {
                                    "size": len(content),
                                    "sha256": hashlib.sha256(
                                        content
                                    ).hexdigest(),
                                }
                            )

                        manifest = {
                            "schema": 1,
                            **identity,
                            "resources": resources,
                        }
                        (staging / "manifest.json").write_bytes(
                            _json_bytes(manifest)
                        )
                        staging.rename(destination)
                else:
                    self.cache_hit = True
            finally:
                lock.unlink()

        super().__init__(destination)

        if any(self._manifest.get(k) != v for k, v in identity.items()):
            raise ValueError(
                f"Artifact preparation identity mismatch: {destination}"
            )

    @abstractmethod
    def prepare(self, preparation: dict[str, Any]) -> Iterable[bytes]:
        """
        Produce all resource bytes.

        Note that this only invoked when an artifact is missing from the cache
        or expected location.
        """

        ...
