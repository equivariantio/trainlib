from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from trainlib import registry
from trainlib.registry import ClassRegistry


def test_listing_plugins_does_not_import_them_and_lookup_is_cached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = SimpleNamespace(name="first", load=Mock(return_value=dict))
    second = SimpleNamespace(name="second", load=Mock(return_value=list))
    discover = Mock(return_value=[first, second])
    monkeypatch.setattr(registry, "entry_points", discover)
    classes = ClassRegistry("example.classes", object, {"local": set})

    discover.assert_not_called()
    assert list(classes) == ["local", "first", "second"]
    first.load.assert_not_called()
    second.load.assert_not_called()

    plugin = classes["first"]
    assert plugin is dict
    assert classes["first"] is plugin
    discover.assert_called_once_with(group="example.classes")
    first.load.assert_called_once_with()
    second.load.assert_not_called()


def test_local_plugin_name_collision_is_rejected_before_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entry = SimpleNamespace(
        name="same", value="example:Plugin", dist=None, load=Mock()
    )
    monkeypatch.setattr(registry, "entry_points", Mock(return_value=[entry]))
    classes = ClassRegistry("example.classes", object, {"same": dict})

    with pytest.raises(
        ValueError, match=r"Duplicate example\.classes name 'same'"
    ):
        classes["same"]
    entry.load.assert_not_called()
