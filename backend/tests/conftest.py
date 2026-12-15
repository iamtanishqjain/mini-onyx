import pytest

from app.core import config


@pytest.fixture(autouse=True)
def restore_the_shared_settings_object():
    """Keep every module reading the same Settings instance.

    Reloading app.core.config rebinds config.settings while the services keep
    the object they imported, so a later monkeypatch on one is invisible to
    the other.
    """
    original = config.settings
    yield
    config.settings = original
