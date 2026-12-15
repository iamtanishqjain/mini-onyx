import pytest

from app.core import config


@pytest.fixture(autouse=True)
def restore_the_shared_settings_object():
    """Keep every module reading the same Settings instance.

    A test that reloads app.core.config rebinds config.settings, while the
    services keep the object they imported, so a later
    monkeypatch.setattr(config.settings, ...) writes to one and the code
    reads the other. Four tests in test_ollama_service.py fail that way
    depending on which files are run, and a RAGService built after the swap
    saves to the configured store instead of its tmp_path: running
    test_settings_validation.py and test_collection_names.py together left
    two collection files in chroma_db and still reported 47 passed.
    """
    original = config.settings
    yield
    config.settings = original
