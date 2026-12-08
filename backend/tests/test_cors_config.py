import pytest

from app.core.config import Settings


def settings_with(value):
    return Settings(cors_origins=value)


def test_a_json_array_is_parsed():
    s = settings_with('["http://localhost:3000","http://127.0.0.1:3000"]')

    assert s.cors_origins_list == ["http://localhost:3000", "http://127.0.0.1:3000"]


def test_a_comma_separated_list_is_parsed():
    # The natural thing to write in a .env file, and it used to crash startup.
    s = settings_with("http://localhost:3000, http://127.0.0.1:3000")

    assert s.cors_origins_list == ["http://localhost:3000", "http://127.0.0.1:3000"]


def test_a_single_origin_is_parsed():
    assert settings_with("http://localhost:3000").cors_origins_list == [
        "http://localhost:3000"
    ]


def test_an_empty_value_means_no_origins():
    assert settings_with("").cors_origins_list == []
    assert settings_with("   ").cors_origins_list == []


def test_malformed_json_names_the_setting():
    s = settings_with('["http://localhost:3000"')

    with pytest.raises(ValueError, match="CORS_ORIGINS"):
        s.cors_origins_list


@pytest.mark.parametrize(
    "value",
    [
        pytest.param('["http://localhost:3000/"]', id="a trailing slash"),
        pytest.param('["http://localhost:3000/app"]', id="a path"),
        pytest.param('["https://*.example.com"]', id="a wildcard subdomain"),
        pytest.param('["localhost:3000"]', id="no scheme"),
        pytest.param("localhost:3000", id="no scheme, comma separated"),
        pytest.param("[3000]", id="not a string"),
    ],
)
def test_an_origin_a_browser_cannot_send_is_refused(value):
    # CORS compares the Origin header against these exactly, so each of
    # these started the app and then blocked every browser request, with
    # nothing to see outside the browser's own console.
    with pytest.raises(ValueError, match="CORS_ORIGINS"):
        settings_with(value).cors_origins_list


def test_the_two_words_a_browser_does_send_are_kept():
    # "null" comes from a sandboxed frame or a file:// page, and the wildcard
    # is Starlette's own.
    assert settings_with('["*","null"]').cors_origins_list == ["*", "null"]


def test_a_port_and_a_scheme_other_than_http_are_fine():
    assert settings_with('["https://app.example:8443"]').cors_origins_list == [
        "https://app.example:8443"
    ]


@pytest.fixture(autouse=True)
def restore_main_app():
    """Put app.main back after a test that rebuilt it.

    Left reloaded, the module keeps an app built with that test's settings,
    and the next test to import app.main at call time reads them as the
    app's own. Teardown runs after monkeypatch has restored the settings.
    """
    yield
    import importlib

    import app.main

    importlib.reload(app.main)


def build_app_with_origins(monkeypatch, value):
    """Rebuild the app, since the middleware is wired at import time."""
    import importlib

    import app.main
    from app.core import config

    monkeypatch.setattr(config.settings, "cors_origins", value)
    return importlib.reload(app.main).app


def test_a_wildcard_origin_does_not_also_allow_credentials(monkeypatch):
    # Starlette answers a wildcard by echoing the request's Origin. Paired
    # with credentials that let any site call this API with the browser's
    # cookies attached and read the reply.
    from fastapi.testclient import TestClient

    client = TestClient(build_app_with_origins(monkeypatch, '["*"]'))

    response = client.get("/health", headers={"Origin": "https://somewhere.example"})

    assert response.headers.get("access-control-allow-credentials") is None
    assert response.headers.get("access-control-allow-origin") != "https://somewhere.example"


def test_explicit_origins_still_allow_credentials(monkeypatch):
    from fastapi.testclient import TestClient

    client = TestClient(build_app_with_origins(monkeypatch, '["https://app.example"]'))

    response = client.get("/health", headers={"Origin": "https://app.example"})

    assert response.headers["access-control-allow-credentials"] == "true"
    assert response.headers["access-control-allow-origin"] == "https://app.example"


def test_an_unlisted_origin_gets_no_cors_headers(monkeypatch):
    from fastapi.testclient import TestClient

    client = TestClient(build_app_with_origins(monkeypatch, '["https://app.example"]'))

    response = client.get("/health", headers={"Origin": "https://evil.example"})

    assert response.headers.get("access-control-allow-origin") is None


def test_an_oversized_body_is_refused_with_cors_headers(monkeypatch):
    # The body limit sits inside CORS so the 413 passes back out through it.
    # Outside, it was the one response in the app with no
    # Access-Control-Allow-Origin, and a browser blocked it rather than
    # showing the limit it names.
    from fastapi.testclient import TestClient

    from app.core import config

    monkeypatch.setattr(config.settings, "max_upload_mb", 1)
    client = TestClient(
        build_app_with_origins(monkeypatch, '["http://localhost:3000"]')
    )

    response = client.post(
        "/rag/ingest",
        files={"file": ("a.txt", b"x" * (3 * 1024 * 1024), "text/plain")},
        headers={"Origin": "http://localhost:3000"},
    )

    assert response.status_code == 413
    assert response.headers["access-control-allow-origin"] == "http://localhost:3000"
    assert "MAX_UPLOAD_MB" in response.json()["detail"]
