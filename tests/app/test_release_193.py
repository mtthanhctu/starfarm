"""1.9.3: open-vocabulary option on Upload corpus; default comes from STARFARM_OPEN_VOCAB."""
import pytest
from fastapi.testclient import TestClient

from src.services import signals as S

NEWS = ("text,source\n"
        "\"The cooperative has invested in dryers to serve farmers in the commune.\",A\n"
        "\"Many new lotus varieties have been put into production by the people of Ha Tinh.\",B\n"
        "\"The province will attract businesses to invest in cold storage.\",C\n").encode()


@pytest.fixture(scope="module")
def client():
    import main
    with TestClient(main.app) as c:
        c.post("/login", data={"username": "admin", "password": "adminpassword"}, follow_redirects=False)
        yield c


def _verify(client, open_vocab):
    d = client.post("/api/signals/upload", files={"file": ("n.csv", NEWS, "text/csv")},
                    data={"text_col": "text", "source_col": "source", "min_adoption": "2",
                          "open_vocab": str(open_vocab).lower()}).json()
    assert d["success"], d
    assert d["settings"]["open_vocabulary"] is open_vocab
    return {r["practice"].lower() for r in d["verify"]}


def test_open_vocabulary_toggle_on_upload(client):
    assert _verify(client, False) == set()
    on = _verify(client, True)
    assert {"dryers", "new lotus varieties"} <= on and "cold storage" not in on


def test_settings_default_follows_environment():
    assert S._settings().open_vocab is S.OPEN_VOCAB_DEFAULT
    assert S._settings(open_vocab=False).open_vocab is False
