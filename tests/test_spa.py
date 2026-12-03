import app.spa as spa
from fastapi.testclient import TestClient
from app.factory import create_app


def test_spa_serving(tmp_path, monkeypatch):
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text("<html>SPA</html>")
    (tmp_path / "assets" / "a.js").write_text("x=1")
    monkeypatch.setattr(spa, "DIST", tmp_path)
    c = TestClient(create_app())
    assert "SPA" in c.get("/").text
    assert "SPA" in c.get("/keyword/python").text          # history fallback
    assert c.get("/assets/a.js").text == "x=1"
    assert c.get("/assets/missing.js").status_code == 404   # no index.html for missing assets
    assert c.get("/api/v2/nope").status_code == 404
    assert c.get("/healthz").json() == {"ok": True}
    assert c.get("/ui").status_code == 200 and "SPA" in c.get("/ui").text  # SPA route, old UI is gone
    assert c.get("/%2e%2e/%2e%2e/etc/passwd").status_code in (404, 200)
    assert "root:" not in c.get("/..%2f..%2fetc/passwd").text
