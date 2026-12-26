"""Tests for Private Ideas & Feedback Sync (`scripts/ideas_sync.py` + `gui_server.py` + update persistence)."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
import zipfile
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest

from gui_server import GHWTAppState, make_handler
from scripts.export_bundle import build_shareable_zip_bytes, collect_bundle_files
from scripts.ideas_sync import (
    IDEAS_INBOX_MD,
    IDEAS_LOCAL_FILE,
    IDEAS_SYNC_FILE,
    add_idea,
    add_idea_comment,
    configure_sync,
    connect_with_pair_code,
    create_pair_code,
    delete_local_idea,
    disconnect_sync,
    generate_friend_pair_code,
    get_public_sync_status,
    load_ideas,
    parse_pair_code,
    push_local_only_ideas,
    safe_github_issue_url,
    set_idea_status,
    sync_ideas,
)
from scripts.update_app import apply_update_zip


class FakeGitHubIssuesBackend:
    """In-memory mock of GitHub's REST API for deterministic offline tests."""

    def __init__(self, repo: str = "KF1A07/GHWT_Factory_Ideas", *, private: bool = True, valid_tokens: Optional[set[str]] = None) -> None:
        self.repo = repo
        self.private = private
        self.valid_tokens = valid_tokens or {"github_pat_owner_secret_1234", "github_pat_friend_secret_5678"}
        self.issues: List[Dict[str, Any]] = []
        self.comments: List[Dict[str, Any]] = []
        self.next_issue_num = 1
        self.next_comment_id = 100
        self.offline = False

    def __call__(
        self,
        method: str,
        url: str,
        headers: Dict[str, str],
        body_bytes: Optional[bytes],
        timeout: float,
    ) -> Tuple[int, str]:
        if self.offline:
            raise urllib.error.URLError("simulated offline")
        assert url.startswith("https://api.github.com/")
        auth = headers.get("Authorization", "")
        tok = auth.replace("Bearer ", "").strip()
        if tok not in self.valid_tokens:
            return 401, json.dumps({"message": "Bad credentials"})

        path = url[len("https://api.github.com") :]
        payload = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}

        if method == "GET" and path == f"/repos/{self.repo}":
            return 200, json.dumps({"full_name": self.repo, "private": self.private, "has_issues": True})

        if method == "GET" and path.startswith(f"/repos/{self.repo}/issues/comments"):
            return 200, json.dumps(self.comments)

        if method == "GET" and path.startswith(f"/repos/{self.repo}/issues"):
            return 200, json.dumps(self.issues)

        if method == "POST" and path == f"/repos/{self.repo}/issues":
            num = self.next_issue_num
            self.next_issue_num += 1
            iss = {
                "number": num,
                "title": payload.get("title", ""),
                "body": payload.get("body", ""),
                "state": "open",
                "html_url": f"https://github.com/{self.repo}/issues/{num}",
                "user": {"login": "KF1A07"},
                "comments": 0,
                "created_at": "2026-12-26T20:00:00Z",
                "updated_at": "2026-12-26T20:00:00Z",
            }
            self.issues.insert(0, iss)
            return 201, json.dumps(iss)

        if method == "POST" and path.startswith(f"/repos/{self.repo}/issues/") and path.endswith("/comments"):
            num = int(path.split("/issues/")[1].split("/")[0])
            cid = self.next_comment_id
            self.next_comment_id += 1
            cm = {
                "id": cid,
                "issue_url": f"https://api.github.com/repos/{self.repo}/issues/{num}",
                "body": payload.get("body", ""),
                "user": {"login": "KF1A07"},
                "created_at": "2026-12-26T20:05:00Z",
            }
            self.comments.append(cm)
            for iss in self.issues:
                if iss["number"] == num:
                    iss["comments"] = int(iss.get("comments", 0)) + 1
                    iss["updated_at"] = "2026-12-26T20:05:00Z"
            return 201, json.dumps(cm)

        if method == "PATCH" and path.startswith(f"/repos/{self.repo}/issues/"):
            num = int(path.split("/issues/")[1])
            for iss in self.issues:
                if iss["number"] == num:
                    if "state" in payload:
                        iss["state"] = payload["state"]
                    iss["updated_at"] = "2026-12-26T20:10:00Z"
                    return 200, json.dumps(iss)
            return 404, json.dumps({"message": "Not Found"})

        return 404, json.dumps({"message": f"Unhandled {method} {path}"})


def test_fresh_clone_is_local_only_and_zero_secrets(tmp_path: Path) -> None:
    st = get_public_sync_status(tmp_path)
    assert st["enabled"] is False
    assert st["repo"] == ""
    assert st["has_token"] is False

    res = add_idea(
        title="Add quick BPM tapper",
        body="Would be handy while checking tempo drift.",
        category="feature",
        priority="high",
        song_slug="test_song",
        time_sec=42.5,
        app_root=tmp_path,
    )
    assert res["ok"] is True
    assert res["synced"] is False
    assert res["item"]["sync_state"] == "local_only"
    assert (tmp_path / IDEAS_LOCAL_FILE).is_file()
    assert (tmp_path / IDEAS_INBOX_MD).is_file()
    assert not (tmp_path / IDEAS_SYNC_FILE).exists()

    # Local-only notes can be deleted cleanly
    del_res = delete_local_idea(res["item"]["local_id"], app_root=tmp_path)
    assert del_res["ok"] is True
    assert load_ideas(tmp_path) == []


def test_refuses_public_repo_by_default(tmp_path: Path) -> None:
    fake_public = FakeGitHubIssuesBackend(repo="KF1A07/GHWT_Factory", private=False)
    with pytest.raises(ValueError, match="PUBLIC"):
        configure_sync(
            repo="KF1A07/GHWT_Factory",
            token="github_pat_owner_secret_1234",
            author_name="Owner",
            app_root=tmp_path,
            http_fn=fake_public,
        )
    assert not (tmp_path / IDEAS_SYNC_FILE).exists()


def test_owner_and_friend_pair_code_two_way_sync(tmp_path: Path) -> None:
    owner_dir = tmp_path / "owner_pc"
    friend_dir = tmp_path / "friend_pc"
    owner_dir.mkdir()
    friend_dir.mkdir()

    gh = FakeGitHubIssuesBackend(repo="KF1A07/GHWT_Factory_Ideas", private=True)

    # 1. Owner links private repo
    st_owner = configure_sync(
        repo="https://github.com/KF1A07/GHWT_Factory_Ideas.git",
        token="github_pat_owner_secret_1234",
        author_name="DevOwner",
        role="owner",
        app_root=owner_dir,
        http_fn=gh,
    )
    assert st_owner["enabled"] is True
    assert st_owner["repo"] == "KF1A07/GHWT_Factory_Ideas"
    assert "owner_secret" not in st_owner["token_masked"]

    # 2. Owner generates a Friend Pair Code (using an optional separate friend PAT)
    pair_code = generate_friend_pair_code(
        friend_name="Bence",
        friend_token="github_pat_friend_secret_5678",
        app_root=owner_dir,
    )
    assert pair_code.startswith("GHWT-IDEA1.")
    parsed = parse_pair_code(pair_code)
    assert parsed["repo"] == "KF1A07/GHWT_Factory_Ideas"
    assert parsed["author_name"] == "Bence"

    # 3. Friend connects with 1 paste (no GitHub account needed)
    st_friend = connect_with_pair_code(pair_code, app_root=friend_dir, http_fn=gh)
    assert st_friend["enabled"] is True
    assert st_friend["role"] == "friend"
    assert st_friend["author_name"] == "Bence"

    # 4. Friend writes an idea while OFFLINE -> saved locally as pending_push
    gh.offline = True
    offline_res = add_idea(
        title="Make spacebar pause when hovering lyrics",
        body="Also add a small indicator on Tab 06.",
        category="ui",
        priority="high",
        song_slug="weapon_of_choice",
        active_tab="06 // GAME PREVIEW",
        time_sec=84.0,
        app_root=friend_dir,
        http_fn=gh,
    )
    assert offline_res["ok"] is True
    assert offline_res["synced"] is False
    assert offline_res["item"]["sync_state"] == "pending_push"

    # 5. Friend comes back online -> sync pushes offline draft cleanly & idempotently
    gh.offline = False
    sync1 = sync_ideas(app_root=friend_dir, http_fn=gh)
    assert sync1["ok"] is True
    assert sync1["pushed"] == 1
    assert len(gh.issues) == 1

    # Syncing again must NOT create duplicates
    sync2 = sync_ideas(app_root=friend_dir, http_fn=gh)
    assert sync2["ok"] is True
    assert sync2["pushed"] == 0
    assert len(gh.issues) == 1

    # 6. Owner syncs -> sees friend's idea, replies, and marks it DONE
    owner_sync = sync_ideas(app_root=owner_dir, http_fn=gh)
    assert owner_sync["ok"] is True
    assert len(owner_sync["items"]) == 1
    idea = owner_sync["items"][0]
    assert idea["title"] == "Make spacebar pause when hovering lyrics"
    assert idea["author"] == "Bence"
    assert idea["song_slug"] == "weapon_of_choice"
    assert idea["time_sec"] == 84.0
    assert idea["remote_number"] == 1

    add_idea_comment(idea["local_id"], "Awesome suggestion! Added to the next build.", app_root=owner_dir, http_fn=gh)
    set_idea_status(idea["local_id"], closed=True, app_root=owner_dir, http_fn=gh)

    # 7. Friend syncs -> sees owner's reply & DONE status, plus `.ideas_inbox.md` digest updated
    friend_sync = sync_ideas(app_root=friend_dir, http_fn=gh)
    assert friend_sync["ok"] is True
    f_item = friend_sync["items"][0]
    assert f_item["remote_state"] == "closed"
    assert len(f_item["comments"]) == 1
    assert f_item["comments"][0]["author"] == "DevOwner"
    assert "Added to the next build" in f_item["comments"][0]["body"]

    inbox_md = (owner_dir / IDEAS_INBOX_MD).read_text(encoding="utf-8")
    assert "Security Notice:" in inbox_md
    assert "Make spacebar pause when hovering lyrics" in inbox_md


def test_sync_and_notes_survive_app_updates_and_never_leak_into_bundles(tmp_path: Path) -> None:
    app_root = tmp_path / "friend_install"
    app_root.mkdir()
    (app_root / "requirements.txt").write_text("pyyaml==6.0\n", encoding="utf-8")
    (app_root / "constraints.txt").write_text("", encoding="utf-8")
    (app_root / "gui_server.py").write_text("# old v1\n", encoding="utf-8")
    (app_root / "config.yaml").write_text("paths:\n  inbox: inbox\n", encoding="utf-8")
    (app_root / ".env").write_text("HF_HOME=./.cache/huggingface\n", encoding="utf-8")

    gh = FakeGitHubIssuesBackend(repo="KF1A07/GHWT_Factory_Ideas", private=True)
    pair_code = create_pair_code(
        repo="KF1A07/GHWT_Factory_Ideas",
        token="github_pat_friend_secret_5678",
        author_name="Bence",
    )
    connect_with_pair_code(pair_code, app_root=app_root, http_fn=gh)
    add_idea(title="Keep this across updates!", app_root=app_root, http_fn=gh)

    sync_before = (app_root / IDEAS_SYNC_FILE).read_text(encoding="utf-8")
    local_before = (app_root / IDEAS_LOCAL_FILE).read_text(encoding="utf-8")

    # Verify export_bundle NEVER leaks any `.ideas_*` files into shareable ZIPs
    bundle_paths = {p.name for p in collect_bundle_files(root=app_root, include_models=False)}
    assert IDEAS_SYNC_FILE not in bundle_paths
    assert IDEAS_LOCAL_FILE not in bundle_paths
    assert IDEAS_INBOX_MD not in bundle_paths
    zip_bytes, _ = build_shareable_zip_bytes(root=app_root, include_models=False)
    with zipfile.ZipFile(tmp_path / "check_export.zip", "w") as _:
        pass
    (tmp_path / "check_export.zip").write_bytes(zip_bytes)
    with zipfile.ZipFile(tmp_path / "check_export.zip", "r") as zf:
        names = set(zf.namelist())
        assert not any(".ideas_" in n for n in names)

    # Simulate next-version GitHub/LAN/ZIP update — even maliciously attempting to overwrite `.ideas_*`!
    update_zip = tmp_path / "next_version.zip"
    with zipfile.ZipFile(update_zip, "w") as zf:
        zf.writestr("GHWT_Factory-main/gui_server.py", "# new v2\n")
        zf.writestr("GHWT_Factory-main/requirements.txt", "pyyaml==6.0\n")
        zf.writestr("GHWT_Factory-main/constraints.txt", "")
        zf.writestr(f"GHWT_Factory-main/{IDEAS_SYNC_FILE}", '{"enabled":false,"token":"HACKED"}')
        zf.writestr(f"GHWT_Factory-main/{IDEAS_LOCAL_FILE}", '{"items":[]}')
        zf.writestr(f"GHWT_Factory-main/{IDEAS_INBOX_MD}", "OVERWRITTEN")

    upd = apply_update_zip(update_zip, app_root=app_root, skip_pip=True)
    assert upd["ok"] is True
    assert "gui_server.py" in upd["updated_files"]
    assert (app_root / "gui_server.py").read_text(encoding="utf-8") == "# new v2\n"

    # Pairing & local ideas MUST be 100% intact after updating!
    assert (app_root / IDEAS_SYNC_FILE).read_text(encoding="utf-8") == sync_before
    assert (app_root / IDEAS_LOCAL_FILE).read_text(encoding="utf-8") == local_before

    # And posting another idea after the update continues syncing immediately!
    post_upd = add_idea(title="Still works after v2 update!", app_root=app_root, http_fn=gh)
    assert post_upd["ok"] is True
    assert post_upd["synced"] is True
    assert len(gh.issues) == 2


def test_url_and_text_sanitization() -> None:
    assert safe_github_issue_url("https://github.com/KF1A07/GHWT_Factory_Ideas/issues/7", "KF1A07/GHWT_Factory_Ideas") == (
        "https://github.com/KF1A07/GHWT_Factory_Ideas/issues/7"
    )
    assert safe_github_issue_url("javascript:alert(1)", "KF1A07/GHWT_Factory_Ideas") == ""
    assert safe_github_issue_url("https://evil.example/KF1A07/GHWT_Factory_Ideas/issues/7", "KF1A07/GHWT_Factory_Ideas") == ""
    assert safe_github_issue_url("https://github.com/OTHER/REPO/issues/7", "KF1A07/GHWT_Factory_Ideas") == ""

    with pytest.raises(ValueError):
        parse_pair_code("not-a-valid-code")


def test_http_api_security_and_endpoints(tmp_path: Path) -> None:
    (tmp_path / "config.yaml").write_text(
        "paths:\n  inbox: inbox\n  work: work\n  ready_to_edit: ready_to_edit\n  exports: exports\n  cache_dir: .cache\n",
        encoding="utf-8",
    )
    app = GHWTAppState(root=tmp_path, config_path=tmp_path / "config.yaml")
    gh = FakeGitHubIssuesBackend(repo="KF1A07/GHWT_Factory_Ideas", private=True)
    app.ideas_http_fn = gh

    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"

    def _req(method: str, path: str, body: Optional[Dict[str, Any]] = None, headers: Optional[Dict[str, str]] = None) -> Tuple[int, Dict[str, Any], Dict[str, str]]:
        hdrs = dict(headers or {})
        data = None
        if body is not None:
            hdrs["Content-Type"] = "application/json"
            data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(f"{base}{path}", data=data, headers=hdrs, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8")), dict(resp.headers.items())
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8")
            return exc.code, json.loads(raw) if raw else {}, dict(exc.headers.items())

    try:
        # 1. Cross-origin browser request MUST be blocked (403) and no wildcard CORS header
        code, data, hdrs = _req("GET", "/api/ideas", headers={"Origin": "https://evil.example"})
        assert code == 403
        assert "Access-Control-Allow-Origin" not in hdrs

        # 2. Localhost request works & never exposes raw token
        code, data, hdrs = _req(
            "POST",
            "/api/ideas/config",
            {
                "repo": "KF1A07/GHWT_Factory_Ideas",
                "token": "github_pat_owner_secret_1234",
                "author_name": "Owner",
            },
        )
        assert code == 200
        assert data["ok"] is True
        assert "Access-Control-Allow-Origin" not in hdrs
        assert "github_pat_owner_secret_1234" not in json.dumps(data)

        # 3. Generate Pair Code over localhost
        code, data, _ = _req("POST", "/api/ideas/pair_code", {"friend_name": "Bence"})
        assert code == 200
        assert data["pair_code"].startswith("GHWT-IDEA1.")

        # 4. Submit idea + comment + mark done over HTTP
        code, data, _ = _req("POST", "/api/ideas", {"title": "HTTP test idea", "category": "bug"})
        assert code == 200
        assert data["synced"] is True
        lid = data["item"]["local_id"]

        code, data, _ = _req("POST", f"/api/ideas/{lid}/comment", {"body": "On it!"})
        assert code == 200
        assert len(data["item"]["comments"]) == 1

        code, data, _ = _req("POST", f"/api/ideas/{lid}/status", {"closed": True})
        assert code == 200
        assert data["item"]["remote_state"] == "closed"

        # 5. Disconnect preserves local items
        code, data, _ = _req("POST", "/api/ideas/disconnect", {})
        assert code == 200
        assert data["sync"]["enabled"] is False
        assert len(data["items"]) == 1
    finally:
        server.shutdown()
        server.server_close()
