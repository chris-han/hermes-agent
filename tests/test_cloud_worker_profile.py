from types import SimpleNamespace

import pytest

import hermes_state_runtime as runtime


@pytest.mark.parametrize("profile", [None, "", "default", "custom", " default ", "DEFAULT"])
def test_cloud_worker_main_profile(monkeypatch, profile):
    db = SimpleNamespace(_lock_conversation=lambda *_: None)
    conn = SimpleNamespace(execute=lambda *_: SimpleNamespace(fetchone=lambda: (1,)))
    monkeypatch.setattr(runtime, "is_postgres", lambda _: True)
    monkeypatch.setattr(runtime, "_session", lambda *_: {
        "user_id": "owner", "source": "api_server", "profile_name": profile, "runtime_generation": 2,
    })

    def prepare():
        return runtime.prepare_cloud_worker(db, conn, session_id="s", user_id="owner", project_launch=None)

    if profile in (None, "", "default"):
        assert prepare()[:2] == (1, 2)
    else:
        with pytest.raises(runtime.RuntimeStoreError, match="permission_denied"):
            prepare()
