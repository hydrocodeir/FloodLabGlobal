import json

from floodlab import gee


def test_requested_json_credential_is_preferred(tmp_path, monkeypatch):
    credential_file = tmp_path / "ee-hydrocodeir.json"
    credential_file.write_text(
        json.dumps(
            {
                "client_email": "test@example.iam.gserviceaccount.com",
                "project_id": "test-project",
                "private_key": "not-a-real-key",
            }
        ),
        encoding="utf-8",
    )
    calls = {}

    def fake_credentials(email, key_file=None, key_data=None):
        calls["credential"] = (email, key_file, key_data)
        return "credentials"

    def fake_initialize(credentials=None, project=None):
        calls["initialize"] = (credentials, project)

    monkeypatch.setattr(gee.ee, "ServiceAccountCredentials", fake_credentials)
    monkeypatch.setattr(gee.ee, "Initialize", fake_initialize)

    mode = gee.initialize_ee(
        secrets={
            "earth_engine": {
                "service_account": "ignored@example.iam.gserviceaccount.com",
                "private_key_json": "ignored",
            }
        },
        credential_path=credential_file,
    )

    assert mode == "ee-hydrocodeir.json"
    assert calls["credential"][0] == "test@example.iam.gserviceaccount.com"
    assert calls["credential"][1] == str(credential_file.resolve())
    assert calls["initialize"] == ("credentials", "test-project")


def test_requested_json_does_not_evaluate_unavailable_secrets(tmp_path, monkeypatch):
    credential_file = tmp_path / "ee-hydrocodeir.json"
    credential_file.write_text(
        json.dumps(
            {
                "client_email": "test@example.iam.gserviceaccount.com",
                "project_id": "test-project",
                "private_key": "not-a-real-key",
            }
        ),
        encoding="utf-8",
    )

    class UnavailableSecrets:
        def __bool__(self):
            raise AssertionError("Secrets must not be evaluated when the JSON key exists")

    monkeypatch.setattr(gee.ee, "ServiceAccountCredentials", lambda *args, **kwargs: "credentials")
    monkeypatch.setattr(gee.ee, "Initialize", lambda *args, **kwargs: None)

    mode = gee.initialize_ee(
        secrets=UnavailableSecrets(),
        credential_path=credential_file,
    )

    assert mode == "ee-hydrocodeir.json"
