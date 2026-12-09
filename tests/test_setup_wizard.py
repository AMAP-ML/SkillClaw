import pytest

from skillclaw import setup_wizard
from skillclaw.setup_wizard import SetupWizard


def test_setup_wizard_preserves_existing_llm_api_mode(monkeypatch, tmp_path):
    saved = {}

    class FakeConfigStore:
        config_file = tmp_path / "config.yaml"

        def exists(self):
            return True

        def load(self):
            return {
                "claw_type": "codex",
                "llm": {
                    "provider": "custom",
                    "model_id": "upstream-model",
                    "api_base": "http://upstream.test/v1",
                    "api_key": "upstream-key",
                    "api_mode": "responses",
                },
                "proxy": {"port": 30000, "served_model_name": "skillclaw-model"},
                "skills": {"enabled": False, "dir": str(tmp_path / "skills")},
                "prm": {"enabled": False},
                "sharing": {"enabled": False},
            }

        def save(self, data):
            saved.update(data)

    monkeypatch.setattr(setup_wizard, "ConfigStore", FakeConfigStore)
    monkeypatch.setattr(setup_wizard, "_prompt_choice", lambda msg, choices, default="": default)
    monkeypatch.setattr(setup_wizard, "_prompt", lambda msg, default="", hide=False: default)
    monkeypatch.setattr(setup_wizard, "_prompt_bool", lambda msg, default=False: default)
    monkeypatch.setattr(setup_wizard, "_prompt_int", lambda msg, default=0: default)

    SetupWizard().run()

    assert saved["llm"]["api_mode"] == "responses"


def test_setup_wizard_atlascloud_preset_uses_chat_bridge(monkeypatch, tmp_path):
    saved = {}

    class FakeConfigStore:
        config_file = tmp_path / "config.yaml"

        def exists(self):
            return True

        def load(self):
            return {
                "claw_type": "codex",
                "llm": {
                    "provider": "openai",
                    "model_id": "gpt-4o",
                    "api_base": "https://api.openai.com/v1",
                    "api_key": "upstream-key",
                    "api_mode": "responses",
                },
                "proxy": {"port": 30000, "served_model_name": "skillclaw-model"},
                "skills": {"enabled": False, "dir": str(tmp_path / "skills")},
                "prm": {"enabled": False},
                "sharing": {"enabled": False},
            }

        def save(self, data):
            saved.update(data)

    def choose_atlascloud_provider(msg, choices, default=""):
        if msg == "LLM provider":
            return "atlascloud"
        return default

    monkeypatch.setattr(setup_wizard, "ConfigStore", FakeConfigStore)
    monkeypatch.setattr(setup_wizard, "_prompt_choice", choose_atlascloud_provider)
    monkeypatch.setattr(setup_wizard, "_prompt", lambda msg, default="", hide=False: default)
    monkeypatch.setattr(setup_wizard, "_prompt_bool", lambda msg, default=False: default)
    monkeypatch.setattr(setup_wizard, "_prompt_int", lambda msg, default=0: default)

    SetupWizard().run()

    assert saved["llm"]["provider"] == "atlascloud"
    assert saved["llm"]["api_base"] == "https://api.atlascloud.ai/v1"
    assert saved["llm"]["model_id"] == "deepseek-ai/DeepSeek-V3.1"
    assert saved["llm"]["api_key"] == ""
    assert saved["llm"]["api_mode"] == "chat"


def test_setup_wizard_minimax_preset_defaults_to_flash_and_global_region(monkeypatch, tmp_path, capsys):
    saved = {}

    class FakeConfigStore:
        config_file = tmp_path / "config.yaml"

        def exists(self):
            return False

        def load(self):
            return {}

        def save(self, data):
            saved.update(data)

    def fake_prompt_choice(msg, choices, default=""):
        if msg == "LLM provider":
            return "minimax"
        return default if default else choices[0]

    monkeypatch.setattr(setup_wizard, "ConfigStore", FakeConfigStore)
    monkeypatch.setattr(setup_wizard, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(setup_wizard, "_prompt_choice", fake_prompt_choice)
    monkeypatch.setattr(setup_wizard, "_prompt", lambda msg, default="", hide=False: default)
    monkeypatch.setattr(setup_wizard, "_prompt_bool", lambda msg, default=False: default)
    monkeypatch.setattr(setup_wizard, "_prompt_int", lambda msg, default=0: default)

    SetupWizard().run()

    assert saved["llm"]["provider"] == "minimax"
    assert saved["llm"]["model_id"] == "MiniMax-M3.1-Flash"
    assert setup_wizard._PROVIDER_PRESETS["minimax"]["model_ids"] == ["MiniMax-M3.1-Flash", "MiniMax-M4", "MiniMax-M3"]
    assert "Available models: MiniMax-M3.1-Flash, MiniMax-M4, MiniMax-M3" in capsys.readouterr().out
    assert saved["llm"]["api_base"] == "https://api.minimax.io/v1"
    assert saved["llm"]["region"] == "global_en"


def test_setup_wizard_minimax_preset_china_region_selects_cn_endpoint(monkeypatch, tmp_path):
    saved = {}

    class FakeConfigStore:
        config_file = tmp_path / "config.yaml"

        def exists(self):
            return False

        def load(self):
            return {}

        def save(self, data):
            saved.update(data)

    def fake_prompt_choice(msg, choices, default=""):
        if msg == "LLM provider":
            return "minimax"
        if msg == "Region":
            return "cn_zh"
        return default if default else choices[0]

    monkeypatch.setattr(setup_wizard, "ConfigStore", FakeConfigStore)
    monkeypatch.setattr(setup_wizard, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(setup_wizard, "_prompt_choice", fake_prompt_choice)
    monkeypatch.setattr(setup_wizard, "_prompt", lambda msg, default="", hide=False: default)
    monkeypatch.setattr(setup_wizard, "_prompt_bool", lambda msg, default=False: default)
    monkeypatch.setattr(setup_wizard, "_prompt_int", lambda msg, default=0: default)

    SetupWizard().run()

    assert saved["llm"]["provider"] == "minimax"
    assert saved["llm"]["api_base"] == "https://api.minimaxi.com/v1"
    assert saved["llm"]["region"] == "cn_zh"
    assert saved["llm"]["model_id"] == "MiniMax-M3.1-Flash"


@pytest.mark.parametrize(
    ("current_provider", "current_model", "entered_model", "expected_model"),
    [
        ("minimax", "MiniMax-M4", "", "MiniMax-M4"),
        ("minimax", "MiniMax-M3", "", "MiniMax-M3"),
        ("minimax", "custom-model", "", "custom-model"),
        ("custom", "custom-model", "", "MiniMax-M3.1-Flash"),
        ("custom", "custom-model", "MiniMax-M3", "MiniMax-M3"),
        ("custom", "custom-model", "custom-deployment", "custom-deployment"),
    ],
)
def test_setup_wizard_minimax_model_input(
    monkeypatch, tmp_path, current_provider, current_model, entered_model, expected_model
):
    saved = {}

    class FakeConfigStore:
        config_file = tmp_path / "config.yaml"

        def exists(self):
            return True

        def load(self):
            return {
                "llm": {
                    "provider": current_provider,
                    "model_id": current_model,
                    "api_base": "https://custom.example/v1",
                },
                "skills": {"enabled": False, "dir": str(tmp_path / "skills")},
                "prm": {"enabled": False},
                "sharing": {"enabled": False},
            }

        def save(self, data):
            saved.update(data)

    def fake_prompt(msg, default="", hide=False):
        if msg == "Model ID":
            return entered_model or default
        return default

    monkeypatch.setattr(setup_wizard, "ConfigStore", FakeConfigStore)
    monkeypatch.setattr(
        setup_wizard,
        "_prompt_choice",
        lambda msg, choices, default="": "minimax" if msg == "LLM provider" else default,
    )
    monkeypatch.setattr(setup_wizard, "_prompt", fake_prompt)
    monkeypatch.setattr(setup_wizard, "_prompt_bool", lambda msg, default=False: default)
    monkeypatch.setattr(setup_wizard, "_prompt_int", lambda msg, default=0: default)

    SetupWizard().run()

    assert saved["llm"]["model_id"] == expected_model
    assert saved["llm"]["api_base"] == (
        "https://custom.example/v1" if current_provider == "minimax" else "https://api.minimax.io/v1"
    )
