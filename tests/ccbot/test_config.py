"""Unit tests for Config — env var loading, validation, and user access."""

from pathlib import Path

import pytest

from ccbot.config import Config


@pytest.fixture
def _base_env(monkeypatch, tmp_path):
    # chdir to tmp_path so load_dotenv won't find the real .env in repo root
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test:token")
    monkeypatch.setenv("ALLOWED_USERS", "12345")
    monkeypatch.setenv("CCBOT_DIR", str(tmp_path))


@pytest.mark.usefixtures("_base_env")
class TestConfigValid:
    def test_valid_config(self):
        cfg = Config()
        assert cfg.telegram_bot_token == "test:token"
        assert cfg.allowed_users == {12345}

    def test_custom_tmux_session_name(self, monkeypatch):
        monkeypatch.setenv("TMUX_SESSION_NAME", "mysession")
        cfg = Config()
        assert cfg.tmux_session_name == "mysession"

    def test_custom_monitor_poll_interval(self, monkeypatch):
        monkeypatch.setenv("MONITOR_POLL_INTERVAL", "5.0")
        cfg = Config()
        assert cfg.monitor_poll_interval == 5.0

    def test_is_user_allowed_true(self):
        cfg = Config()
        assert cfg.is_user_allowed(12345) is True

    def test_is_user_allowed_false(self):
        cfg = Config()
        assert cfg.is_user_allowed(99999) is False


@pytest.mark.usefixtures("_base_env")
class TestConfigMissingEnv:
    def test_missing_telegram_bot_token(self, monkeypatch):
        monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
        with pytest.raises(ValueError, match="TELEGRAM_BOT_TOKEN"):
            Config()

    def test_missing_allowed_users(self, monkeypatch):
        monkeypatch.delenv("ALLOWED_USERS", raising=False)
        with pytest.raises(ValueError, match="ALLOWED_USERS"):
            Config()

    def test_non_numeric_allowed_users(self, monkeypatch):
        monkeypatch.setenv("ALLOWED_USERS", "abc")
        with pytest.raises(ValueError, match="non-numeric"):
            Config()


@pytest.mark.usefixtures("_base_env")
class TestConfigClaudeProjectsPath:
    def test_default_claude_projects_path(self, monkeypatch):
        """Default path is ~/.claude/projects when no env vars are set."""
        # Ensure no custom path env vars are set
        monkeypatch.delenv("CCBOT_CLAUDE_PROJECTS_PATH", raising=False)
        monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
        cfg = Config()
        assert cfg.claude_projects_path == Path.home() / ".claude" / "projects"

    def test_custom_claude_projects_path(self, monkeypatch):
        """CCBOT_CLAUDE_PROJECTS_PATH overrides the default path."""
        custom_path = "/custom/projects/path"
        monkeypatch.setenv("CCBOT_CLAUDE_PROJECTS_PATH", custom_path)
        cfg = Config()
        assert cfg.claude_projects_path == Path(custom_path)

    def test_claude_config_dir_projects_path(self, monkeypatch):
        """CLAUDE_CONFIG_DIR sets path to $CLAUDE_CONFIG_DIR/projects."""
        custom_config_dir = "/custom/claude/config"
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", custom_config_dir)
        cfg = Config()
        assert cfg.claude_projects_path == Path(custom_config_dir) / "projects"

    def test_ccbot_projects_path_takes_priority(self, monkeypatch):
        """CCBOT_CLAUDE_PROJECTS_PATH takes priority over CLAUDE_CONFIG_DIR."""
        monkeypatch.setenv("CCBOT_CLAUDE_PROJECTS_PATH", "/priority/path")
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", "/lower/priority")
        cfg = Config()
        assert cfg.claude_projects_path == Path("/priority/path")


@pytest.mark.usefixtures("_base_env")
class TestConfigOpenAI:
    def test_openai_defaults(self, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
        cfg = Config()
        assert cfg.openai_api_key == ""
        assert cfg.openai_base_url == "https://api.openai.com/v1"

    def test_openai_api_key(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test-123")
        cfg = Config()
        assert cfg.openai_api_key == "sk-test-123"

    def test_openai_base_url(self, monkeypatch):
        monkeypatch.setenv("OPENAI_BASE_URL", "https://proxy.example.com/v1")
        cfg = Config()
        assert cfg.openai_base_url == "https://proxy.example.com/v1"

    def test_openai_api_key_scrubbed_from_env(self, monkeypatch):
        import os

        monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
        Config()
        assert os.environ.get("OPENAI_API_KEY") is None


@pytest.mark.usefixtures("_base_env")
class TestConfigIdleAndDefaultDir:
    def test_defaults(self, monkeypatch):
        monkeypatch.delenv("CCBOT_IDLE_TIMEOUT", raising=False)
        monkeypatch.delenv("CCBOT_DEFAULT_DIR", raising=False)
        cfg = Config()
        assert cfg.idle_timeout == 1800
        assert cfg.default_dir is None

    def test_idle_timeout_custom(self, monkeypatch):
        monkeypatch.setenv("CCBOT_IDLE_TIMEOUT", "600")
        cfg = Config()
        assert cfg.idle_timeout == 600

    def test_idle_timeout_zero_disables(self, monkeypatch):
        monkeypatch.setenv("CCBOT_IDLE_TIMEOUT", "0")
        cfg = Config()
        assert cfg.idle_timeout == 0

    def test_idle_timeout_invalid_raises(self, monkeypatch):
        monkeypatch.setenv("CCBOT_IDLE_TIMEOUT", "not-a-number")
        with pytest.raises(ValueError, match="CCBOT_IDLE_TIMEOUT"):
            Config()

    def test_idle_timeout_negative_raises(self, monkeypatch):
        monkeypatch.setenv("CCBOT_IDLE_TIMEOUT", "-10")
        with pytest.raises(ValueError, match="CCBOT_IDLE_TIMEOUT"):
            Config()

    def test_default_dir_set(self, monkeypatch):
        monkeypatch.setenv("CCBOT_DEFAULT_DIR", "/tmp/my-work")
        cfg = Config()
        assert cfg.default_dir == "/tmp/my-work"

    def test_default_dir_blank_is_none(self, monkeypatch):
        monkeypatch.setenv("CCBOT_DEFAULT_DIR", "   ")
        cfg = Config()
        assert cfg.default_dir is None

    def test_transcribe_command_default(self, monkeypatch):
        monkeypatch.delenv("CCBOT_TRANSCRIBE_COMMAND", raising=False)
        cfg = Config()
        assert cfg.transcribe_command == ""

    def test_transcribe_command_custom(self, monkeypatch):
        monkeypatch.setenv("CCBOT_TRANSCRIBE_COMMAND", "whisper-cli --lang en")
        cfg = Config()
        assert cfg.transcribe_command == "whisper-cli --lang en"

    def test_ack_reaction_default(self, monkeypatch):
        monkeypatch.delenv("CCBOT_ACK_REACTION", raising=False)
        cfg = Config()
        assert cfg.ack_reaction == "👀"

    def test_ack_reaction_custom(self, monkeypatch):
        monkeypatch.setenv("CCBOT_ACK_REACTION", "👍")
        cfg = Config()
        assert cfg.ack_reaction == "👍"

    def test_ack_reaction_empty_disables(self, monkeypatch):
        monkeypatch.setenv("CCBOT_ACK_REACTION", "")
        cfg = Config()
        assert cfg.ack_reaction == ""

    def test_ack_reaction_whitespace_disables(self, monkeypatch):
        monkeypatch.setenv("CCBOT_ACK_REACTION", "   ")
        cfg = Config()
        assert cfg.ack_reaction == ""

    def test_show_status_default(self, monkeypatch):
        monkeypatch.delenv("CCBOT_SHOW_STATUS", raising=False)
        cfg = Config()
        assert cfg.show_status is True

    def test_show_status_false(self, monkeypatch):
        monkeypatch.setenv("CCBOT_SHOW_STATUS", "false")
        cfg = Config()
        assert cfg.show_status is False

    def test_show_status_false_case_insensitive(self, monkeypatch):
        monkeypatch.setenv("CCBOT_SHOW_STATUS", "FALSE")
        cfg = Config()
        assert cfg.show_status is False

    def test_show_thinking_default(self, monkeypatch):
        monkeypatch.delenv("CCBOT_SHOW_THINKING", raising=False)
        cfg = Config()
        assert cfg.show_thinking is True

    def test_show_thinking_false(self, monkeypatch):
        monkeypatch.setenv("CCBOT_SHOW_THINKING", "false")
        cfg = Config()
        assert cfg.show_thinking is False

    def test_show_thinking_false_case_insensitive(self, monkeypatch):
        monkeypatch.setenv("CCBOT_SHOW_THINKING", "FALSE")
        cfg = Config()
        assert cfg.show_thinking is False

    def test_final_only_default(self, monkeypatch):
        monkeypatch.delenv("CCBOT_FINAL_ONLY", raising=False)
        cfg = Config()
        assert cfg.final_only is False

    def test_final_only_true(self, monkeypatch):
        monkeypatch.setenv("CCBOT_FINAL_ONLY", "true")
        cfg = Config()
        assert cfg.final_only is True

    def test_final_only_true_case_insensitive(self, monkeypatch):
        monkeypatch.setenv("CCBOT_FINAL_ONLY", "TRUE")
        cfg = Config()
        assert cfg.final_only is True

    def test_final_only_false(self, monkeypatch):
        monkeypatch.setenv("CCBOT_FINAL_ONLY", "false")
        cfg = Config()
        assert cfg.final_only is False

    def test_delete_transcripts_default(self, monkeypatch):
        monkeypatch.delenv("CCBOT_DELETE_TRANSCRIPTS", raising=False)
        cfg = Config()
        assert cfg.delete_transcripts is True

    def test_delete_transcripts_false(self, monkeypatch):
        monkeypatch.setenv("CCBOT_DELETE_TRANSCRIPTS", "false")
        cfg = Config()
        assert cfg.delete_transcripts is False

    def test_delete_transcripts_false_case_insensitive(self, monkeypatch):
        monkeypatch.setenv("CCBOT_DELETE_TRANSCRIPTS", "FALSE")
        cfg = Config()
        assert cfg.delete_transcripts is False

    def test_delete_transcripts_true(self, monkeypatch):
        monkeypatch.setenv("CCBOT_DELETE_TRANSCRIPTS", "true")
        cfg = Config()
        assert cfg.delete_transcripts is True

    def test_quiet_notices_default(self, monkeypatch):
        monkeypatch.delenv("CCBOT_QUIET_NOTICES", raising=False)
        cfg = Config()
        assert cfg.quiet_notices is False

    def test_quiet_notices_true(self, monkeypatch):
        monkeypatch.setenv("CCBOT_QUIET_NOTICES", "true")
        cfg = Config()
        assert cfg.quiet_notices is True

    def test_quiet_notices_true_case_insensitive(self, monkeypatch):
        monkeypatch.setenv("CCBOT_QUIET_NOTICES", "TRUE")
        cfg = Config()
        assert cfg.quiet_notices is True

    def test_quiet_notices_false(self, monkeypatch):
        monkeypatch.setenv("CCBOT_QUIET_NOTICES", "false")
        cfg = Config()
        assert cfg.quiet_notices is False
