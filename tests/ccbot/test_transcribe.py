"""Unit tests for transcribe — voice-to-text via OpenAI API."""

from unittest.mock import AsyncMock, patch

import httpx
import pytest

from ccbot import transcribe


@pytest.fixture(autouse=True)
def _reset_client():
    """Ensure each test starts with a fresh client."""
    transcribe._client = None
    yield
    transcribe._client = None


@pytest.fixture
def mock_config():
    """Patch config with test values."""
    with patch.object(transcribe, "config") as cfg:
        cfg.openai_api_key = "sk-test-key"
        cfg.openai_base_url = "https://api.openai.com/v1"
        cfg.transcribe_command = ""
        yield cfg


def _mock_response(*, json_data: dict, status_code: int = 200) -> httpx.Response:
    """Build a fake httpx.Response."""
    request = httpx.Request("POST", "https://api.openai.com/v1/audio/transcriptions")
    resp = httpx.Response(status_code=status_code, json=json_data, request=request)
    return resp


class TestTranscribeVoice:
    @pytest.mark.asyncio
    async def test_success(self, mock_config):
        resp = _mock_response(json_data={"text": "Hello world"})
        with patch.object(
            httpx.AsyncClient, "post", new_callable=AsyncMock, return_value=resp
        ) as mock_post:
            result = await transcribe.transcribe_voice(b"fake-ogg-data")

        assert result == "Hello world"
        mock_post.assert_called_once()
        call_kwargs = mock_post.call_args
        assert "Bearer sk-test-key" in str(call_kwargs)

    @pytest.mark.asyncio
    async def test_empty_transcription_raises(self, mock_config):
        resp = _mock_response(json_data={"text": ""})
        with patch.object(
            httpx.AsyncClient, "post", new_callable=AsyncMock, return_value=resp
        ):
            with pytest.raises(ValueError, match="Empty transcription"):
                await transcribe.transcribe_voice(b"fake-ogg-data")

    @pytest.mark.asyncio
    async def test_whitespace_only_raises(self, mock_config):
        resp = _mock_response(json_data={"text": "   "})
        with patch.object(
            httpx.AsyncClient, "post", new_callable=AsyncMock, return_value=resp
        ):
            with pytest.raises(ValueError, match="Empty transcription"):
                await transcribe.transcribe_voice(b"fake-ogg-data")

    @pytest.mark.asyncio
    async def test_missing_text_field_raises(self, mock_config):
        resp = _mock_response(json_data={"result": "something"})
        with patch.object(
            httpx.AsyncClient, "post", new_callable=AsyncMock, return_value=resp
        ):
            with pytest.raises(ValueError, match="Empty transcription"):
                await transcribe.transcribe_voice(b"fake-ogg-data")

    @pytest.mark.asyncio
    async def test_api_error_raises(self, mock_config):
        resp = _mock_response(json_data={"error": "Unauthorized"}, status_code=401)
        with patch.object(
            httpx.AsyncClient, "post", new_callable=AsyncMock, return_value=resp
        ):
            with pytest.raises(httpx.HTTPStatusError):
                await transcribe.transcribe_voice(b"fake-ogg-data")

    @pytest.mark.asyncio
    async def test_custom_base_url(self, mock_config):
        mock_config.openai_base_url = "https://proxy.example.com/v1"
        resp = _mock_response(json_data={"text": "Transcribed"})
        with patch.object(
            httpx.AsyncClient, "post", new_callable=AsyncMock, return_value=resp
        ) as mock_post:
            result = await transcribe.transcribe_voice(b"fake-ogg-data")

        assert result == "Transcribed"
        url_arg = mock_post.call_args[0][0]
        assert url_arg == "https://proxy.example.com/v1/audio/transcriptions"

    @pytest.mark.asyncio
    async def test_base_url_trailing_slash_stripped(self, mock_config):
        mock_config.openai_base_url = "https://proxy.example.com/v1/"
        resp = _mock_response(json_data={"text": "OK"})
        with patch.object(
            httpx.AsyncClient, "post", new_callable=AsyncMock, return_value=resp
        ) as mock_post:
            await transcribe.transcribe_voice(b"fake-ogg-data")

        url_arg = mock_post.call_args[0][0]
        assert url_arg == "https://proxy.example.com/v1/audio/transcriptions"


class TestCloseClient:
    @pytest.mark.asyncio
    async def test_close_client_when_open(self):
        transcribe._client = httpx.AsyncClient()
        assert transcribe._client is not None
        await transcribe.close_client()
        assert transcribe._client is None

    @pytest.mark.asyncio
    async def test_close_client_when_none(self):
        assert transcribe._client is None
        await transcribe.close_client()
        assert transcribe._client is None


class TestTranscribeCommand:
    """Tests for local CCBOT_TRANSCRIBE_COMMAND execution (no network)."""

    @pytest.mark.asyncio
    async def test_command_success_and_cleans_up_temp_file(self, mock_config, tmp_path):
        record_file = tmp_path / "recorded_path.txt"
        script = tmp_path / "fake_transcribe.sh"
        script.write_text(
            "#!/bin/sh\n"
            f'printf "%s" "$2" > "{record_file}"\n'
            'test "$1" = "--flag" || exit 2\n'
            'test -s "$2" || exit 3\n'
            'printf "  hello from local whisper  \\n"\n'
        )
        script.chmod(0o755)
        mock_config.transcribe_command = f"{script} --flag"

        result = await transcribe.transcribe_voice(b"OggS-fake-audio")

        assert result == "hello from local whisper"
        tmp_audio_path = tmp_path / record_file.read_text()
        assert not tmp_audio_path.exists()

    @pytest.mark.asyncio
    async def test_command_empty_output_raises_value_error(self, mock_config, tmp_path):
        script = tmp_path / "empty.sh"
        script.write_text("#!/bin/sh\nprintf '   \\n'\n")
        script.chmod(0o755)
        mock_config.transcribe_command = str(script)

        with pytest.raises(ValueError, match="Empty transcription"):
            await transcribe.transcribe_voice(b"OggS-fake-audio")

    @pytest.mark.asyncio
    async def test_command_nonzero_exit_raises_short_error_without_audio(
        self, mock_config, tmp_path
    ):
        script = tmp_path / "fail.sh"
        script.write_text("#!/bin/sh\necho 'model not found' >&2\nexit 1\n")
        script.chmod(0o755)
        mock_config.transcribe_command = str(script)
        audio_marker = b"SECRET_AUDIO_BYTES_12345"

        with pytest.raises(RuntimeError, match="exit 1") as exc_info:
            await transcribe.transcribe_voice(audio_marker)

        assert "model not found" in str(exc_info.value)
        assert "SECRET_AUDIO_BYTES_12345" not in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_command_timeout_raises_and_cleans_up(
        self, mock_config, tmp_path, monkeypatch
    ):
        record_file = tmp_path / "timeout_path.txt"
        script = tmp_path / "slow.sh"
        script.write_text(f'#!/bin/sh\nprintf "%s" "$1" > "{record_file}"\nsleep 10\n')
        script.chmod(0o755)
        mock_config.transcribe_command = str(script)
        monkeypatch.setattr(transcribe, "TRANSCRIBE_COMMAND_TIMEOUT", 0.2)

        with pytest.raises(RuntimeError, match="timed out"):
            await transcribe.transcribe_voice(b"OggS-slow-audio")

        if record_file.exists():
            from pathlib import Path

            assert not Path(record_file.read_text()).exists()
