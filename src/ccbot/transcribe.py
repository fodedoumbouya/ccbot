"""Voice-to-text transcription via local command or OpenAI's audio API.

Provides a single async function to transcribe voice messages:
  - When CCBOT_TRANSCRIBE_COMMAND is set, writes OGG bytes to a temp file and
    runs the command directly via asyncio.create_subprocess_exec (no shell).
  - Otherwise, sends audio to OpenAI's gpt-4o-transcribe endpoint via httpx.

Key function: transcribe_voice(ogg_data) -> str
"""

import asyncio
import logging
import os
import shlex
import signal
import tempfile
from pathlib import Path

import httpx

from .config import config

logger = logging.getLogger(__name__)

# Timeout (seconds) for local transcription subprocess
TRANSCRIBE_COMMAND_TIMEOUT = 300.0

_client: httpx.AsyncClient | None = None


def _get_client() -> httpx.AsyncClient:
    """Return a lazily-initialized httpx client singleton."""
    global _client
    if _client is None or _client.is_closed:
        _client = httpx.AsyncClient(timeout=30.0)
    return _client


def _write_temp_ogg(ogg_data: bytes) -> str:
    """Write OGG bytes to a temporary file and return its path."""
    with tempfile.NamedTemporaryFile(suffix=".ogg", delete=False) as tmp:
        tmp.write(ogg_data)
        return tmp.name


async def _transcribe_with_command(ogg_data: bytes, command: str) -> str:
    """Transcribe OGG voice data by invoking a local command with a temp file path."""
    args = shlex.split(command)
    if not args:
        raise ValueError("Empty transcription command")

    tmp_path = await asyncio.to_thread(_write_temp_ogg, ogg_data)
    try:
        proc = await asyncio.create_subprocess_exec(
            *args,
            tmp_path,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        try:
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(),
                timeout=TRANSCRIBE_COMMAND_TIMEOUT,
            )
        except TimeoutError:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await proc.wait()
            raise RuntimeError(
                f"Transcription command timed out after {TRANSCRIBE_COMMAND_TIMEOUT:g}s"
            ) from None

        if proc.returncode != 0:
            err_msg = stderr.decode("utf-8", errors="replace").strip()
            if len(err_msg) > 200:
                err_msg = err_msg[:200] + "…"
            detail = f": {err_msg}" if err_msg else ""
            raise RuntimeError(
                f"Transcription command failed (exit {proc.returncode}){detail}"
            )

        text = stdout.decode("utf-8", errors="replace").strip()
        if not text:
            raise ValueError("Empty transcription returned by command")
        return text
    finally:
        await asyncio.to_thread(Path(tmp_path).unlink, missing_ok=True)


async def transcribe_voice(ogg_data: bytes) -> str:
    """Transcribe OGG voice data to text via local command or OpenAI API.

    Raises:
        httpx.HTTPStatusError: On OpenAI API errors (401, 429, 5xx, etc.)
        RuntimeError: If the local command exits non-zero or times out.
        ValueError: If transcription output is empty.
    """
    if config.transcribe_command:
        return await _transcribe_with_command(ogg_data, config.transcribe_command)

    url = f"{config.openai_base_url.rstrip('/')}/audio/transcriptions"
    client = _get_client()
    response = await client.post(
        url,
        headers={"Authorization": f"Bearer {config.openai_api_key}"},
        files={"file": ("voice.ogg", ogg_data, "audio/ogg")},
        data={"model": "gpt-4o-transcribe"},
    )
    response.raise_for_status()

    text = response.json().get("text", "").strip()
    if not text:
        raise ValueError("Empty transcription returned by API")
    return text


async def close_client() -> None:
    """Close the httpx client (call on shutdown)."""
    global _client
    if _client is not None and not _client.is_closed:
        await _client.aclose()
        _client = None
