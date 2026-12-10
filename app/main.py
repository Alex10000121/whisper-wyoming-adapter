import asyncio
import io
import logging
import os
import wave

import httpx
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.event import Event
from wyoming.info import Describe, Info, AsrProgram, AsrModel, Attribution
from wyoming.server import AsyncEventHandler, AsyncServer

BASE_URL = os.getenv("API_BASE_URL", "http://192.168.4.111:8002/v1").rstrip("/")
API_KEY = os.getenv("API_KEY", "")
MODEL = os.getenv("MODEL", "whisper-1")
TIMEOUT = float(os.getenv("TIMEOUT", "300"))
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "10300"))
LANGUAGE = os.getenv("LANGUAGE", "")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
_LOGGER = logging.getLogger("whisper-wyoming")


def make_wav(chunks: list[bytes], rate: int, width: int, channels: int) -> bytes:
    buff = io.BytesIO()
    with wave.open(buff, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(width)
        wav.setframerate(rate)
        for chunk in chunks:
            wav.writeframesraw(chunk)
    return buff.getvalue()


class Handler(AsyncEventHandler):
    def __init__(self, reader, writer):
        super().__init__(reader, writer)
        self.audio_chunks: list[bytes] = []
        self.audio_rate = 16000
        self.audio_width = 2
        self.audio_channels = 1

    async def handle_event(self, event: Event) -> bool:
        if Describe.is_type(event.type):
            info = Info(
                asr=[
                    AsrProgram(
                        name="whisper-api",
                        description="Remote OpenAI-compatible Whisper API",
                        attribution=Attribution(name="OpenAI-compatible Whisper API", url="https://platform.openai.com/docs/api-reference/audio"),
                        installed=True,
                        version="1.0.0",
                        models=[AsrModel(name=MODEL, description="Remote model", attribution=Attribution(name="OpenAI-compatible Whisper API", url="https://platform.openai.com/docs/api-reference/audio"), installed=True, version="1.0.0", languages=[LANGUAGE] if LANGUAGE else [])],
                    )
                ]
            )
            await self.write_event(info.event())
            return True

        if AudioStart.is_type(event.type):
            start = AudioStart.from_event(event)
            self.audio_chunks = []
            self.audio_rate = start.rate
            self.audio_width = start.width
            self.audio_channels = start.channels
            return True

        if AudioChunk.is_type(event.type):
            chunk = AudioChunk.from_event(event)
            self.audio_chunks.append(chunk.audio)
            return True

        if AudioStop.is_type(event.type):
            if not self.audio_chunks:
                _LOGGER.warning("Received empty audio stream")
                return True
            audio = make_wav(self.audio_chunks, self.audio_rate, self.audio_width, self.audio_channels)
            headers = {"Authorization": f"Bearer {API_KEY}"} if API_KEY else {}
            files = {"file": ("wyoming-audio.wav", audio, "audio/wav")}
            data = {"model": MODEL}
            if LANGUAGE:
                data["language"] = LANGUAGE
            try:
                async with httpx.AsyncClient(timeout=TIMEOUT) as client:
                    response = await client.post(f"{BASE_URL}/audio/transcriptions", headers=headers, data=data, files=files)
                    response.raise_for_status()
                payload = response.json()
                transcript = payload.get("text", "") if isinstance(payload, dict) else str(payload)
                from wyoming.asr import Transcript
                await self.write_event(Transcript(text=transcript.strip()).event())
            except Exception:
                _LOGGER.exception("Whisper transcription failed")
                from wyoming.asr import Transcript
                await self.write_event(Transcript(text="").event())
            finally:
                self.audio_chunks = []
            return True

        return True


async def main():
    server = AsyncServer.from_uri(f"tcp://{HOST}:{PORT}")
    _LOGGER.info("Whisper Wyoming adapter listening on %s:%s, upstream=%s", HOST, PORT, BASE_URL)
    await server.run(Handler)


if __name__ == "__main__":
    asyncio.run(main())
