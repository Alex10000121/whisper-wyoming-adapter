# Whisper OpenAI API → Wyoming ASR

Wyoming protocol server that forwards captured audio to an existing OpenAI-compatible Whisper API. No model is downloaded or loaded.

## DGX Spark

ARM64 image, no CUDA dependency:

```bash
docker build --platform linux/arm64 -t whisper-wyoming-adapter .
docker run --rm -p 10300:10300 \
  -e API_BASE_URL=http://192.168.4.111:8002/v1 \
  -e MODEL=whisper-1 whisper-wyoming-adapter
```

Add the Wyoming integration in Home Assistant using the DGX Spark host and TCP port `10300`.

## Configuration

See `.env.example`. Optional API key is sent as Bearer authentication. The server advertises a Whisper ASR service through Wyoming `Info` and handles `AudioStart`, `AudioChunk`, `AudioStop` followed by a `Transcript`.

The adapter currently targets standard mono/stereo PCM audio chunks sent by Wyoming clients. It assembles a WAV in memory and submits it as `multipart/form-data` to `/audio/transcriptions`.

## Important

This is a protocol bridge only. Upstream inference remains on `192.168.4.111:8002`.
