"""WebSocket audio framing. One raw Opus packet per binary message."""
import asyncio
import ctypes as c
from functools import lru_cache


@lru_cache(maxsize=1)
def _opus():
    lib = c.CDLL("libopus.so.0")
    lib.opus_encoder_create.argtypes = [c.c_int, c.c_int, c.c_int, c.POINTER(c.c_int)]
    lib.opus_encoder_create.restype = c.c_void_p
    lib.opus_encoder_ctl.argtypes = [c.c_void_p, c.c_int]
    lib.opus_encode.argtypes = [c.c_void_p, c.c_char_p, c.c_int, c.c_void_p, c.c_int]
    lib.opus_encoder_destroy.argtypes = [c.c_void_p]
    lib.opus_encoder_destroy.restype = None
    return lib


async def opus_packets(stream, rate):
    """Encode mono PCM16 in 20 ms frames, flushing codec delay at EOF."""
    lib = _opus()
    error = c.c_int()
    encoder = lib.opus_encoder_create(rate, 1, 2048, c.byref(error))  # OPUS_APPLICATION_VOIP
    if not encoder:
        raise RuntimeError(f"Opus init failed: {error.value}")
    try:
        delay = c.c_int()
        if (lib.opus_encoder_ctl(encoder, 4002, c.c_int(32000)) or
                lib.opus_encoder_ctl(encoder, 4027, c.byref(delay))):
            raise RuntimeError("Opus bitrate/lookahead configuration failed")
        samples = rate // 50
        size = samples * 2
        out = c.create_string_buffer(1275)
        buf = bytearray()

        def encode():
            count = lib.opus_encode(encoder, bytes(buf[:size]), samples, out, len(out))
            if count < 0:
                raise RuntimeError(f"Opus encoding failed: {count}")
            del buf[:size]
            return out.raw[:count]

        async for data in stream:
            buf.extend(data)
            while len(buf) >= size:
                yield encode()
            await asyncio.sleep(0)
        buf.extend(bytes(2 * delay.value))
        buf.extend(bytes(-len(buf) % size))
        while buf:
            yield encode()
    finally:
        lib.opus_encoder_destroy(encoder)


async def receive_ack(socket, sent_at):
    """Measure the return trip to a cooperating client, independent of send()."""
    import time
    try:
        async with asyncio.timeout(3):
            while True:
                event = await socket.receive_json()
                if isinstance(event, dict) and event.get("type") == "audio_ack":
                    return round((time.perf_counter() - sent_at) * 1000, 2)
    except (TimeoutError, ValueError, RuntimeError, KeyError, OSError):
        return None
