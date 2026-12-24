"""Run in a fresh process so PortAudio sees the current Core Audio device list."""
import json
import sys
import wave

import sounddevice as sd


def devices():
    return [{"id": i, "name": d["name"], "rate": int(d["default_samplerate"]),
             "channels": d["max_output_channels"]}
            for i, d in enumerate(sd.query_devices()) if d["max_output_channels"] > 0]


def output(name, path, volume):
    import numpy as np

    matches = [d for d in devices() if d["name"] == name]
    if len(matches) != 1:
        raise ValueError("输出设备已断开或有同名设备，请检查连接")
    device = matches[0]
    with wave.open(path, "rb") as wav:
        channels, rate, frames = wav.getnchannels(), wav.getframerate(), wav.getnframes()
        if wav.getsampwidth() != 2 or channels not in (1, 2) or not 0 < frames <= rate * 10:
            raise ValueError("仅支持最长 10 秒的 16 位 PCM WAV")
        samples = np.frombuffer(wav.readframes(frames), dtype="<i2").reshape(-1, channels)
    samples = samples.astype(np.float32) * (volume / 32768)
    if channels > device["channels"]:
        samples = samples.mean(axis=1, keepdims=True)
    elif channels == 1 and device["channels"] >= 2:
        samples = np.repeat(samples, 2, axis=1)
    target = device["rate"]
    if target != rate:
        positions = np.arange(round(len(samples) * target / rate)) * rate / target
        samples = np.column_stack([np.interp(positions, np.arange(len(samples)), col)
                                   for col in samples.T]).astype(np.float32)
    with sd.OutputStream(device=device["id"], samplerate=target, dtype="float32",
                         channels=samples.shape[1], latency="high") as stream:
        stream.write(samples)


if __name__ == "__main__":
    try:
        if len(sys.argv) == 1:
            print(json.dumps(devices()))
        else:
            output(sys.argv[1], sys.argv[2], float(sys.argv[3]))
    except Exception as exc:
        sys.exit(str(exc))
