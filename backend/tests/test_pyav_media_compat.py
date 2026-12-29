from __future__ import annotations

from pathlib import Path
import wave

import av
import numpy as np
import pytest

from services.audio_trim import trim_audio_file
from services.media_probe import first_audio_codec, probe_file, video_fps
from services.retake_pipeline.rgb_stitch import _decode_span, write_rgb_video


def test_exported_video_keeps_fractional_frame_rate_and_exact_late_seek(tmp_path: Path) -> None:
    dest = tmp_path / "fractional.mp4"
    fps = 24000 / 1001
    frames = (np.full((48, 64, 3), index * 3, dtype=np.uint8) for index in range(75))
    write_rgb_video(dest, frames, fps=fps, width=64, height=48)

    kind, _, asset = probe_file(dest)
    assert kind == "video"
    assert asset.metadata.fps == pytest.approx(fps)
    assert video_fps(dest) == pytest.approx(fps)
    assert asset.metadata.durationMs == pytest.approx(75 / fps * 1000, abs=2)
    decoded = list(_decode_span(str(dest), 55, 60))
    assert len(decoded) == 5
    for index, pixels in enumerate(decoded, start=55):
        assert float(pixels.mean()) == pytest.approx(index * 3, abs=3)


def test_trimmed_audio_keeps_decodable_samples_and_probe_duration(tmp_path: Path) -> None:
    source, dest = tmp_path / "source.wav", tmp_path / "trim.wav"
    with wave.open(str(source), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(48000)
        wav.writeframes(bytes(48000 * 2))
    trim_audio_file(source, dest, 0.25, 0.75)

    kind, _, asset = probe_file(dest)
    assert kind == "audio"
    assert asset.metadata.durationMs == pytest.approx(500, abs=1)
    assert first_audio_codec(dest) == "pcm_s16le"
    with av.open(str(dest)) as container:
        assert sum(frame.samples for frame in container.decode(audio=0)) == 24000
