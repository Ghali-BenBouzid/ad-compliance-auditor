import logging
import os
import tempfile

import yt_dlp

from backend.src.transcript.base import Insights

logger = logging.getLogger("warden.transcript.local")


class LocalTranscriptProvider:
    """Free local provider: yt-dlp download -> Whisper transcript -> easyOCR on sampled frames.

    ponytail: whisper_model size and frame_interval_s are the accuracy/speed knobs.
    Defaults are deliberately cheap ('small' model, 1 frame / 5s); raise if accuracy matters.
    """

    def __init__(self, whisper_model: str = "small", frame_interval_s: int = 5):
        self.whisper_model = whisper_model
        self.frame_interval_s = frame_interval_s

    def get_insights(self, video_url: str) -> Insights:
        path = self._download(video_url)
        try:
            transcript = self._transcribe(path)
            ocr_text = self._ocr_frames(path)
        finally:
            if os.path.exists(path):
                os.remove(path)
        return {
            "transcript": transcript,
            "ocr_text": ocr_text,
            "video_metadata": {"platform": "youtube"},
        }

    def _download(self, url: str) -> str:
        out = os.path.join(tempfile.gettempdir(), "warden_video.mp4")
        opts = {
            "format": "best",
            "outtmpl": out,
            "quiet": True,
            "no_warnings": True,
            "extractor_args": {"youtube": {"player_client": ["android", "web"]}},
        }
        logger.info("Downloading %s", url)
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([url])
        return out

    def _transcribe(self, path: str) -> str:
        from faster_whisper import WhisperModel
        logger.info("Transcribing with Whisper (%s)", self.whisper_model)
        model = WhisperModel(self.whisper_model, device="cpu", compute_type="int8")
        segments, _ = model.transcribe(path)
        return " ".join(seg.text.strip() for seg in segments).strip()

    def _ocr_frames(self, path: str) -> list[str]:
        import cv2
        import easyocr
        logger.info("Running easyOCR on sampled frames")
        reader = easyocr.Reader(["en"], gpu=False)
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        step = max(1, int(fps * self.frame_interval_s))
        texts: list[str] = []
        seen: set[str] = set()
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % step == 0:
                for line in reader.readtext(frame, detail=0):
                    line = line.strip()
                    if line and line not in seen:
                        seen.add(line)
                        texts.append(line)
            i += 1
        cap.release()
        return texts
