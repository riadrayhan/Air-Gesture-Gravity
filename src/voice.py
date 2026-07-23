"""Voice search: mic -> speech-to-text (Google Web Speech via
SpeechRecognition). One listener runs per request in a background thread
so the camera loop never blocks.
"""

import threading

from . import config


def available():
    """True when the speech_recognition stack is importable."""
    try:
        import speech_recognition  # noqa: F401
        return True
    except Exception:
        return False


class VoiceListener:
    """One-shot mic capture. status: 'listening' -> 'thinking' -> 'ok' | 'error'."""

    def __init__(self):
        self.status = "listening"
        self.text = ""
        self.error = ""
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            import speech_recognition as sr
            rec = sr.Recognizer()
            rec.dynamic_energy_threshold = True
            with sr.Microphone() as source:
                rec.adjust_for_ambient_noise(source, duration=0.4)
                audio = rec.listen(source,
                                   timeout=config.VOICE_TIMEOUT,
                                   phrase_time_limit=config.VOICE_PHRASE_LIMIT)
            self.status = "thinking"
            self.text = rec.recognize_google(
                audio, language=config.VOICE_LANGUAGE).strip()
            self.status = "ok" if self.text else "error"
            if not self.text:
                self.error = "didn't catch that - try again"
        except Exception as exc:
            name = type(exc).__name__
            if name == "WaitTimeoutError":
                self.error = "no speech heard - try again"
            elif name == "UnknownValueError":
                self.error = "didn't catch that - try again"
            elif name == "RequestError":
                self.error = "no internet for speech service"
            else:
                self.error = str(exc).split("\n")[0][:60] or name
            self.status = "error"
