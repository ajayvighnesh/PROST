# models/emotion_detector.py

from transformers import pipeline


class EmotionDetector:
    # Labels of j-hartmann/emotion-english-distilroberta-base:
    # anger, disgust, fear, joy, neutral, sadness, surprise
    EMOTION_STYLES = {
        "joy": "bright and cheerful atmosphere, warm lighting, vibrant scene",
        "sadness": "soft and melancholic atmosphere, muted colors, gentle shadows",
        "anger": "dynamic and intense atmosphere, dramatic lighting, bold colors",
        "fear": "mysterious and tense atmosphere, dark shadows, eerie lighting",
        "surprise": "dramatic and energetic atmosphere, dynamic composition, striking colors",
        "disgust": "gloomy and uneasy atmosphere, sickly muted tones",
        "love": "warm and romantic atmosphere, soft glowing light, gentle colors",
        "neutral": "balanced and calm atmosphere, natural lighting, harmonious colors",
    }

    def __init__(self):
        self.device = "cpu"
        self.model_type = "j-hartmann/emotion-english-distilroberta-base"
        # Small model: run it on the CPU so the GPU stays free for image generation.
        self.emotion_classifier = pipeline(
            "text-classification",
            model=self.model_type,
            device=-1,
        )

    def get_emotion_style(self, emotion_label):
        return self.EMOTION_STYLES.get(emotion_label, "")

    def detect_emotion(self, text):
        """Returns (label, score), e.g. ("joy", 0.93)."""
        result = self.emotion_classifier(text)[0]
        return result["label"], float(result["score"])
