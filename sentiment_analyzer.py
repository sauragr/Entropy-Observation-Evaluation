# sentiment_analyzer.py
import json
import logging
import random
import time
from pathlib import Path
from typing import Any, Dict, Optional

from google import genai
from google.genai import types

logger = logging.getLogger("EntropySentiment")

MODEL = "gemini-3.5-flash-lite"
SKIP_STORIES = {"never_connected", "machine"}
SENTIMENTS = {"positive", "neutral", "negative"}
POSITIVE_SIGNALS = ["agreed_to_next_step", "asked_interested_questions", "warm_or_friendly_tone"]
NEGATIVE_SIGNALS = ["annoyed_or_angry_tone", "asked_to_stop_or_not_call", "repeated_refusal", "hung_up_abruptly"]
SCORE_BANDS = {"positive": (0.3, 1.0), "neutral": (-0.2, 0.2), "negative": (-1.0, -0.3)}

PROMPT = """
You are a quality analyst for an outbound voice AI agent. Listen to this stereo call recording.
The LEFT channel is the AI agent. The RIGHT channel is the customer.

Judge sentiment from how people sound (tone, pace, sighs, interruptions, raised voice) as well as what they say.
Judge the customer's sentiment across the whole conversation, not just the closing words: a polite "okay, bye"
at the end does not make an otherwise engaged call neutral.

Customer sentiment labels - pick the one that fits best:
- "positive": the customer is receptive or engaged. ANY of these is enough: agrees to a callback, follow-up,
  appointment or booking; asks interested questions about the offer (price, cover, family members, next steps);
  shares details willingly; thanks the agent warmly; sounds friendly, warm or upbeat.
- "neutral": the customer is flat or brief without clear warmth or irritation. Examples: short factual answers,
  a calm and polite "not interested" or "call later", the call ends before any real exchange.
- "negative": the customer is unhappy. ANY of these: sounds annoyed, impatient, angry or sarcastic; repeats a
  refusal; asks the agent to stop, to not call again, or to remove their number; hangs up abruptly mid-sentence;
  complains about the call or the company.

Score anchors for "customer_sentiment_score" (use the full range; do not default to 0.0):
- 0.7 to 1.0: clearly happy or keen, e.g. eagerly books an appointment.
- 0.3 to 0.6: receptive, e.g. agrees to a follow-up, asks interested questions.
- -0.2 to 0.2: neutral.
- -0.6 to -0.3: irritated or impatient.
- -1.0 to -0.7: angry, hostile or abusive.

Return strictly a JSON object with these fields:
- "signals": object of true/false flags for what the CUSTOMER did anywhere in the call (not only at the end):
  - "agreed_to_next_step": agreed to a callback, follow-up, appointment, booking or a time to talk.
  - "asked_interested_questions": asked about the offer, price, cover, family members or next steps.
  - "warm_or_friendly_tone": sounded friendly, warm, upbeat or thanked the agent warmly.
  - "annoyed_or_angry_tone": sounded annoyed, impatient, angry or sarcastic.
  - "asked_to_stop_or_not_call": asked the agent to stop, not to call again, or to remove their number.
  - "repeated_refusal": said no / not interested more than once.
  - "hung_up_abruptly": cut the call mid-sentence or without a goodbye.
- "customer_sentiment": "positive", "neutral" or "negative" per the labels above.
- "customer_sentiment_score": number from -1.0 to 1.0 per the anchors above, consistent with the label.
- "customer_trajectory": short phrase for how the customer's mood changed, e.g. "neutral -> negative".
- "agent_tone": one or two words for the agent's tone, e.g. "polite", "robotic", "pushy".
- "frustration_detected": true if the customer audibly became frustrated, annoyed or angry, else false.
- "frustration_onset": "m:ss" timestamp where frustration started, or null.
- "caused_by_agent": true if negative sentiment or frustration was caused or made worse by the agent's behaviour:
  continuing to pitch after the customer said no or asked to stop, talking over the customer, repeating itself,
  sounding robotic, long silences, pushing. If the customer refused and the agent kept going, this is true.
  false only if the customer was negative regardless of the agent (e.g. annoyed from the first word and the agent
  closed politely), or there was no negative sentiment.
- "key_moments": list of at most 4 objects {"t": "m:ss", "speaker": "agent" or "customer", "note": short description}.
- "reason": one or two sentences explaining the verdict.
"""


def is_transient(error_str: str) -> bool:
    """Rate limits (429) and model overload (503) are worth retrying; anything else is not."""
    return any(code in error_str for code in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE"))


def not_evaluable(reason: str) -> Dict[str, Any]:
    return {"status": "not_evaluable", "reason": reason}


class AudioSentimentAnalyzer:
    """
    Sends recording.wav to Gemini and returns customer/agent sentiment for the call.
    Skips calls with unreadable audio or no conversation, without calling the model.
    """

    def __init__(self, wav_path: Path, audio_metrics: Dict[str, Any], call_story: str,
                 client: Optional[genai.Client] = None):
        self.wav_path = Path(wav_path)
        self.audio_metrics = audio_metrics
        self.call_story = call_story
        self.client = client

    def analyze(self) -> Dict[str, Any]:
        if not self.audio_metrics.get("audio_verified") or not self.wav_path.exists():
            return not_evaluable("Recording could not be read; sentiment not evaluated.")
        if self.call_story in SKIP_STORIES:
            return not_evaluable(f"Call story '{self.call_story}' has no conversation to judge.")

        audio_part = types.Part.from_bytes(data=self.wav_path.read_bytes(), mime_type="audio/wav")
        client = self.client or genai.Client()

        max_retries = 4
        base_delay = 4.0
        for attempt in range(max_retries + 1):
            try:
                response = client.models.generate_content(
                    model=MODEL,
                    contents=[PROMPT, audio_part],
                    # temperature 0 keeps verdicts as repeatable as the model allows
                    config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.0),
                )
                return self._normalise(json.loads(response.text))
            except Exception as e:
                error_str = str(e)
                if is_transient(error_str) and attempt < max_retries:
                    time.sleep(base_delay * (2 ** attempt) + random.uniform(0.5, 2.0))
                    continue
                logger.warning(f"Sentiment analysis failed for {self.wav_path}: {error_str}")
                return not_evaluable(f"Sentiment analysis failed after {attempt} retries: {error_str}")

    @staticmethod
    def _label_from_signals(model_label: str, signals: Dict[str, bool], frustrated: bool) -> str:
        """
        Applies the label rubric in code. The model reliably reports what happened (the signals) but tends to
        call everything "neutral", so the label comes from the signals; the model's label only breaks ties.
        """
        positive = any(signals.get(k) for k in POSITIVE_SIGNALS)
        negative = frustrated or any(signals.get(k) for k in NEGATIVE_SIGNALS)
        if positive and not negative:
            return "positive"
        if negative and not positive:
            return "negative"
        if positive and negative:
            return model_label  # mixed call: trust the model's overall read
        return "neutral"

    @staticmethod
    def _normalise(raw: Dict[str, Any]) -> Dict[str, Any]:
        """Coerces the model's JSON into a stable shape so downstream code can rely on it."""
        model_label = str(raw.get("customer_sentiment", "")).lower()
        if model_label not in SENTIMENTS:
            return not_evaluable(f"Model returned an unrecognised sentiment: {raw.get('customer_sentiment')!r}")

        raw_signals = raw.get("signals") if isinstance(raw.get("signals"), dict) else {}
        signals = {k: bool(raw_signals.get(k, False)) for k in POSITIVE_SIGNALS + NEGATIVE_SIGNALS}
        frustrated = bool(raw.get("frustration_detected", False))
        sentiment = AudioSentimentAnalyzer._label_from_signals(model_label, signals, frustrated)

        try:
            score = float(raw.get("customer_sentiment_score", 0.0))
        except (TypeError, ValueError):
            score = 0.0
        low, high = SCORE_BANDS[sentiment]  # keep the score consistent with the label
        score = max(low, min(high, score))

        moments = raw.get("key_moments") or []
        if not isinstance(moments, list):
            moments = []

        return {
            "status": "evaluated",
            "customer_sentiment": sentiment,
            "customer_sentiment_score": round(score, 2),
            "model_sentiment": model_label,
            "signals": signals,
            "customer_trajectory": raw.get("customer_trajectory") or "",
            "agent_tone": raw.get("agent_tone") or "",
            "frustration_detected": frustrated,
            "frustration_onset": raw.get("frustration_onset"),
            "caused_by_agent": bool(raw.get("caused_by_agent", False)),
            "key_moments": [m for m in moments[:4] if isinstance(m, dict)],
            "reason": raw.get("reason") or "",
        }
