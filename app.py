"""Provenance Guard — Flask backend.

A multi-signal AI-content attribution service:
  GET  /        -> interactive demo home page (exercises every endpoint)
  POST /submit  -> classify text, return attribution + confidence + label
  POST /appeal  -> contest a classification, flip status to under_review
  GET  /log     -> structured audit log (newest first)
  GET  /health  -> liveness check
"""
from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from groq import Groq

import audit
from scoring import make_label, score_confidence
from signals import signal_llm, signal_stylometry

load_dotenv()

app = Flask(__name__)

# Rate limiting: realistic for a writer submitting their own work, while blocking
# scripted floods. See README "Rate Limiting" for the reasoning behind 10/min,
# 100/hour, 300/day.
limiter = Limiter(
    get_remote_address,
    app=app,
    default_limits=[],
    storage_uri="memory://",
)

# One reusable Groq client.
_groq_client = Groq(api_key=os.environ["GROQ_API_KEY"]) if os.environ.get("GROQ_API_KEY") else None

audit.init_db()


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


@app.route("/", methods=["GET"])
def home():
    """Interactive demo page that drives /submit, /appeal, and /log live."""
    return render_template("index.html")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "groq_configured": _groq_client is not None})


@app.route("/submit", methods=["POST"])
@limiter.limit("10 per minute;100 per hour;300 per day")
def submit():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    creator_id = (data.get("creator_id") or "").strip()

    if not text:
        return jsonify({"error": "Field 'text' is required and must be non-empty."}), 400
    if not creator_id:
        return jsonify({"error": "Field 'creator_id' is required."}), 400

    # --- Signal 1: LLM (semantic) ---
    llm = signal_llm(text, client=_groq_client)
    # --- Signal 2: Stylometry (structural) ---
    style = signal_stylometry(text)

    # --- Combine into a calibrated confidence score ---
    scored = score_confidence(llm["p_ai"], style["style_ai"])

    # --- Transparency label ---
    label = make_label(scored["attribution"], scored["confidence"])

    content_id = str(uuid.uuid4())
    timestamp = _now_iso()

    audit.log_classification(
        content_id=content_id,
        creator_id=creator_id,
        timestamp=timestamp,
        attribution=scored["attribution"],
        confidence=scored["confidence"],
        llm_score=llm["p_ai"],
        stylometry_score=style["style_ai"],
        details={
            "label": label,
            "llm_rationale": llm["rationale"],
            "llm_ok": llm["ok"],
            "stylometry_metrics": style["metrics"],
            "p_ai": scored["p_ai"],
            "signal_gap": scored["signal_gap"],
            "signals_disagree": scored["signals_disagree"],
        },
    )

    return jsonify(
        {
            "content_id": content_id,
            "creator_id": creator_id,
            "timestamp": timestamp,
            "attribution": scored["attribution"],
            "confidence": scored["confidence"],
            "p_ai": scored["p_ai"],
            "signals": {
                "llm": {"p_ai": llm["p_ai"], "rationale": llm["rationale"], "ok": llm["ok"]},
                "stylometry": {"style_ai": style["style_ai"], "metrics": style["metrics"]},
            },
            "signals_disagree": scored["signals_disagree"],
            "label": label,
            "status": "classified",
        }
    )


@app.route("/appeal", methods=["POST"])
@limiter.limit("20 per hour")
def appeal():
    data = request.get_json(silent=True) or {}
    content_id = (data.get("content_id") or "").strip()
    creator_reasoning = (data.get("creator_reasoning") or "").strip()

    if not content_id:
        return jsonify({"error": "Field 'content_id' is required."}), 400
    if not creator_reasoning:
        return jsonify({"error": "Field 'creator_reasoning' is required."}), 400

    original = audit.get_classification(content_id)
    if original is None:
        return jsonify({"error": f"No classification found for content_id '{content_id}'."}), 404

    audit.log_appeal(
        content_id=content_id,
        creator_id=original.get("creator_id", ""),
        timestamp=_now_iso(),
        creator_reasoning=creator_reasoning,
        original=original,
    )

    return jsonify(
        {
            "content_id": content_id,
            "status": "under_review",
            "message": (
                "Your appeal has been received and logged alongside the original "
                "decision. The content status is now 'under review' pending human "
                "evaluation."
            ),
            "original_decision": {
                "attribution": original.get("attribution"),
                "confidence": original.get("confidence"),
            },
        }
    )


@app.route("/log", methods=["GET"])
def log():
    try:
        limit = int(request.args.get("limit", 50))
    except (TypeError, ValueError):
        limit = 50
    return jsonify({"entries": audit.get_log(limit=limit)})


@app.errorhandler(429)
def ratelimit_handler(e):
    return (
        jsonify(
            {
                "error": "rate_limit_exceeded",
                "message": f"Too many requests: {e.description}. Please slow down.",
            }
        ),
        429,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
