import json
import os
from flask import Flask, Response, jsonify, render_template, request, stream_with_context
from groq import Groq

app = Flask(__name__)

MODEL_NAME = "openai/gpt-oss-20b"
SYSTEM_PROMPT = (
    "You are Arati's GPT, a helpful, clear, and beginner-friendly AI assistant."
)


def get_groq_client():
    api_key = os.environ.get("GROO_API_KEY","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")
    if not api_key:
        raise ValueError(
            "Missing API key. Set GROO_API_KEY (or GROQ_API_KEY) in your environment variables."
        )
    return Groq(api_key=api_key)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    raw_messages = data.get("messages", [])

    if not isinstance(raw_messages, list):
        return jsonify({"error": "Invalid messages payload."}), 400

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for msg in raw_messages[-20:]:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content = msg.get("content")
        if role in ("user", "assistant") and isinstance(content, str) and content.strip():
            messages.append({"role": role, "content": content.strip()})

    if len(messages) == 1:
        return jsonify({"error": "Please enter a message."}), 400

    try:
        client = get_groq_client()
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 500

    def generate():
        try:
            stream = client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                temperature=0.7,
                stream=True,
            )
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                content = getattr(delta, "content", None)
                if content:
                    yield f"data:{json.dumps(content)}\n\n"
        except Exception as exc:
            yield f"data:{json.dumps({'error': str(exc)})}\n\n"
        finally:
            yield "data:[DONE]\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)