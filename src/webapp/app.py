"""简易 Web UI: 上传/选择语音文件 -> 显示识别意图与助手回复。

用法:
    python -m src.webapp.app
然后浏览器访问 http://127.0.0.1:5000
"""
from __future__ import annotations

import glob
import os
import tempfile

from flask import Flask, jsonify, render_template, request

from ..assistant import VoiceAssistant
from ..config import PROCESSED_DIR
from ..llm.client import LLMClient

app = Flask(__name__)

# 延迟初始化, 避免无 checkpoint 时启动即崩溃
_assistant: VoiceAssistant | None = None


def get_assistant() -> VoiceAssistant:
    global _assistant
    if _assistant is None:
        _assistant = VoiceAssistant(llm=LLMClient())
    return _assistant


@app.route("/")
def index():
    samples = sorted(glob.glob(os.path.join(PROCESSED_DIR, "*", "*.wav")))
    # 每类取前两条做示例
    by_cls: dict[str, list[str]] = {}
    for s in samples:
        cls = os.path.basename(os.path.dirname(s))
        by_cls.setdefault(cls, [])
        if len(by_cls[cls]) < 2:
            by_cls[cls].append(s)
    examples = [p for ps in by_cls.values() for p in ps]
    return render_template("index.html", examples=examples)


@app.route("/recognize", methods=["POST"])
def recognize():
    try:
        assistant = get_assistant()
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 400

    sample = request.form.get("sample")
    if sample and os.path.exists(sample):
        wav_path = sample
    elif "file" in request.files:
        f = request.files["file"]
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        f.save(tmp.name)
        wav_path = tmp.name
    else:
        return jsonify({"error": "未提供语音文件"}), 400

    r = assistant.process(wav_path)
    return jsonify({
        "intent": r.intent,
        "intent_label": r.intent_label,
        "confidence": round(r.confidence, 3),
        "route": r.route,
        "response": r.response,
        "latency_ms": round(r.latency_ms, 1),
        "wav": os.path.basename(wav_path),
    })


@app.route("/reset", methods=["POST"])
def reset():
    get_assistant().llm.reset()
    return jsonify({"ok": True})


def main() -> None:
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "5000"))
    app.run(host=host, port=port, debug=False)


if __name__ == "__main__":
    main()
