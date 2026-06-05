"""端到端语音助手: 语音输入 -> 语音识别 -> 智能理解 -> 结果反馈。

流程:
  1. 加载训练好的语音识别模型 checkpoint
  2. 对输入 wav 预处理 + 特征提取 -> 模型分类得到意图
  3. 根据意图路由:
       - local: 返回本地动作话术
       - llm:   调用大模型 API 生成自然语言回答 (支持多轮上下文)
  4. 可选: 用 TTS 把回复合成语音输出 (espeak-ng)
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from typing import Optional

import torch

from .config import CKPT_DIR, DEFAULT_CONFIG, Config
from .data.commands import INTENT_BY_NAME, index_to_label
from .features.extract import extract_features, feature_dim
from .llm.client import LLMClient
from .models.networks import build_model
from .preprocessing.preprocess import load_and_preprocess


@dataclass
class AssistantResult:
    intent: str
    intent_label: str
    confidence: float
    route: str
    response: str
    latency_ms: float


class VoiceAssistant:
    def __init__(self, checkpoint: Optional[str] = None, cfg: Config = DEFAULT_CONFIG,
                 llm: Optional[LLMClient] = None):
        self.cfg = cfg
        self.device = torch.device(cfg.train.device)
        self.checkpoint = checkpoint or self._default_ckpt()
        self.llm = llm or LLMClient()
        self._load_model()

    def _default_ckpt(self) -> str:
        tag = f"{self.cfg.train.model}_{self.cfg.feature.feature_type}"
        return os.path.join(CKPT_DIR, f"{tag}.pth")

    def _load_model(self) -> None:
        if not os.path.exists(self.checkpoint):
            raise FileNotFoundError(
                f"未找到模型 checkpoint: {self.checkpoint}\n请先运行 `python -m src.train`。"
            )
        ckpt = torch.load(self.checkpoint, map_location=self.device)
        self.feature_type = ckpt["feature_type"]
        n_feat = ckpt.get("n_feat", feature_dim(self.cfg.feature, self.feature_type))
        self.model = build_model(ckpt["model"], n_feat).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

    # ------------------------------------------------------------------
    def recognize(self, wav_path: str) -> tuple[str, float]:
        """语音识别: 返回 (意图名, 置信度)。"""
        y = load_and_preprocess(wav_path, self.cfg.audio)
        feat = extract_features(y, self.cfg.audio, self.cfg.feature, self.feature_type)
        x = torch.from_numpy(feat).unsqueeze(0).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probs = torch.softmax(self.model(x), dim=1)[0]
        idx = int(probs.argmax())
        return index_to_label(idx), float(probs[idx])

    def respond(self, intent_name: str) -> tuple[str, str]:
        """根据意图生成回复, 返回 (route, response)。"""
        intent = INTENT_BY_NAME[intent_name]
        if intent.route == "llm":
            text = self.llm.chat(intent.phrases[0], extra_prompt=intent.llm_prompt)
            return "llm", text
        return "local", intent.response

    def process(self, wav_path: str, speak: bool = False) -> AssistantResult:
        """完整处理一条语音输入。"""
        t0 = time.time()
        intent_name, conf = self.recognize(wav_path)
        route, response = self.respond(intent_name)
        latency = (time.time() - t0) * 1000.0
        result = AssistantResult(
            intent=intent_name,
            intent_label=INTENT_BY_NAME[intent_name].label,
            confidence=conf,
            route=route,
            response=response,
            latency_ms=latency,
        )
        if speak:
            self.speak(response)
        return result

    @staticmethod
    def speak(text: str, out_wav: Optional[str] = None) -> Optional[str]:
        """用 espeak-ng 把文本合成语音 (可选)。"""
        if shutil.which("espeak-ng") is None:
            return None
        cmd = ["espeak-ng", "-v", "cmn", "-s", "150"]
        if out_wav:
            cmd += ["-w", out_wav]
        cmd.append(text)
        subprocess.run(cmd, check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return out_wav
