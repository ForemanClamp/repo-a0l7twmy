"""大模型 API 交互模块。

支持多种 provider, 通过环境变量配置, 默认使用本地 Mock (无需联网/Key):
  - mock   : 本地规则式回复, 用于离线演示
  - openai : OpenAI GPT (需 OPENAI_API_KEY)
  - zhipu  : 智谱 AI GLM (需 ZHIPU_API_KEY)
  - dashscope : 阿里云通义千问 (需 DASHSCOPE_API_KEY)
  - qianfan/baidu : 百度文心 (需 QIANFAN_API_KEY)

环境变量:
  LLM_PROVIDER (默认 mock)
  LLM_MODEL    (各 provider 默认模型)
  <PROVIDER>_API_KEY

设计连续对话: LLMClient 内部维护 messages 历史, 具备上下文记忆能力。
"""
from __future__ import annotations

import os
from typing import Dict, List

import requests

DEFAULT_MODELS = {
    "openai": "gpt-4o-mini",
    "zhipu": "glm-4-flash",
    "dashscope": "qwen-turbo",
    "qianfan": "ernie-3.5-8k",
}

SYSTEM_PROMPT = (
    "你是聊城大学计算机学院的校园智能语音助手, 回答简洁、友好、积极。"
    "回复控制在 80 字以内, 适合语音播报。"
)


class LLMClient:
    def __init__(self, provider: str | None = None, model: str | None = None,
                 system_prompt: str = SYSTEM_PROMPT, max_history: int = 10):
        self.provider = (provider or os.getenv("LLM_PROVIDER", "mock")).lower()
        self.model = model or os.getenv("LLM_MODEL", DEFAULT_MODELS.get(self.provider, ""))
        self.system_prompt = system_prompt
        self.max_history = max_history
        self.history: List[Dict[str, str]] = []   # 上下文记忆

    # ------------------------------------------------------------------
    # 对话接口
    # ------------------------------------------------------------------
    def reset(self) -> None:
        """清空上下文记忆。"""
        self.history = []

    def chat(self, user_text: str, extra_prompt: str = "") -> str:
        """发送一条用户消息, 返回助手回复, 并维护多轮上下文。"""
        prompt = f"{extra_prompt}\n{user_text}".strip() if extra_prompt else user_text
        self.history.append({"role": "user", "content": prompt})
        self._trim()

        try:
            reply = self._dispatch()
        except Exception as e:  # 网络/鉴权失败时回退到 mock, 保证系统可用
            reply = f"[大模型调用失败, 回退本地回复] {self._mock(user_text)} (错误: {e})"

        self.history.append({"role": "assistant", "content": reply})
        self._trim()
        return reply

    def _trim(self) -> None:
        if len(self.history) > self.max_history * 2:
            self.history = self.history[-self.max_history * 2:]

    def _messages(self) -> List[Dict[str, str]]:
        return [{"role": "system", "content": self.system_prompt}] + self.history

    # ------------------------------------------------------------------
    # provider 分发
    # ------------------------------------------------------------------
    def _dispatch(self) -> str:
        if self.provider == "mock":
            return self._mock(self.history[-1]["content"])
        if self.provider == "openai":
            return self._openai()
        if self.provider == "zhipu":
            return self._openai_compatible(
                "https://open.bigmodel.cn/api/paas/v4/chat/completions", "ZHIPU_API_KEY")
        if self.provider == "dashscope":
            return self._openai_compatible(
                "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
                "DASHSCOPE_API_KEY")
        if self.provider in ("qianfan", "baidu"):
            return self._openai_compatible(
                "https://qianfan.baidubce.com/v2/chat/completions", "QIANFAN_API_KEY")
        raise ValueError(f"未知 provider: {self.provider}")

    def _openai(self) -> str:
        return self._openai_compatible(
            os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1") + "/chat/completions",
            "OPENAI_API_KEY")

    def _openai_compatible(self, url: str, key_env: str) -> str:
        """OpenAI 兼容 Chat Completions 协议 (OpenAI/智谱/通义/文心 v2 均兼容)。"""
        api_key = os.getenv(key_env)
        if not api_key:
            raise RuntimeError(f"未设置环境变量 {key_env}")
        resp = requests.post(
            url,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={"model": self.model, "messages": self._messages(), "temperature": 0.7},
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()

    # ------------------------------------------------------------------
    # 本地 Mock: 规则式回复, 用于离线演示
    # ------------------------------------------------------------------
    @staticmethod
    def _mock(text: str) -> str:
        rules = [
            (("聊城大学", "计算机学院"),
             "聊城大学是山东省属综合性大学, 计算机学院开设人工智能、软件工程等专业, "
             "师资力量雄厚, 实验条件完善, 欢迎报考!"),
            (("深度学习",),
             "深度学习是机器学习的一个分支, 通过多层神经网络自动从数据中学习特征, "
             "广泛用于语音识别、图像识别和自然语言处理。"),
            (("人工智能", "发展"),
             "人工智能正从感知智能走向认知智能, 大模型推动了通用能力的跃升, "
             "未来将更注重多模态、可解释性与落地应用。"),
            (("运动", "跑步", "锻炼"),
             "今天天气适宜, 气温温和, 很适合户外运动。建议傍晚慢跑 30 分钟, 注意热身和补水。"),
            (("鼓励", "加油", "励志"),
             "千里之行始于足下, 你的每一次努力都在悄悄积蓄力量, 坚持下去, 未来可期!"),
        ]
        for keys, ans in rules:
            if any(k in text for k in keys):
                return ans
        return f"关于“{text}”, 这是一个很好的问题。(当前为本地 Mock 回复, 配置真实大模型 API 后将获得更智能的回答。)"
