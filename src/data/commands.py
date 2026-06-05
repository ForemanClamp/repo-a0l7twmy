"""校园语音指令 / 问答场景定义。

每个意图 (intent) 包含:
  - label:    类别中文名 (用于展示)
  - phrases:  多种口语化说法 (供 TTS 生成不同样本, 增强多样性)
  - route:    "local" 表示本地动作; "llm" 表示转大模型问答
  - response: 本地动作的反馈话术 (route == "local" 时使用)
  - llm_prompt: 转大模型时附加的提示模板 (route == "llm" 时使用)

课程要求: 至少 8 类基础指令 + 若干自然语言问答场景。
这里定义 10 类, 其中 4 类路由到大模型, 满足"指令控制 + 智能问答"双形态。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class Intent:
    name: str
    label: str
    phrases: List[str]
    route: str = "local"            # "local" | "llm"
    response: str = ""
    llm_prompt: str = ""


INTENTS: List[Intent] = [
    Intent(
        name="open_weather",
        label="查询天气",
        phrases=["打开天气", "查询天气", "今天天气怎么样", "看一下天气预报", "今天会下雨吗"],
        route="local",
        response="正在为你打开天气页面，今天多云转晴，气温 18 到 26 度。",
    ),
    Intent(
        name="query_schedule",
        label="查询课程安排",
        phrases=["查询课程安排", "我的课表", "今天有什么课", "下一节是什么课", "看看今天的课程"],
        route="local",
        response="今天的课程是：上午高等数学，下午人工智能导论，晚上没有课程安排。",
    ),
    Intent(
        name="play_music",
        label="播放音乐",
        phrases=["打开音乐", "播放音乐", "我想听歌", "来一首歌", "放点音乐"],
        route="local",
        response="好的，正在为你播放音乐。",
    ),
    Intent(
        name="open_lab_homepage",
        label="打开实验室主页",
        phrases=["打开实验室主页", "进入实验室网站", "访问实验室主页", "打开实验室首页"],
        route="local",
        response="正在为你打开计算机学院实验室主页。",
    ),
    Intent(
        name="query_library",
        label="查询图书馆",
        phrases=["查询图书馆", "图书馆开门了吗", "图书馆几点关门", "图书馆还有座位吗"],
        route="local",
        response="图书馆开放时间为早上 8 点到晚上 10 点，目前三楼自习区还有空位。",
    ),
    Intent(
        name="close_system",
        label="关闭系统",
        phrases=["关闭系统", "退出", "再见", "结束对话", "关闭助手"],
        route="local",
        response="好的，正在关闭系统，再见。",
    ),
    # ---- 以下 4 类路由到大模型, 体现自然语言智能问答 ----
    Intent(
        name="intro_university",
        label="介绍聊城大学",
        phrases=["介绍聊城大学", "聊城大学怎么样", "讲讲聊城大学", "聊城大学计算机学院好吗"],
        route="llm",
        llm_prompt="请用简洁、热情的语气介绍聊城大学及其计算机学院。",
    ),
    Intent(
        name="ai_question",
        label="人工智能问答",
        phrases=["什么是深度学习", "介绍人工智能", "帮我总结一下人工智能的发展", "深度学习有什么用"],
        route="llm",
        llm_prompt="请用通俗易懂的语言回答用户关于人工智能/深度学习的问题。",
    ),
    Intent(
        name="exercise_advice",
        label="运动建议",
        phrases=["今天适合运动吗", "适合跑步吗", "现在适合锻炼吗", "给我一些运动建议"],
        route="llm",
        llm_prompt="请结合天气和健康知识，给出今天是否适合运动的建议。",
    ),
    Intent(
        name="encourage",
        label="鼓励学习",
        phrases=["帮我写一句鼓励学习的话", "给我加油", "说一句励志的话", "鼓励一下我"],
        route="llm",
        llm_prompt="请写一句简短有力、鼓励大学生努力学习的话。",
    ),
]


# 便捷索引
INTENT_BY_NAME: Dict[str, Intent] = {it.name: it for it in INTENTS}
CLASS_NAMES: List[str] = [it.name for it in INTENTS]
NUM_CLASSES: int = len(INTENTS)


def label_to_index(name: str) -> int:
    return CLASS_NAMES.index(name)


def index_to_label(idx: int) -> str:
    return CLASS_NAMES[idx]
