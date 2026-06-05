"""命令行入口: 对单个 wav 运行端到端语音助手, 或进入交互模式。

用法:
    # 识别并回复单个语音文件
    python -m src.cli --wav data/processed/ai_question/ai_question_000.wav

    # 让助手把回复合成语音
    python -m src.cli --wav <file> --speak

    # 交互模式: 从 data/processed 随机抽样模拟语音输入
    python -m src.cli --interactive
"""
from __future__ import annotations

import argparse
import glob
import os
import random

from .assistant import VoiceAssistant
from .config import PROCESSED_DIR


def _print_result(wav: str, r) -> None:
    print(f"\n输入语音: {wav}")
    print(f"识别意图: {r.intent_label} ({r.intent})  置信度: {r.confidence:.2f}  路由: {r.route}")
    print(f"助手回复: {r.response}")
    print(f"响应耗时: {r.latency_ms:.1f} ms")


def main() -> None:
    p = argparse.ArgumentParser(description="校园智能语音助手 CLI")
    p.add_argument("--wav", help="输入语音 wav 文件")
    p.add_argument("--checkpoint", default=None, help="模型 checkpoint 路径")
    p.add_argument("--speak", action="store_true", help="把回复合成语音")
    p.add_argument("--interactive", action="store_true", help="交互模式 (随机抽样)")
    args = p.parse_args()

    assistant = VoiceAssistant(checkpoint=args.checkpoint)

    if args.wav:
        _print_result(args.wav, assistant.process(args.wav, speak=args.speak))
        return

    if args.interactive:
        files = glob.glob(os.path.join(PROCESSED_DIR, "*", "*.wav"))
        if not files:
            print("未找到语音样本, 请先生成并预处理数据。")
            return
        print("交互模式: 回车随机抽取一条语音让助手识别+回复, 输入 q 退出。")
        while True:
            cmd = input("\n> ").strip()
            if cmd.lower() in ("q", "quit", "exit"):
                break
            wav = random.choice(files)
            _print_result(wav, assistant.process(wav, speak=args.speak))
        return

    p.print_help()


if __name__ == "__main__":
    main()
