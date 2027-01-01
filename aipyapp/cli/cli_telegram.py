#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import time
from typing import Dict, Any

import requests

from rich.console import Console

from .. import T, __version__
from ..aipy import TaskManager
from ..aipy.response import Response
from ..display import DisplayManager


class TelegramBotClient:
    def __init__(self, token: str):
        self.base_url = f"https://api.telegram.org/bot{token}"
        self.timeout = 30

    def get_updates(self, offset: int | None = None, timeout: int = 30) -> list[dict]:
        params: Dict[str, Any] = {"timeout": timeout}
        if offset is not None:
            params["offset"] = offset
        resp = requests.get(f"{self.base_url}/getUpdates", params=params, timeout=timeout + 5)
        resp.raise_for_status()
        data = resp.json()
        if not data.get("ok"):
            raise RuntimeError(f"Telegram API error: {data}")
        return data.get("result", [])

    def send_message(self, chat_id: int, text: str) -> None:
        payload = {"chat_id": chat_id, "text": text}
        resp = requests.post(f"{self.base_url}/sendMessage", json=payload, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        if not data.get("ok"):
            raise RuntimeError(f"Telegram API error: {data}")


class TelegramTaskBridge:
    def __init__(self, tm: TaskManager, bot: TelegramBotClient, console: Console):
        self.tm = tm
        self.bot = bot
        self.console = console
        self.chat_tasks: dict[int, Any] = {}

    def _extract_response_text(self, response: Response) -> str:
        text = response.message.content or ""
        if response.content_pos:
            text = text[response.content_pos:].lstrip()
        if text:
            return text

        if response.task_status:
            status = getattr(response.task_status, "status", None)
            reason = getattr(response.task_status, "reason", None)
            suggestion = getattr(response.task_status, "suggestion", None)
            parts = [f"status: {status or 'unknown'}"]
            if reason:
                parts.append(f"reason: {reason}")
            if suggestion:
                parts.append(f"suggestion: {suggestion}")
            return "\n".join(parts)

        return T("Empty response")

    def _send_long_text(self, chat_id: int, text: str, chunk_size: int = 3500) -> None:
        if len(text) <= chunk_size:
            self.bot.send_message(chat_id, text)
            return
        for i in range(0, len(text), chunk_size):
            self.bot.send_message(chat_id, text[i : i + chunk_size])

    def _ensure_task(self, chat_id: int):
        task = self.chat_tasks.get(chat_id)
        if task is None:
            task = self.tm.new_task()
            self.chat_tasks[chat_id] = task
        return task

    def _close_task(self, chat_id: int, interrupted: bool = False) -> bool:
        task = self.chat_tasks.pop(chat_id, None)
        if not task:
            return False
        try:
            task.done(interrupted=interrupted)
        except Exception:
            self.console.print_exception()
        return True

    def _handle_command(self, chat_id: int, command: str) -> None:
        if command in ("/start", "/help"):
            text = (
                f"AIPython Telegram Bot ({__version__})\n"
                "命令:\n"
                "/new - 开始新任务\n"
                "/done - 结束当前任务\n"
                "/status - 查看当前任务状态\n"
                "/help - 显示帮助\n\n"
                "直接发送文本即可与当前任务交互。"
            )
            self.bot.send_message(chat_id, text)
            return

        if command == "/new":
            self._close_task(chat_id)
            task = self._ensure_task(chat_id)
            self.bot.send_message(chat_id, f"已开始新任务: {task.task_id}")
            return

        if command == "/done":
            if self._close_task(chat_id):
                self.bot.send_message(chat_id, "当前任务已结束。")
            else:
                self.bot.send_message(chat_id, "当前没有进行中的任务。")
            return

        if command == "/status":
            task = self.chat_tasks.get(chat_id)
            if task is None:
                self.bot.send_message(chat_id, "当前没有进行中的任务。")
                return
            status = task.get_status()
            self.bot.send_message(chat_id, f"task_id: {task.task_id}\nllm: {status['llm']}\nsteps: {status['steps']}")
            return

        self.bot.send_message(chat_id, f"未知命令: {command}")

    def _handle_text(self, chat_id: int, text: str) -> None:
        if not text.strip():
            return
        if text.startswith("/"):
            self._handle_command(chat_id, text.strip().split()[0])
            return

        task = self._ensure_task(chat_id)
        try:
            response = task.run(text.strip())
            message = self._extract_response_text(response)
            self._send_long_text(chat_id, message)
        except Exception:
            self.console.print_exception()
            self.bot.send_message(chat_id, T("Execution failed, please try again later"))

    def handle_update(self, update: dict) -> None:
        message = update.get("message") or update.get("edited_message")
        if not message:
            return
        chat = message.get("chat") or {}
        chat_id = chat.get("id")
        text = message.get("text")
        if chat_id is None or text is None:
            return
        self._handle_text(int(chat_id), text)

    def close_all(self) -> None:
        for chat_id in list(self.chat_tasks):
            self._close_task(chat_id, interrupted=False)


def main(settings):
    console = Console(record=True)
    console.print(f"🤖 AIPython Telegram Bot ({__version__})", style="bold green")

    settings["interaction_channel"] = "telegram"
    settings.setdefault(
        "channel_response_rules",
        (
            "Your response is sent directly to Telegram.\n"
            "- Start with the direct answer, then brief details.\n"
            "- Keep messages concise with short paragraphs or numbered lists.\n"
            "- Avoid very long tables and overly long code blocks.\n"
            "- If content is long, send a short summary first and ask whether to continue."
        ),
    )

    token = None
    telegram_conf = settings.get("telegram", {})
    if isinstance(telegram_conf, dict):
        token = telegram_conf.get("token")
    token = token or settings.get("telegram_token")
    token = token or settings.get("environ", {}).get("TELEGRAM_BOT_TOKEN")
    if not token:
        console.print("[bold red]Missing Telegram bot token. Use: aipy telegram --token <TOKEN>[/bold red]")
        return

    poll_timeout = 30
    if isinstance(telegram_conf, dict):
        poll_timeout = int(telegram_conf.get("poll_timeout", poll_timeout))

    display_config = settings.get("display", {})
    if not isinstance(display_config, dict):
        display_config = {}
    display_config = dict(display_config)
    display_config["quiet"] = True
    display_config.setdefault("style", "agent")
    display_manager = DisplayManager(display_config, console=console)

    try:
        tm = TaskManager(settings, display_manager=display_manager)
    except Exception:
        console.print_exception()
        return

    if not tm.client_manager:
        console.print(f"[bold red]{T('No available LLM, please check the configuration file')}")
        return

    bot = TelegramBotClient(token)
    bridge = TelegramTaskBridge(tm, bot, console)

    console.print("Polling Telegram updates...")
    offset = None
    try:
        while True:
            try:
                updates = bot.get_updates(offset=offset, timeout=poll_timeout)
            except Exception as e:
                console.print(f"[yellow]Poll failed: {e}[/yellow]")
                time.sleep(2)
                continue

            for update in updates:
                offset = update["update_id"] + 1
                bridge.handle_update(update)
    except KeyboardInterrupt:
        console.print("\n[dim]Stopping Telegram bot...[/dim]")
    finally:
        bridge.close_all()
