#!/usr/bin/env python
# -*- coding: utf-8 -*-

from rich.live import Live
from rich.text import Text

class LiveDisplay:
    """传统的 Live 显示组件，专门负责实时显示流式内容"""
    
    def __init__(self, quiet=False):
        self.reason_started = False
        self.buffer = ""
        self.max_lines = 10
        self.quiet = quiet
        self.live = None

    def __enter__(self):
        self.live = Live(auto_refresh=False, vertical_overflow='crop', transient=True)
        self.live.__enter__()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.live.__exit__(exc_type, exc_val, exc_tb)
        self.live = None

    def update_display(self, chunk, reason=False):
        """更新显示内容

        chunk 是流式增量文本（可能只是半行），本组件自己做换行拆分。
        """
        if self.quiet: 
            return
        
        # 处理思考状态的开始和结束
        if reason and not self.reason_started:
            self.buffer += "\n<think>\n"
            self.reason_started = True
        elif not reason and self.reason_started:
            self.buffer += "\n</think>\n"
            self.reason_started = False

        self.buffer += chunk or ""

        # 限制显示行数，保持最新的行；同时防止 buffer 无限增长
        lines = self.buffer.split('\n')
        if len(lines) > self.max_lines:
            lines = lines[-self.max_lines:]
            self.buffer = '\n'.join(lines)

        # 更新显示
        self.live.update(Text(self.buffer, style="dim color(240)"), refresh=True) 