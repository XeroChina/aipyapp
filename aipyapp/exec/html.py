#!/usr/bin/env python
# -*- coding: utf-8 -*-

import webbrowser

from .types import ExecResult

class HtmlExecutor():
    name = 'html'
    
    def __init__(self, runtime=None):
        self.runtime = runtime

    def __call__(self, block, *, terminal_stream=None, cancel_event=None) -> ExecResult:
        abs_path = block.abs_path
        if abs_path:
            # Open the HTML file in a web browser
            import webbrowser
            webbrowser.open(f'file://{abs_path}')
        
        if terminal_stream is not None:
            terminal_stream.write('OK\n')
        result = ExecResult(stdout='OK')
        return result
