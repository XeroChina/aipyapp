#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
from datetime import datetime
from rich.table import Table
from rich.tree import Tree

from ..base import CommandMode, ParserCommand
from aipyapp import T
from aipyapp.aipy.context import ContextConfig


def parse_context_window_tokens(value: str) -> int | str:
    if value.lower() == 'auto':
        return 'auto'
    try:
        tokens = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            T("Context window tokens must be a positive integer or 'auto'")
        ) from exc
    if tokens <= 0:
        raise argparse.ArgumentTypeError(
            T("Context window tokens must be a positive integer or 'auto'")
        )
    return tokens


class ContextCommand(ParserCommand):
    """上下文管理命令"""
    name = "context"
    description = T("Manage LLM conversation context")
    modes = [CommandMode.TASK]
    
    def add_subcommands(self, subparsers):
        subparsers.add_parser('show', help=T('Show context'))
        subparsers.add_parser('clear', help=T('Clear context'))
        subparsers.add_parser('stats', help=T('Show context stats'))
        parser = subparsers.add_parser('config', help=T('Show context config'))
        parser.add_argument(
            '--context-window-tokens',
            type=parse_context_window_tokens,
            help=T("Set context window tokens or use 'auto'"),
        )
        parser.add_argument(
            '--trigger-ratio',
            type=float,
            help=T('Set compression trigger ratio'),
        )
        parser.add_argument(
            '--target-ratio',
            type=float,
            help=T('Set compression target ratio'),
        )
        parser.add_argument(
            '--reserved-output-tokens',
            type=int,
            help=T('Set reserved output tokens'),
        )
        parser.add_argument(
            '--auto-compress',
            action=argparse.BooleanOptionalAction,
            default=None,
            help=T('Set auto compress'),
        )
        
    def cmd(self, args, ctx):
        self.cmd_show(args, ctx)
        
    def cmd_show(self, args, ctx):
        """显示当前上下文"""
        messages = ctx.task.context_manager.messages
        console = ctx.console
        
        if not messages:
            console.print(T("No conversation history"), style="yellow")
            return
        
        tree = Tree(T("Conversation context"))
        
        for msg in messages:
            node = tree.add(msg.role)
            node.add(msg.content)
        
        console.print(tree)
    
    def cmd_clear(self, args, ctx):
        """清空上下文"""
        task = ctx.task
        console = ctx.console
        
        # 获取清理前的统计信息
        stats_before = task.context_manager.get_stats()
        
        # 执行清理
        task.context_manager.clear()
        
        # 获取清理后的统计信息  
        stats_after = task.context_manager.get_stats()
        
        # 计算差值
        messages_cleared = stats_before['message_count'] - stats_after['message_count']
        tokens_saved = stats_before['total_tokens'] - stats_after['total_tokens']
        
        # 显示详细结果
        if messages_cleared > 0:
            table = Table(title=T("Context Clear Summary"), style="green")
            table.add_column(T("Metric"), style="cyan")
            table.add_column(T("Before"), style="white") 
            table.add_column(T("After"), style="white")
            table.add_column(T("Cleared"), style="yellow")
            
            table.add_row(
                T("Messages"),
                str(stats_before['message_count']),
                str(stats_after['message_count']),
                str(messages_cleared)
            )
            table.add_row(
                T("Tokens"),
                str(stats_before['total_tokens']),
                str(stats_after['total_tokens']),
                str(tokens_saved)
            )
            
            console.print(table)
        else:
            console.print(T("No messages to clear"), style="yellow")
    
    def cmd_stats(self, args, ctx):
        """显示上下文统计信息"""
        task = ctx.task
        console = ctx.console
        
        stats = task.context_manager.get_stats()
        
        if not stats:
            console.print(T("Context manager not enabled"), style="yellow")
            return
        
        table = Table(title=T("Context stats"))
        table.add_column(T("Metric"), style="cyan")
        table.add_column(T("Value"), style="white")
        
        table.add_row(T("Message count"), str(stats['message_count']))
        table.add_row(T("Current token"), str(stats['total_tokens']))
        table.add_row(T("Predicted tokens"), str(stats['predicted_tokens']))
        table.add_row(T("Compression trigger"), str(stats['trigger_tokens']))
        table.add_row(T("Compression target"), str(stats['target_tokens']))
        table.add_row(T("Compression count"), str(stats['compression_count']))
        table.add_row(T("Compression failures"), str(stats['compression_failure_count']))
        table.add_row(T("Last compression"), datetime.fromtimestamp(stats['last_compression']).strftime("%Y-%m-%d %H:%M:%S") if stats['last_compression'] else T("N/A"))
        
        console.print(table)
    
    def cmd_config(self, args, ctx):
        """显示上下文配置"""
        if any(
            value is not None
            for value in (
                args.context_window_tokens,
                args.trigger_ratio,
                args.target_ratio,
                args.reserved_output_tokens,
                args.auto_compress,
            )
        ):
            return self._update_config(args, ctx)

        task = ctx.task
        console = ctx.console
        config = task.context_manager.config
        
        table = Table(title=T("Context config"))
        table.add_column(T("Config item"), style="cyan")
        table.add_column(T("Value"), style="white")
        
        table.add_row(
            T("Context window tokens"),
            str(task.context_manager.context_window_tokens),
        )
        table.add_row(
            T("Context window source"),
            T(
                {
                    'context_config': 'Context config override',
                    'llm_config': 'LLM config',
                    'model_registry': 'Model registry',
                    'builtin_fallback': 'Builtin fallback',
                }[task.context_manager.context_window_source]
            ),
        )
        table.add_row(
            T("Context window override"),
            str(config.context_window_tokens)
            if config.context_window_tokens is not None
            else T("Auto"),
        )
        table.add_row(T("Compression trigger ratio"), str(config.compression_trigger_ratio))
        table.add_row(T("Compression target ratio"), str(config.compression_target_ratio))
        table.add_row(T("Reserved output tokens"), str(config.reserved_output_tokens))
        table.add_row(T("Tool result max tokens"), str(config.tool_result_max_tokens))
        table.add_row(T("Auto compress"), str(config.auto_compress))
        
        console.print(table)
    
    def _update_config(self, args, ctx):
        """更新上下文配置"""
        task = ctx.task
        console = ctx.console
        
        updates = {}
        if args.context_window_tokens is not None:
            updates['context_window_tokens'] = (
                None
                if args.context_window_tokens == 'auto'
                else args.context_window_tokens
            )
        if args.trigger_ratio is not None:
            updates['compression_trigger_ratio'] = args.trigger_ratio
        if args.target_ratio is not None:
            updates['compression_target_ratio'] = args.target_ratio
        if args.reserved_output_tokens is not None:
            updates['reserved_output_tokens'] = args.reserved_output_tokens
        if args.auto_compress is not None:
            updates['auto_compress'] = args.auto_compress

        try:
            current = task.context_manager.config.model_dump()
            current_config = ContextConfig.model_validate({**current, **updates})
        except ValueError as exc:
            console.print(str(exc), style="red")
            return False
        
        # 应用新配置
        task.context_manager.update_config(current_config)
        console.print(T("Config updated"), style="green")
