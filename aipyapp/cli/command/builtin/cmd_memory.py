from rich.panel import Panel
from rich.prompt import Confirm

from aipyapp import T
from ..base import ParserCommand
from .utils import row2table


class MemoryCommand(ParserCommand):
    name = 'memory'
    description = T('Memory management')

    def add_subcommands(self, subparsers):
        # show 子命令
        show_parser = subparsers.add_parser('show', help=T('Show memory content'))
        show_parser.add_argument(
            'target',
            nargs='?',
            default='index',
            help=T('What to show: index, topics, or a topic file name'),
        )

        # preview 子命令
        subparsers.add_parser(
            'preview',
            help=T('Preview the memory block as rendered in the system prompt'),
        )

        # clear 子命令
        clear_parser = subparsers.add_parser('clear', help=T('Clear memory content'))
        clear_parser.add_argument(
            'target',
            nargs='?',
            default='all',
            help=T('What to clear: all (default), index, or a topic file name'),
        )

    def _get_store(self, ctx):
        memory_enabled = getattr(ctx.tm, 'memory_enabled', True)
        memory_store = ctx.tm.memory_store
        if not memory_enabled or memory_store is None:
            ctx.console.print(
                T('[Memory] Memory system is disabled.'), style='bold yellow'
            )
            return None
        return memory_store

    def _show_paths(self, ctx, memory_store):
        memory_dir = memory_store.memory_dir
        path_rows = [
            (T('Memory enabled'), T('Yes')),
            (T('Memory directory'), str(memory_dir)),
            (T('Memory index'), str(memory_store.index_path)),
        ]
        table = row2table(
            path_rows, title=T('Memory file paths'), headers=[T('Name'), T('Path')]
        )
        ctx.console.print(table)

    def _show_index(self, ctx, memory_store):
        content = memory_store.read_index().strip() or T('(empty)')
        title = f'{memory_store.index_path.name}'
        ctx.console.print(Panel(content, title=title, expand=False))

    def _show_topics(self, ctx, memory_store):
        topics = memory_store.topic_info()
        if not topics:
            ctx.console.print(T('(no topics)'), style='bold yellow')
            return
        rows = [(t['name'], f"{t['chars']:,}", t['modified']) for t in topics]
        table = row2table(
            rows,
            title=T('Memory topics'),
            headers=[T('Topic'), T('Chars'), T('Modified')],
        )
        ctx.console.print(table)

    def _show_topic(self, ctx, memory_store, name):
        content = memory_store.read_topic_file(name)
        if content is None:
            ctx.console.print(
                T('Topic file not found: {}').format(name), style='bold red'
            )
            return
        ctx.console.print(
            Panel(content.strip() or T('(empty)'), title=name, expand=False)
        )

    def cmd_show(self, args, ctx):
        memory_store = self._get_store(ctx)
        if memory_store is None:
            return False

        self._show_paths(ctx, memory_store)

        target = getattr(args, 'target', 'index')
        if target == 'index':
            self._show_index(ctx, memory_store)
            self._show_topics(ctx, memory_store)
        elif target == 'topics':
            self._show_topics(ctx, memory_store)
        else:
            self._show_topic(ctx, memory_store, target)
        return True

    def cmd_preview(self, args, ctx):
        memory_store = self._get_store(ctx)
        if memory_store is None:
            return False

        content = memory_store.preview_system_prompt()
        ctx.console.print(
            Panel(
                content,
                title=T('Memory block in system prompt (live preview)'),
                expand=False,
            )
        )
        return True

    def cmd_clear(self, args, ctx):
        memory_store = self._get_store(ctx)
        if memory_store is None:
            return False

        target = getattr(args, 'target', 'all')
        index_name = memory_store.index_path.name
        labels = {'index': index_name, 'all': T('index + all topic files')}
        label = labels.get(target, target)

        confirmed = Confirm.ask(
            T('Are you sure you want to clear {}? This cannot be undone.').format(
                label
            ),
            default=False,
        )
        if not confirmed:
            ctx.console.print(T('Cancelled'), style='bold yellow')
            return False

        if target == 'index':
            memory_store.clear_index()
            ctx.console.print(T('Cleared: {}').format(index_name), style='bold green')
        elif target == 'all':
            result = memory_store.clear_all()
            count = result.get('topic_count', 0)
            ctx.console.print(
                T('Cleared: index + {} topic file(s)').format(count), style='bold green'
            )
        else:
            result = memory_store.clear_topic_file(target)
            if not result.get('success'):
                error = result.get('error', T('Unknown error'))
                ctx.console.print(error, style='bold red')
                return False
            ctx.console.print(T('Cleared: {}').format(target), style='bold green')

        return True

    def cmd(self, args, ctx):
        return self.cmd_show(args, ctx)
