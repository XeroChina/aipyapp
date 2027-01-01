from collections import namedtuple

from aipyapp import T
from ..base import CommandMode, ParserCommand
from .utils import record2table

try:  # model catalog lives with the ACP app (xero5); never fatal for the CLI
    from ....apps.acp import model_catalog as _model_catalog
except Exception:  # pragma: no cover - optional dependency missing
    _model_catalog = None


ModelRecord = namedtuple('ModelRecord', ['Model', 'Current'])


def _client_manager(ctx):
    return getattr(getattr(ctx, 'tm', None), 'client_manager', None)


def _current_client(ctx):
    return getattr(_client_manager(ctx), 'current', None)


def _catalog_models(client):
    """Model ids advertised by the active provider (cached by the catalog)."""
    if _model_catalog is None or client is None:
        return []
    try:
        return [m for m in _model_catalog.models_for_client(client) if m]
    except Exception:
        return []


def _current_model(client):
    return (getattr(getattr(client, 'config', None), 'model', None) or '').strip()


def _config_dir(ctx):
    """Effective config directory (holds llm.json) from the command context."""
    settings = getattr(ctx, 'settings', None)
    if settings is None:
        return None
    try:
        if hasattr(settings, 'get'):
            value = settings.get('config_dir')
            if value:
                return value
    except Exception:
        pass
    return getattr(settings, 'config_dir', None)


class LLMCommand(ParserCommand):
    name = 'llm'
    description = T('LLM operations')
    modes = [CommandMode.MAIN, CommandMode.TASK]

    def add_subcommands(self, subparsers):
        use_parser = subparsers.add_parser('use', help=T('Use a LLM provider or model'))
        use_parser.add_argument('provider', type=str, help=T('Provider or model name'))
        subparsers.add_parser('list', help=T('List LLM providers'))
        subparsers.add_parser('models', help=T('List models of the current provider'))

    def get_arg_values(self, name, subcommand=None, partial=None):
        if name == 'provider':
            ctx = self.manager.context
            return [(client.name, str(client)) for client in ctx.tm.client_manager.clients.values()]
        return None

    # ------------------------------------------------------------------ helpers
    def _use_provider(self, ctx, provider):
        task = getattr(ctx, 'task', None)
        if task is not None:
            return bool(task.use(provider))
        tm = getattr(ctx, 'tm', None)
        use = getattr(tm, 'use', None)
        if callable(use):
            return bool(use(llm=provider))
        return False

    def _persist(self, ctx, client, model):
        if _model_catalog is None:
            return False
        provider = getattr(client, 'name', '') or ''
        try:
            return bool(_model_catalog.persist_model(_config_dir(ctx), provider, model))
        except Exception:
            return False

    def _invalidate_catalog(self):
        if _model_catalog is None:
            return
        try:
            _model_catalog.get_catalog().invalidate()
        except Exception:
            pass

    # ----------------------------------------------------------------- commands
    def cmd_list(self, args, ctx):
        rows = ctx.tm.list_llms()
        table = record2table(rows)
        if table is not None:
            ctx.console.print(table)

        client = _current_client(ctx)
        models = _catalog_models(client)
        if models:
            current = _current_model(client) or 'auto'
            ctx.console.print(
                T('Available models: {} (current: {}), use /llm models').format(
                    len(models), current
                )
            )
        return True

    def cmd_models(self, args, ctx):
        client = _current_client(ctx)
        models = _catalog_models(client)
        if not models:
            ctx.console.print(T('No model list available for this provider'))
            return False

        current = _current_model(client)
        rows = [ModelRecord(m, '*' if m == current else '') for m in models]
        table = record2table(rows)
        if table is not None:
            ctx.console.print(table)
        return True

    def cmd_use(self, args, ctx):
        name = (getattr(args, 'provider', '') or '').strip()
        if not name:
            ctx.console.print(T('Failed'), style='red')
            return False

        clients = getattr(_client_manager(ctx), 'clients', None) or {}
        provider_key = next(
            (p for p in clients if isinstance(p, str) and p.lower() == name.lower()),
            None,
        )
        client = _current_client(ctx)
        models = _catalog_models(client)
        model_key = next(
            (m for m in models if isinstance(m, str) and m.lower() == name.lower()),
            None,
        )

        # 1) a provider name keeps the legacy switching semantics
        if provider_key is not None:
            ret = self._use_provider(ctx, provider_key)
            if ret:
                self._invalidate_catalog()
            ctx.console.print(T('Success') if ret else T('Failed'), style='cyan' if ret else 'red')
            if ret:
                self.log.info(f'Use {provider_key} LLM provider')
            return ret

        # 2) a catalog model switches the live client and persists it
        if model_key is not None and client is not None:
            try:
                client.config.model = model_key
            except Exception as exc:
                self.log.error(f'Cannot switch model {model_key}: {exc}')
                ctx.console.print(T('Failed'), style='red')
                return False
            self._persist(ctx, client, model_key)
            sync = getattr(getattr(ctx, 'task', None), '_sync_context_window', None)
            if callable(sync):
                try:
                    sync()
                except Exception:
                    pass
            ctx.console.print(T('Success'), style='cyan')
            self.log.info(f'Use model {model_key} of provider {getattr(client, "name", "")}')
            return True

        ctx.console.print(T('Failed'), style='red')
        return False

    def cmd(self, args, ctx):
        return self.cmd_list(args, ctx)
