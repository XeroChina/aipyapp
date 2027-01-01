#!/usr/bin/env python
# -*- coding: utf-8 -*-

import sys

from .i18n import set_lang, T, get_lang
from .aipy import CONFIG_DIR


def init_settings(conf, args):
    settings = conf.get_config()
    lang = settings.get('lang')
    if lang:
        set_lang(lang)
        settings.lang = lang
    else:
        settings.lang = get_lang()

    # 根据子命令设置gui模式
    command = getattr(args, 'command', None)
    settings.gui = (command == 'gui')
    settings.debug = args.debug
    settings.config_dir = args.config_dir
    if getattr(args, 'workdir', None):
        settings['workdir'] = args.workdir

    # 处理 role 和 style 参数（只有部分子命令支持）
    if hasattr(args, 'role') and args.role:
        settings['role'] = args.role.lower()
    if hasattr(args, 'style') and args.style:
        display_config = settings.setdefault('display', {})
        display_config['style'] = args.style
    if hasattr(args, 'mode') and args.mode:
        settings['mode'] = args.mode

    # 处理 agent 模式的特殊参数
    if command == 'agent':
        settings['agent'] = {'port': args.port, 'host': args.host}
    elif command == 'telegram':
        settings['telegram'] = {'token': args.token, 'poll_timeout': args.poll_timeout}

    # TODO: remove these lines
    if conf.check_config(gui=True) == 'TrustToken':
        from pathlib import Path

        from .config import LLMConfig

        cfg_dir = Path(settings.get('config_dir') or CONFIG_DIR)
        llm_config = LLMConfig(cfg_dir / "config")
        # ACP has no interactive terminal: never run the wizard there, just load
        # whatever llm.json provides (an empty config surfaces "No LLM client").
        if command != 'acp' and llm_config.need_config():
            settings['llm_need_config'] = True
            if not settings.gui:
                from .aipy.wizard import config_llm
                config_llm(llm_config)
                if llm_config.need_config():
                    print(f"❌ {T('LLM configuration required')}")
                    sys.exit(1)
        settings["llm"] = llm_config.config

    settings['config_manager'] = conf
    return settings
