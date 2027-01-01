#! /usr/bin/env python3
# -*- coding: utf-8 -*-

import os
from pathlib import Path
from collections import OrderedDict
from typing import Optional, Dict, Any, List
from types import CodeType

from loguru import logger
from pydantic import BaseModel, Field, ConfigDict, field_serializer, field_validator


class CodeBlock(BaseModel):
    """Code block"""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    name: str = Field(title="Block name", min_length=1, strip_whitespace=True)
    lang: str = Field(title="Block language", min_length=1, strip_whitespace=True)
    code: str = Field(title="Block code", min_length=1)
    path: Optional[str] = Field(title="Block path", default=None)
    version: int = Field(default=1, ge=1, title="Block version")
    deps: Optional[Dict[str, set]] = Field(default_factory=dict, title="Block dependencies")
    co: CodeType | None = Field(default=None, title="Compiled code object", exclude=True)
    base_dir: Optional[str] = Field(default=None, exclude=True,
                                    title="Explicit task directory for relative paths")

    @field_serializer('deps')
    def serialize_deps(self, deps: Optional[Dict[str, set]], _info):
        """序列化时将set转换为list"""
        if not deps:
            return None
        return {k: list(v) for k, v in deps.items()}

    @field_validator('deps', mode='before')
    def deserialize_deps(cls, v):
        """反序列化时将list转换回set"""
        if not v:
            return None
        if isinstance(v, dict):
            return {k: set(value) if isinstance(value, list) else value for k, value in v.items()}
        return v

    def add_dep(self, dep_name: str, dep_value: Any):
        """添加依赖"""
        if self.deps is None:
            self.deps = {}
        if dep_name not in self.deps:
            deps = set()
            self.deps[dep_name] = deps
        else:
            deps = self.deps[dep_name]

        # dep_value 可以是单个值，或者一个可迭代对象
        if isinstance(dep_value, (list, set, tuple)):
            deps.update(dep_value)
        else:
            deps.add(dep_value)

    def matches_file(self) -> bool | None:
        """Compare save() bytes, or return None if no file can be compared."""
        if not self.path:
            return None
        path = Path(self.path)
        try:
            if not path.is_file():
                return None
            data = self.code.replace("\n", os.linesep).encode("utf-8")
            if path.stat().st_size != len(data):
                return False
            with path.open("rb") as current:
                return current.read(len(data) + 1) == data
        except (OSError, ValueError):
            # A write-only target may still be saved successfully.
            return None

    def save(self) -> bool:
        """保存代码块到文件"""
        if not self.path:
            return False

        try:
            path = self.abs_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(self.code, encoding='utf-8')
        except Exception as e:
            logger.error("Failed to save block {} to {}", self.name, self.path, error=e)
            return False
        return True

    @property
    def abs_path(self):
        if self.path:
            p = Path(self.path)
            if p.is_absolute():
                return p
            base = Path(self.base_dir) if self.base_dir else Path.cwd()
            return (base / p).absolute()
        return None

    def get_lang(self):
        lang = self.lang.lower()
        return lang

    def __str__(self):
        return f"<CodeBlock name={self.name}, version={self.version}, lang={self.lang}, path={self.path}>"


class CodeBlocks(BaseModel):
    """代码块集合"""

    history: List[CodeBlock] = Field(default_factory=list)
    blocks: Dict[str, CodeBlock] = Field(default_factory=OrderedDict, exclude=True)
    base_dir: Optional[str] = Field(default=None, exclude=True)

    def model_post_init(self, __context: Any):
        self._log = logger.bind(src='CodeBlocks')
        for block in self.history:
            if block.base_dir is None:
                block.base_dir = self.base_dir
            self.blocks[block.name] = block

    def __len__(self):
        return len(self.blocks)

    def __getitem__(self, key: str) -> CodeBlock:
        return self.blocks[key]

    def __contains__(self, key: str) -> bool:
        return key in self.blocks

    def __iter__(self):
        return iter(self.blocks.values())

    def add_block(self, block: CodeBlock, validate: bool = True) -> bool:
        """添加代码块，返回是否已保存到文件"""
        if block.base_dir is None:
            block.base_dir = self.base_dir
        if not block.path:
            block.path = f"blocks/{block.name}.{block.lang}"
        if validate:
            old_block = self.blocks.get(block.name)
            if old_block:
                block.version = old_block.version + 1
                self._log.info(f"Update block {block.name} version to {block.version}")

        self.blocks[block.name] = block
        self.history.append(block)
        return block.save()

    def add_blocks(self, code_blocks: List[CodeBlock]) -> List[bool]:
        """添加代码块，返回每个代码块是否已保存到文件"""
        saved = [self.add_block(block) for block in code_blocks]
        self._log.info(f"Added {len(code_blocks)} blocks")
        return saved

    def get(self, block_name: str) -> Optional[CodeBlock]:
        block = self.blocks.get(block_name)
        if not block:
            self._log.error("Block not found", block_name=block_name)
        return block

    def clear(self):
        self.history.clear()
        self.blocks.clear()
