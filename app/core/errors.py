from __future__ import annotations


class NotFoundError(LookupError):
    """目标资源不存在。"""


class ConflictError(RuntimeError):
    """状态或版本冲突，无法执行请求操作。"""


class ValidationError(ValueError):
    """输入参数或业务约束校验失败。"""
