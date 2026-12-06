"""Test package.

Having ``__init__.py`` here keeps ``biointegrator.tests`` a real package, which is
what ``pyproject.toml`` declares.  Tests still work without an installed package:
``python -m pytest`` from the repository root resolves ``biointegrator`` from the
working directory.
"""
