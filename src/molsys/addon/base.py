#!/usr/bin/env python
# -*- coding: utf-8 -*-


class base(object):
    def __init__(self, mol):
        self._mol = mol
        return

    def pprint(self, *args, **kwargs):
        return self._mol.pprint(*args, **kwargs)

    def info(self, *args, **kwargs):
        return self._mol.info(*args, **kwargs)

    def debug(self, *args, **kwargs):
        return self._mol.debug(*args, **kwargs)

    def warning(self, *args, **kwargs):
        return self._mol.warning(*args, **kwargs)

    def error(self, *args, **kwargs):
        return self._mol.error(*args, **kwargs)
