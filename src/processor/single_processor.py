#! /usr/bin/python3
"""
SingleProcesser class for seismic wave analysis

``SingleProcesser`` is ``SingleProcesserBase`` (``__init__`` and the common
mixins) plus whatever extra mixins the current edition provides
(``src/seisbricks/edition.py``).
"""

from src.processor.single_processor_base import SingleProcesserBase
from src.seisbricks.edition import extra_single_mixins


class SingleProcesser(*extra_single_mixins(), SingleProcesserBase):
    __doc__ = SingleProcesserBase.__doc__
