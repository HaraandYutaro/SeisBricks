#! /usr/bin/python3
"""
SingleProcesser class for seismic wave analysis

``SingleProcesser`` is ``SingleProcesserBase`` (``__init__`` and the common
mixins) plus whatever extra mixins the current edition provides
(``src/seisbricks/edition.py``).
"""

from typing import TYPE_CHECKING

from src.processor.single_processor_base import SingleProcesserBase
from src.seisbricks.edition import extra_single_mixins

if TYPE_CHECKING:
    # Type checkers cannot see through ``*extra_single_mixins()``; give them
    # the edition's static mirror instead. Runtime takes the else branch.
    from src.seisbricks.edition import SingleExtras

    class SingleProcesser(SingleExtras, SingleProcesserBase): ...

else:

    class SingleProcesser(*extra_single_mixins(), SingleProcesserBase):
        __doc__ = SingleProcesserBase.__doc__
