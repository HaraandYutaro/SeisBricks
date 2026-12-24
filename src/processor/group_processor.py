"""
GroupProcesser class for seismic wave analysis

``GroupProcesser`` is ``GroupProcesserBase`` (``__init__`` and the common
mixins) plus whatever extra mixins the current edition provides
(``src/seisbricks/edition.py``).
"""

from typing import TYPE_CHECKING

from src.processor.group_processor_base import GroupProcesserBase
from src.seisbricks.edition import extra_group_mixins

if TYPE_CHECKING:
    # Type checkers cannot see through ``*extra_group_mixins()``; give them
    # the edition's static mirror instead. Runtime takes the else branch.
    from src.seisbricks.edition import GroupExtras

    class GroupProcesser(GroupExtras, GroupProcesserBase): ...

else:

    class GroupProcesser(*extra_group_mixins(), GroupProcesserBase):
        __doc__ = GroupProcesserBase.__doc__
