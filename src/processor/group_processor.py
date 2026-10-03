"""
GroupProcesser class for seismic wave analysis

``GroupProcesser`` is ``GroupProcesserBase`` (``__init__`` and the common
mixins) plus whatever extra mixins the current edition provides
(``src/seisbricks/edition.py``).
"""

from src.processor.group_processor_base import GroupProcesserBase
from src.seisbricks.edition import extra_group_mixins


class GroupProcesser(*extra_group_mixins(), GroupProcesserBase):
    __doc__ = GroupProcesserBase.__doc__
