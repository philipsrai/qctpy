"""Initial-condition sampling methods. Each module works on its own."""

from .fixed_normal_mode import sample_fixed_normal_mode
from .microcanonical import sample_microcanonical

__all__ = ["sample_fixed_normal_mode", "sample_microcanonical"]
