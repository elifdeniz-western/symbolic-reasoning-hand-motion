"""Small, task-oriented interface to hand geometry and nonlinear certificates.

Start with load_pose and calculate_angles. The certification functions accept
ordinary pose dictionaries; exact rational task construction stays internal.
"""

from .poses import load_pose
from .angles import calculate_angles
from .joint import certify_joint
from .whole_hand import certify_whole_hand
from .paired import certify_activation, certify_co_movement
from .results import save_certificate, verify_certificate, print_certificate_summary

__all__ = [
    "load_pose",
    "calculate_angles",
    "certify_joint",
    "certify_whole_hand",
    "certify_activation",
    "certify_co_movement",
    "save_certificate",
    "verify_certificate",
    "print_certificate_summary",
]
