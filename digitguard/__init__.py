"""DigitGuard: audit, repair and stress-test handwritten-digit training sets."""

from .attacks import ATTACKS, PoisonResult, poison
from .audit import AuditReport, audit_dataset
from .data import DigitDataset, load_dataset, save_dataset
from .defenses import DEFENSES, DefenseResult, defend
from .model import MLPClassifier

__version__ = "0.1.0"

__all__ = [
    "ATTACKS",
    "DEFENSES",
    "AuditReport",
    "DefenseResult",
    "DigitDataset",
    "MLPClassifier",
    "PoisonResult",
    "audit_dataset",
    "defend",
    "load_dataset",
    "poison",
    "save_dataset",
]
