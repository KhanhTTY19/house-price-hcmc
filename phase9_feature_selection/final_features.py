"""Feature sets used for the models of Phase 10: 28, 32 and 36 features.

The three dates describe the listing and not the house, so they are not model inputs.  This is a decision about the use of
the model, made after Phase 9; it is not a result of permutation importance.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "phase8_encoding"))
from prepare import DATETIME, FEATURE_SETS  # noqa: E402

FINAL_FEATURE_SETS = {name: [c for c in features if c not in DATETIME] for name, features in FEATURE_SETS.items()}
