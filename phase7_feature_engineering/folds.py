"""Cross-validation folds used by all later phases.  GroupKFold has no random part, so the folds are always the same.

Outer folds: Development, for Feature Selection, Modeling and Evaluation; the same for every model and feature set.
Inner folds: the training part of one outer fold, only for out-of-fold target encoding (not for tuning).
"""
from sklearn.model_selection import GroupKFold

N_FOLDS = 5


def group_folds(data):
    """Yield (training rows, held-out rows) as positions in data; listings of one house group stay together."""
    yield from GroupKFold(n_splits=N_FOLDS).split(data, groups=data["house_group_id"])
