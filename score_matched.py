"""Compute test metrics on the fixed candidate pairs in their stored order."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def compute_metrics(edges, scores):
    if scores.shape != (len(edges),) or not np.isfinite(scores).all():
        raise ValueError("Each test pair must have one finite continuous score")
    order = np.argsort(edges[:, 0], kind="stable")
    blocks = np.split(order, np.flatnonzero(np.diff(edges[order, 0])) + 1)
    y = edges[:, 2]
    details = []
    for ix in blocks:
        p = int(y[ix].sum())
        if 0 < p < len(ix):
            details.append(dict(tf_index=edges[ix[0], 0], n_candidates=len(ix), n_positives=p,
                                prevalence=p / len(ix), ap=average_precision_score(y[ix], scores[ix]),
                                auroc=roc_auc_score(y[ix], scores[ix])))
    if not details:
        raise ValueError("No evaluable TF has both positive and unlabelled test pairs")
    per_tf = pd.DataFrame(details)
    summary = dict(n_candidates=len(edges), n_positives=int(y.sum()), n_tfs=len(per_tf),
                   coverage=1.0, prevalence=float(y.mean()), macro_tf_prevalence=per_tf.prevalence.mean(),
                   macro_tf_ap=per_tf.ap.mean(), macro_tf_auroc=per_tf.auroc.mean(),
                   global_ap=average_precision_score(y, scores), global_auroc=roc_auc_score(y, scores))
    return summary, per_tf
