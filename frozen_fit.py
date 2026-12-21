"""Full-model training and validation for one fixed fold."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


class RankingMetrics:
    def __init__(self, edges):
        source, _, self.y = edges.T
        order = np.argsort(source, kind="stable")
        blocks = np.split(order, np.flatnonzero(np.diff(source[order])) + 1)
        self.groups = [ix for ix in blocks if 0 < self.y[ix].sum() < len(ix)]
        if not self.groups:
            raise ValueError("No TF has both positives and background in the entire split")

    def score(self, scores):
        if scores.shape != self.y.shape or not np.isfinite(scores).all():
            raise ValueError("Invalid ranking scores")
        return dict(per_tf_auprc=float(np.mean([average_precision_score(self.y[i], scores[i]) for i in self.groups])),
                    global_auprc=average_precision_score(self.y, scores),
                    global_auroc=roc_auc_score(self.y, scores), eligible_TFs=len(self.groups),
                    candidates=len(self.y), prevalence=float(self.y.mean()))


def fit(bundle, config, out, device):
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from spark_grn.model import SPARKGRN
    from spark_grn.training import score_candidate_edges, seed_everything

    selection_metric = "per_tf_auprc"
    config.validate()
    seed_everything(config.training.seed)
    atac = bundle.gene_activity
    model = SPARKGRN(config.model, bundle.expression.shape[1], None if atac is None else atac.shape[1]).to(device)
    opt = config.training
    optimizer = torch.optim.AdamW(model.parameters(), lr=opt.learning_rate, weight_decay=opt.weight_decay)
    pos_weight = 1.0 if opt.fixed_pos_weight is None else opt.fixed_pos_weight
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
    pairs = torch.as_tensor(bundle.train[:, :2], dtype=torch.long)
    y = torch.as_tensor(bundle.train[:, 2], dtype=torch.float32)
    loader = DataLoader(TensorDataset(pairs, y), batch_size=opt.batch_size, shuffle=True)
    rna = bundle.expression.to(device)
    atac = None if atac is None else atac.to(device)
    graph, weights = bundle.edge_index.to(device), bundle.edge_weight.to(device)
    validation = RankingMetrics(bundle.validation)
    history, best_value, best_epoch = [], -np.inf, 0
    warmup = max(1, round(opt.epochs * opt.kl_warmup_fraction))
    checkpoint = out / "best_model.pth"
    for epoch in range(1, opt.epochs + 1):
        model.train()
        total = torch.zeros((), device=device)
        kl_scale = min(1.0, epoch / warmup) if opt.kl_warmup_fraction > 0 else 1.0
        for pair, label in loader:
            optimizer.zero_grad(set_to_none=True)
            logits, kl = model(rna, graph, weights, atac, pair.to(device))
            loss = criterion(logits, label.to(device)) + opt.kan_l1 * model.regularization_loss() + opt.kl_beta * kl_scale * kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), opt.gradient_clip_norm, error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach()
        val_scores = score_candidate_edges(model, bundle, bundle.validation[:, :2], device, opt.batch_size)
        values = validation.score(val_scores)
        history.append(dict(epoch=epoch, loss=float(total / len(loader)), **values))
        if values[selection_metric] > best_value:
            best_value, best_epoch = values[selection_metric], epoch
            torch.save(model.state_dict(), checkpoint)
        print(f"epoch {epoch}: val per-TF AP {values['per_tf_auprc']:.6f}; "
              f"global AP {values['global_auprc']:.6f}; best epoch {best_epoch} by {selection_metric}",
              flush=True)
        if epoch - best_epoch >= opt.patience:
            break
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    pd.DataFrame(history).to_csv(out / "training_history.csv", index=False)
    return model, {"best_epoch": best_epoch, f"best_validation_{selection_metric}": best_value}
