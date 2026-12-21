"""Two-stage elastic-net fixed effects followed by a spatial GP."""
from dataclasses import dataclass
import numpy as np
from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import GroupKFold
from .elastic_net import fit_elastic_net
from .spatial_gp import fit_spatial_gp_glmm, fit_spatial_gp_lmm


def fit_gaussian_elastic_net(x, y, folds, n_lambdas=40):
    from .spatial_gp import LinearFit
    x, y, folds = np.asarray(x), np.asarray(y), np.asarray(folds)
    if x.shape[1] == 0:
        return LinearFit(float(y.mean()), np.empty(0))
    splits = [(np.flatnonzero(folds != f), np.flatnonzero(folds == f))
              for f in np.unique(folds)]
    if len(splits) < 2:
        raise ValueError("elastic-net requires at least two folds")
    model = ElasticNetCV(l1_ratio=[0.05, 0.25, 0.5, 0.75, 1.0],
                         cv=splits, alphas=np.logspace(1, -4, n_lambdas) * max(float(np.std(y)), 1e-8),
                         max_iter=50000)
    model.fit(x, y)
    # Evaluate a=0 with Ridge, then apply the same 1-SE rule to all ratios.
    from sklearn.linear_model import ElasticNet, Ridge
    lambdas = np.asarray(model.alphas_)
    ridge_losses = np.empty((len(lambdas), len(splits)))
    for fold, (train, held) in enumerate(splits):
        for j, lam in enumerate(lambdas):
            fit = Ridge(alpha=len(train) * lam).fit(x[train], y[train])
            ridge_losses[j, fold] = np.mean((y[held] - fit.predict(x[held]))**2)
    losses = np.concatenate([ridge_losses[None, :, :], np.asarray(model.mse_path_)], axis=0)
    ratios = np.array([0.0, 0.05, 0.25, 0.5, 0.75, 1.0])
    means = losses.mean(axis=2)
    ratio_idx, best_idx = np.unravel_index(np.argmin(means), means.shape)
    se = losses[ratio_idx, best_idx].std(ddof=1) / np.sqrt(len(splits))
    eligible = np.flatnonzero(means[ratio_idx] <= means[ratio_idx, best_idx] + se)
    lam = float(np.max(lambdas[eligible]))
    ratio = float(ratios[ratio_idx])
    if ratio == 0:
        fit = Ridge(alpha=len(y) * lam).fit(x, y)
    else:
        fit = ElasticNet(alpha=lam, l1_ratio=ratio, max_iter=50000).fit(x, y)
    return LinearFit(float(fit.intercept_), fit.coef_.copy())



@dataclass
class FixedSpatialFit:
    fixed: object
    spatial: object
    binary: bool

    def predict_probability(self, x, coords, sections=None):
        return self.spatial.predict_probability(
            np.empty((len(x), 0)), coords, sections,
            offset=self.fixed.intercept + x @ self.fixed.coefficients)

    def predict(self, x, coords, sections=None):
        return self.fixed.predict(x) + self.spatial.predict(
            np.empty((len(x), 0)), coords, sections)


def fit_regularized_pooled(x, y, coords, sections, *, binary,
                           inducing_per_section=24, lengthscale=None, n_lambdas=40):
    # Keep spatially nearby observations in the same tuning fold.
    from sklearn.cluster import KMeans
    coords, sections = np.asarray(coords), np.asarray(sections).astype(str)
    groups = np.empty(len(y), dtype=object)
    for section in np.unique(sections):
        idx = np.flatnonzero(sections == section)
        n = min(12, len(np.unique(coords[idx], axis=0)))
        labels = KMeans(n_clusters=n, random_state=0, n_init=10).fit_predict(coords[idx])
        groups[idx] = [f"{section}:{label}" for label in labels]
    _, groups = np.unique(groups, return_inverse=True)
    nfold = min(5, len(np.unique(groups)))
    if nfold < 2:
        raise ValueError("pooled elastic-net requires at least two spatial blocks")
    folds = np.empty(len(y), dtype=int)
    for k, (_, held) in enumerate(GroupKFold(n_splits=nfold).split(x, y, groups)):
        folds[held] = k
    if binary:
        fixed = fit_elastic_net(x, y, folds, n_lambdas=n_lambdas)
    else:
        fixed = fit_gaussian_elastic_net(x, y, folds, n_lambdas=n_lambdas)
    offset = fixed.intercept + x @ fixed.coefficients
    empty = np.empty((len(y), 0))
    if binary:
        spatial = fit_spatial_gp_glmm(empty, y, coords, sections, offset=offset,
                    inducing_per_section=inducing_per_section, lengthscale=lengthscale)
    else:
        spatial = fit_spatial_gp_lmm(empty, y - offset, coords, sections,
                    inducing_per_section=inducing_per_section, lengthscale=lengthscale)
    return FixedSpatialFit(fixed, spatial, binary)
