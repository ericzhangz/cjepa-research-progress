"""Train-only ridge estimates of context and additional factual-history features.

This is a conditional-regression baseline, not a new native operator or an exact
separation of a single observation's public and history-dependent causes.  The
caller supplies future-native targets learned from actual offline futures and
must describe those targets.  No future label is accepted by deployment calls.
"""
import math

import torch


def _matrix(value, name, device=None):
    value = torch.as_tensor(value, dtype=torch.float64, device=device).detach()
    if value.ndim != 2 or not value.shape[0] or not value.shape[1]:
        raise ValueError(f'{name} must be a nonempty [samples, features] matrix')
    if not torch.isfinite(value).all():
        raise ValueError(f'{name} must be finite')
    return value


def _moments(value):
    mean = value.mean(0)
    scale = (value - mean).square().mean(0).sqrt()
    # Constant/numerically constant columns cannot supply additional evidence.
    numerical_zero = torch.finfo(value.dtype).eps * value.abs().amax(0)
    active = scale > numerical_zero
    return mean, torch.where(active, scale, torch.ones_like(scale)), active


def _checkpoint_header(state, kind):
    if (not isinstance(state, dict) or type(state.get('version')) is not int
            or state['version'] != 1 or state.get('kind') != kind):
        raise ValueError(f'Require {kind} checkpoint version 1')


def _checkpoint_tensor(state, name, shape=None, dtype=torch.float64, device=None):
    value = state[name]
    if not isinstance(value, torch.Tensor) or value.dtype != dtype:
        raise ValueError(f'{name} must be a {dtype} tensor')
    if shape is not None and tuple(value.shape) != tuple(shape):
        raise ValueError(f'{name} must have shape {tuple(shape)}')
    if device is not None and value.device != device:
        raise ValueError(f'{name} must use checkpoint device {device}')
    if not torch.isfinite(value).all():
        raise ValueError(f'{name} must be finite')
    return value.detach().clone()


class FactualScoreState:
    """Fixed-size sum/count cache of actual arrived scores, with no query state.

    append accepts one factual [batch, features] score at a time.  Inputs are
    detached and converted to float64; formed returns an independent average.
    Future outcomes, candidate predictions, and goals are not cache fields.
    """
    def __init__(self, batch_size, feature_dim, *, device=None):
        if any(type(size) is not int or size < 1 for size in (batch_size, feature_dim)):
            raise ValueError('batch_size and feature_dim must be positive integers')
        self.score_sum = torch.zeros(batch_size, feature_dim, dtype=torch.float64, device=device)
        self.count = 0

    @torch.no_grad()
    def append(self, score):
        score = _matrix(score, 'score', self.score_sum.device)
        if score.shape != self.score_sum.shape:
            raise ValueError('score shape differs from the factual cache')
        updated = self.score_sum + score
        if not torch.isfinite(updated).all():
            raise ValueError('accumulated score is not finite')
        self.score_sum = updated
        self.count += 1
        return self

    def formed(self):
        if self.count == 0:
            raise RuntimeError('At least one factual arrival is required')
        return (self.score_sum / self.count).detach().clone()

    def state_dict(self):
        return dict(version=1, kind='FactualScoreState', count=self.count,
                    score_sum=self.score_sum.detach().clone())

    def load_state_dict(self, state):
        _checkpoint_header(state, 'FactualScoreState')
        count = state['count']
        if type(count) is not int or count < 0:
            raise ValueError('count must be a nonnegative integer')
        score_sum = _checkpoint_tensor(state, 'score_sum', self.score_sum.shape)
        if count == 0 and torch.count_nonzero(score_sum):
            raise ValueError('An empty factual cache must have a zero sum')
        self.score_sum, self.count = score_sum, count
        return self

    def clone(self):
        return FactualScoreState(*self.score_sum.shape).load_state_dict(self.state_dict())


class DualRidge:
    """Ridge with train-only feature scaling and an unpenalized intercept.

    Divide standardized inputs by sqrt(number of active columns), using 1
    when no column is active.  The resulting Z Z.T kernel is the average
    standardized inner product; repeating the entire feature set preserves it.
    Fit mean squared error + ridge * ||W||^2 using
    alpha = (Z Z.T + n * ridge I)^-1 (Y - mean(Y)).  Targets are not scaled.
    Computation and outputs use float64 on the training input's device.
    The fixed default ridge=1 controls shrinkage; no selection is performed.
    Rank-deficient/constant-input stress checks are in check_identities().
    """
    def __init__(self, ridge=1.0):
        if not torch.isfinite(torch.tensor(ridge)) or ridge <= 0:
            raise ValueError('ridge must be finite and positive')
        self.ridge = float(ridge)
        self.fitted = False

    @torch.no_grad()
    def fit(self, x, y):
        x = _matrix(x, 'x')
        y = torch.as_tensor(y, dtype=x.dtype, device=x.device).detach()
        if y.ndim < 1 or y.shape[0] != x.shape[0] or not y.numel():
            raise ValueError('y must have the same nonempty sample axis as x')
        if not torch.isfinite(y).all():
            raise ValueError('y must be finite')
        self.mean, self.scale, self.active = _moments(x)
        self.feature_normalizer = self.active.sum().clamp_min(1).to(x.dtype).sqrt()
        self.train_z = ((x - self.mean) / self.scale) * self.active / self.feature_normalizer
        self.target_shape = y.shape[1:]
        flat_y = y.reshape(len(y), -1)
        self.target_mean = flat_y.mean(0)
        gram = self.train_z @ self.train_z.T
        gram.diagonal().add_(len(x) * self.ridge)
        self.alpha = torch.linalg.solve(gram, flat_y - self.target_mean)
        self.fitted = True
        return self

    @torch.no_grad()
    def predict(self, x):
        if not self.fitted:
            raise RuntimeError('fit must precede predict')
        x = _matrix(x, 'x', self.mean.device)
        if x.shape[1] != len(self.mean):
            raise ValueError('x feature count differs from training')
        z = ((x - self.mean) / self.scale) * self.active / self.feature_normalizer
        value = self.target_mean + (z @ self.train_z.T) @ self.alpha
        if not torch.isfinite(value).all():
            raise ValueError('prediction is not finite')
        return value.reshape((len(x),) + self.target_shape)

    def state_dict(self):
        """Export fitted statistics as tensors/primitives, without class pickles."""
        if not self.fitted:
            raise RuntimeError('fit must precede state_dict')
        fields = ('mean', 'scale', 'active', 'feature_normalizer', 'train_z',
                  'target_mean', 'alpha')
        return dict(version=1, kind='DualRidge', ridge=self.ridge,
                    target_shape=list(self.target_shape),
                    **{name: getattr(self, name).detach().clone() for name in fields})

    def load_state_dict(self, state):
        """Load version 1; preserve the saved tensors' device and validate shapes."""
        _checkpoint_header(state, 'DualRidge')
        ridge = DualRidge(state['ridge']).ridge
        target_shape = state['target_shape']
        if not isinstance(target_shape, (list, tuple)) or any(
                type(size) is not int or size < 1 for size in target_shape):
            raise ValueError('target_shape must contain positive integer dimensions')
        train_z = _checkpoint_tensor(state, 'train_z')
        if train_z.ndim != 2 or not all(train_z.shape):
            raise ValueError('train_z must be a nonempty matrix')
        n, d = train_z.shape
        p, device = math.prod(target_shape), train_z.device
        loaded = dict(train_z=train_z,
                      mean=_checkpoint_tensor(state, 'mean', (d,), device=device),
                      scale=_checkpoint_tensor(state, 'scale', (d,), device=device),
                      active=_checkpoint_tensor(state, 'active', (d,), torch.bool, device),
                      feature_normalizer=_checkpoint_tensor(state, 'feature_normalizer', (), device=device),
                      target_mean=_checkpoint_tensor(state, 'target_mean', (p,), device=device),
                      alpha=_checkpoint_tensor(state, 'alpha', (n, p), device=device))
        normalizer = loaded['active'].sum().clamp_min(1).to(torch.float64).sqrt()
        if (loaded['scale'] <= 0).any() or not torch.isclose(
                loaded['feature_normalizer'], normalizer, rtol=4*torch.finfo(torch.float64).eps, atol=0):
            raise ValueError('Invalid training scale or feature normalizer')
        if torch.count_nonzero(train_z[:, ~loaded['active']]):
            raise ValueError('Inactive training features must be zero')
        self.__dict__.update(loaded, ridge=ridge, target_shape=tuple(target_shape), fitted=True)
        return self


class ConditionalResidualizer:
    """Keep X->S nuisance and X->future-native-target estimates separate.

    fit(X, S, Y, target_description=...) uses training trajectories only.
    history(X_new, S_new) estimates extra source information from legal facts;
    context(X_new) estimates the public target component.  An external receiver
    can learn the standardized history -> training_target_residual relation.
    The latter target is Y - context(X), not a source-action residual fit.

    Ridge residualization is an estimate: shrinkage/model misspecification can
    leave context information in history features.  It does not identify an
    exact conditional mean or distinguish every single residual's causes.
    """
    def __init__(self, ridge=1.0):
        self.source_nuisance = DualRidge(ridge)
        self.target_context = DualRidge(ridge)
        self.fitted = False

    @torch.no_grad()
    def fit(self, public_inputs, source_features, future_native_targets, *,
            target_description):
        if not isinstance(target_description, str) or not target_description.strip():
            raise ValueError('target_description must state the offline target')
        x = _matrix(public_inputs, 'public_inputs')
        source = _matrix(source_features, 'source_features', x.device)
        if len(source) != len(x):
            raise ValueError('source and public sample counts differ')
        self.source_nuisance.fit(x, source)
        self.target_context.fit(x, future_native_targets)
        residual = source - self.source_nuisance.predict(x)
        self.history_mean, self.history_scale, self.history_active = _moments(residual)
        # Cancellation relative to the original source is not new evidence.
        source_roundoff = torch.finfo(source.dtype).eps * source.abs().amax(0)
        self.history_active &= self.history_scale * self.history_active > source_roundoff
        target = torch.as_tensor(future_native_targets, dtype=x.dtype, device=x.device)
        self.training_target_residual = (target - self.target_context.predict(x)).detach().clone()
        self.target_description = target_description.strip()
        self.fitted = True
        return self

    @torch.no_grad()
    def history(self, public_inputs, source_features):
        if not self.fitted:
            raise RuntimeError('fit must precede history')
        source = _matrix(source_features, 'source_features', self.history_mean.device)
        nuisance = self.source_nuisance.predict(public_inputs)
        if source.shape != nuisance.shape:
            raise ValueError('source shape differs from nuisance prediction')
        residual = source - nuisance - self.history_mean
        result = (residual / self.history_scale) * self.history_active
        if not torch.isfinite(result).all():
            raise ValueError('history features are not finite')
        return result

    def context(self, public_inputs):
        if not self.fitted:
            raise RuntimeError('fit must precede context')
        return self.target_context.predict(public_inputs)

    def state_dict(self):
        """Include offline training residuals so the fitted state is reproducible."""
        if not self.fitted:
            raise RuntimeError('fit must precede state_dict')
        fields = ('history_mean', 'history_scale', 'history_active', 'training_target_residual')
        return dict(version=1, kind='ConditionalResidualizer',
                    source_nuisance=self.source_nuisance.state_dict(),
                    target_context=self.target_context.state_dict(),
                    target_description=self.target_description,
                    **{name: getattr(self, name).detach().clone() for name in fields})

    def load_state_dict(self, state):
        _checkpoint_header(state, 'ConditionalResidualizer')
        source = DualRidge().load_state_dict(state['source_nuisance'])
        target = DualRidge().load_state_dict(state['target_context'])
        if (len(source.target_shape) != 1 or source.train_z.shape != target.train_z.shape
                or source.ridge != target.ridge or source.mean.device != target.mean.device):
            raise ValueError('Source and context checkpoint dimensions/ridge/device disagree')
        description = state['target_description']
        if not isinstance(description, str) or not description.strip():
            raise ValueError('target_description must state the offline target')
        d, device = source.target_shape[0], source.mean.device
        loaded = dict(
            history_mean=_checkpoint_tensor(state, 'history_mean', (d,), device=device),
            history_scale=_checkpoint_tensor(state, 'history_scale', (d,), device=device),
            history_active=_checkpoint_tensor(state, 'history_active', (d,), torch.bool, device),
            training_target_residual=_checkpoint_tensor(
                state, 'training_target_residual', (len(target.train_z),) + target.target_shape,
                device=device))
        if (loaded['history_scale'] <= 0).any():
            raise ValueError('History scale must be positive')
        self.__dict__.update(loaded, source_nuisance=source, target_context=target,
                             target_description=description, fitted=True)
        return self


def check_identities():
    """Hand-solvable identities; no data files, model, or training pipeline."""
    x = torch.tensor([[-1.], [1.]], dtype=torch.float64)
    # Z.T Z = 2; n*ridge = 2, so slope 3 shrinks to 3/2.
    fit = DualRidge().fit(x, 7 + 3*x)
    expected = torch.tensor([[5.5], [8.5]], dtype=torch.float64)
    torch.testing.assert_close(fit.predict(x), expected)
    torch.testing.assert_close(fit.predict(torch.zeros_like(x)), torch.full_like(x, 7))
    # Repeating the same feature leaves the averaged kernel unchanged.
    duplicate = x.repeat(1, 2)
    duplicate_fit = DualRidge().fit(duplicate, 7 + 3*x)
    torch.testing.assert_close(duplicate_fit.train_z @ duplicate_fit.train_z.T,
                               fit.train_z @ fit.train_z.T)
    torch.testing.assert_close(duplicate_fit.predict(duplicate), expected)
    constant_fit = DualRidge().fit(torch.ones_like(duplicate), 7 + 3*x)
    torch.testing.assert_close(constant_fit.predict(99*torch.ones_like(duplicate)),
                               torch.full_like(x, 7))
    # A constant source supplies no estimated extra-history direction, even if
    # an unseen source value changes; training supplied no such evidence.
    residualizer = ConditionalResidualizer().fit(
        x, torch.full_like(x, 4), 7 + 3*x,
        target_description='hand example of offline future-native coefficient')
    torch.testing.assert_close(residualizer.history(x, torch.full_like(x, 99)), torch.zeros_like(x))
    torch.testing.assert_close(residualizer.training_target_residual, 1.5*x)
    original_mean = residualizer.target_context.mean.clone()
    residualizer.context(torch.tensor([[100.]], dtype=torch.float64))
    torch.testing.assert_close(residualizer.target_context.mean, original_mean)
    for invalid in (float('nan'), float('inf')):
        try:
            fit.predict(torch.tensor([[invalid]]))
        except ValueError:
            pass
        else:
            raise AssertionError('nonfinite input was accepted')
    return {'dual_ridge_hand_identity': True, 'rank_deficiency': True,
            'zero_source_residual': True, 'train_only_statistics': True,
            'finite_validation': True}


if __name__ == '__main__':
    print(check_identities())
