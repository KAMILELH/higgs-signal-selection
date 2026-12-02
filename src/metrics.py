"""Official regularized AMS and exact threshold optimization."""
import numpy as np


def ams(s, b, br=10.0):
    s, b = np.asarray(s, dtype=float), np.asarray(b, dtype=float)
    if np.any(s < 0) or np.any(b < 0) or br <= 0:
        raise ValueError('Yields must be nonnegative; regularizer must be positive.')
    return np.sqrt(np.maximum(0., 2*((s+b+br)*np.log1p(s/(b+br))-s)))


def _validate(y, p, w):
    y, p, w = map(np.asarray, (y,p,w))
    if y.ndim != 1 or y.shape != p.shape or y.shape != w.shape or not len(y):
        raise ValueError('Expected nonempty aligned 1-D arrays.')
    if not np.isin(y,[0,1]).all() or not np.isfinite(p).all() or not np.isfinite(w).all() or (w<0).any():
        raise ValueError('Invalid labels, scores or weights.')
    return y,p.astype(float),w.astype(float)


def yields(y, predictions, w):
    y,p,w = _validate(y,predictions,w)
    if not np.isin(p,[0,1]).all():
        raise ValueError('Predictions must be binary.')
    return float(w[(y==1)&(p==1)].sum()), float(w[(y==0)&(p==1)].sum())


def ams_score(y, predictions, w):
    return float(ams(*yields(y,predictions,w)))


def threshold_curve(y, scores, w):
    """All attainable selections for score >= threshold, including select none.
    Sort once (O(n log n)); never split tied scores.
    """
    y,p,w = _validate(y,scores,w)
    order = np.argsort(-p, kind='stable')
    p,y,w = p[order],y[order],w[order]
    ends = np.r_[np.flatnonzero(p[1:] != p[:-1]), len(p)-1]
    s = np.cumsum(w*(y==1))[ends]
    b = np.cumsum(w*(y==0))[ends]
    thresholds = np.r_[np.nextafter(p[0], np.inf), p[ends]]
    return thresholds, np.r_[0.,ams(s,b)]


def optimize_threshold(y, scores, w):
    thresholds, values = threshold_curve(y,scores,w)
    i = int(np.argmax(values))  # ties favor highest threshold
    return float(thresholds[i]), float(values[i])
