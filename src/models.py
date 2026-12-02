"""Two reproducible model families with train-only preprocessing."""
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier


def logistic(seed):
    return Pipeline([
        ('impute', SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True)),
        ('scale', StandardScaler()),
        ('model', LogisticRegression(max_iter=1000, random_state=seed))])


def xgb(seed, jobs, **params):
    defaults = dict(n_estimators=300, max_depth=5, learning_rate=.05,
                    subsample=.8, colsample_bytree=.8, reg_lambda=1,
                    min_child_weight=1)
    defaults.update(params)
    return XGBClassifier(**defaults, tree_method='hist', objective='binary:logistic',
                         eval_metric='logloss', random_state=seed, n_jobs=jobs)
