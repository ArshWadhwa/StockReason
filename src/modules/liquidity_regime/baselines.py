from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def logistic(features, labels, fit, test):
    columns = ["amihud_illiquidity", "log_turnover"]
    estimator = make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression())
    estimator.fit(features.loc[fit, columns], labels[fit])
    return estimator.predict_proba(features.loc[test, columns])[:, 1]
