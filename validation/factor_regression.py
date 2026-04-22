"""Fama-French 4-factor regression with Newey-West HAC standard errors.

R_p,t - R_f,t = alpha + b * MKTRF + s * SMB + h * HML + m * UMD + eps
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


def ff4_regression(portfolio_returns: pd.Series, ff_factors: pd.DataFrame, nw_lags: int = 5) -> dict:
    """
    portfolio_returns: daily net returns indexed by date.
    ff_factors: DataFrame with columns [mktrf, smb, hml, umd, rf] indexed by date.
    """
    pr = portfolio_returns.rename("ret").to_frame()
    pr.index = pd.to_datetime(pr.index)
    ff = ff_factors.copy()
    ff["date"] = pd.to_datetime(ff["date"])
    ff = ff.set_index("date")

    df = pr.join(ff, how="inner").dropna()
    for c in ("ret", "mktrf", "smb", "hml", "umd", "rf"):
        df[c] = df[c].astype(float)
    df["excess"] = df["ret"] - df["rf"]

    X = sm.add_constant(df[["mktrf", "smb", "hml", "umd"]]).astype(float)
    y = df["excess"].astype(float)
    model = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": nw_lags})

    out = {
        "alpha_daily": float(model.params["const"]),
        "alpha_annualized": float(model.params["const"] * 252),
        "alpha_tstat": float(model.tvalues["const"]),
        "alpha_pvalue": float(model.pvalues["const"]),
        "beta_mkt": float(model.params["mktrf"]),
        "beta_smb": float(model.params["smb"]),
        "beta_hml": float(model.params["hml"]),
        "beta_umd": float(model.params["umd"]),
        "r_squared": float(model.rsquared),
        "r_squared_adj": float(model.rsquared_adj),
        "n_obs": int(model.nobs),
        "summary_text": str(model.summary()),
    }
    return out
