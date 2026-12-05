# Attribution: initial version of this pipeline was AI-generated (Claude, Anthropic)
# as part of our development process; reviewed, run, and extended by the authors.
# Course policy: AI-generated code is attributed per DS340 final project instructions.
"""Bookmaker odds -> implied probabilities, with the overround removed.

Decimal odds o_H, o_D, o_A imply raw probabilities 1/o. Their sum exceeds 1 by
the bookmaker's margin (the "overround"). We remove it by basic normalisation:

    p_k = (1/o_k) / sum_j (1/o_j)

which is the standard first-order correction (Shin's method is a possible
refinement later in the project).
"""
import numpy as np
import pandas as pd

# bookmakers present in the European Soccer Database, in preference order
BOOKS = ["B365", "BW", "WH", "LB", "IW", "VC", "PS"]


def implied_probs_one_book(df: pd.DataFrame, book: str) -> pd.DataFrame:
    """De-overrounded implied probabilities for one bookmaker.

    Returns a DataFrame with columns [f'{book}_pH', f'{book}_pD', f'{book}_pA',
    f'{book}_overround'] aligned with df. Rows with any missing/invalid odds
    are NaN.
    """
    o = df[[f"{book}H", f"{book}D", f"{book}A"]].astype(float)
    o = o.where(o > 1.0)                      # decimal odds must exceed 1
    inv = 1.0 / o
    s = inv.sum(axis=1, skipna=False)         # NaN if any leg is missing
    out = pd.DataFrame(index=df.index)
    out[f"{book}_pH"] = inv[f"{book}H"] / s
    out[f"{book}_pD"] = inv[f"{book}D"] / s
    out[f"{book}_pA"] = inv[f"{book}A"] / s
    out[f"{book}_overround"] = s - 1.0
    return out


def market_probs(df: pd.DataFrame) -> pd.DataFrame:
    """Market (consensus) probabilities for every match.

    For each match: the mean of the de-overrounded probabilities over all
    bookmakers that quoted it. Also returns B365-only columns, since Bet365
    is the single book with the best coverage.
    """
    per_book = {b: implied_probs_one_book(df, b) for b in BOOKS
                if f"{b}H" in df.columns}

    out = pd.DataFrame(index=df.index)
    for k in ["pH", "pD", "pA"]:
        stack = pd.concat([v[f"{b}_{k}"] for b, v in per_book.items()], axis=1)
        out[f"market_{k}"] = stack.mean(axis=1)          # skips NaN books
    out["market_n_books"] = pd.concat(
        [v[f"{b}_pH"].notna() for b, v in per_book.items()], axis=1
    ).sum(axis=1)

    if "B365" in per_book:
        b365 = per_book["B365"]
        out["b365_pH"] = b365["B365_pH"]
        out["b365_pD"] = b365["B365_pD"]
        out["b365_pA"] = b365["B365_pA"]
        out["b365_overround"] = b365["B365_overround"]

    # renormalise consensus (mean of normalised vectors is already ~normalised,
    # but guard against floating error)
    s = out[["market_pH", "market_pD", "market_pA"]].sum(axis=1)
    for k in ["market_pH", "market_pD", "market_pA"]:
        out[k] = out[k] / s
    return out


def sanity_check(probs: pd.DataFrame) -> None:
    p = probs[["market_pH", "market_pD", "market_pA"]].dropna()
    s = p.sum(axis=1)
    assert np.allclose(s, 1.0, atol=1e-9), "market probs must sum to 1"
    assert (p.values >= 0).all() and (p.values <= 1).all()
