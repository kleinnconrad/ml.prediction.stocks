import os
import json
import yfinance as yf
import pandas as pd
import logging
import time
import random
import requests
from datetime import date
from typing import Optional
from config.settings import load_settings

logger = logging.getLogger(__name__)

FUNDAMENTALS_DIR = os.path.join('data', 'raw', 'fundamentals')
MANIFEST_PATH = os.path.join(FUNDAMENTALS_DIR, '_manifest.json')
_cache_age_checked = False

def write_cache_manifest(updated: date, tickers_cached: int) -> None:
    """
    Records when scripts/update_fundamentals.py last refreshed the cache.
    
    File modification times cannot be used for this: in a git checkout every file has
    the checkout time.
    """
    os.makedirs(FUNDAMENTALS_DIR, exist_ok=True)
    with open(MANIFEST_PATH, 'w', encoding='utf-8') as f:
        json.dump({"last_updated": updated.isoformat(), "tickers_cached": tickers_cached}, f, indent=2)
        f.write("\n")

def cache_last_updated() -> Optional[date]:
    """
    Returns the date of the last refresh of the fundamentals cache, or None if the
    manifest is missing.
    """
    if not os.path.exists(MANIFEST_PATH):
        return None
    with open(MANIFEST_PATH, 'r', encoding='utf-8') as f:
        return date.fromisoformat(json.load(f)['last_updated'])

def cache_age_days(today: Optional[date] = None) -> Optional[int]:
    """
    Returns the age of the fundamentals cache in days, or None if it is unknown.
    """
    last_updated = cache_last_updated()
    if last_updated is None:
        return None
    return ((today or date.today()) - last_updated).days

def warn_if_cache_is_stale() -> None:
    """
    Logs a warning (once per process) if the cache is older than `fundamentals_max_age_days`.
    """
    global _cache_age_checked
    if _cache_age_checked:
        return
    _cache_age_checked = True
    max_age = int(load_settings()['fundamentals_max_age_days'])
    age = cache_age_days()
    if age is None:
        logger.warning(f"Fundamentals cache age is unknown ({MANIFEST_PATH} missing). Run scripts/update_fundamentals.py.")
    elif age > max_age:
        logger.warning(f"Fundamentals cache is {age} days old (limit {max_age}). Run scripts/update_fundamentals.py.")

def fetch_fundamentals(ticker: str) -> pd.DataFrame:
    """
    Returns the quarterly (or half-yearly) financial statements of a ticker.
    
    Reads the local cache written by scripts/update_fundamentals.py and falls back to
    Yahoo Finance (which blocks GitHub Actions runners) for tickers without a cache file.
    
    Args:
        ticker (str): The stock ticker symbol.
        
    Returns:
        pd.DataFrame: One row per statement date (oldest first), filtered to the
        FUNDAMENTAL_UNIVERSE line items; empty if nothing could be fetched.
    """
    # 1. Check local cache first (created by scripts/update_fundamentals.py)
    safe_ticker = ticker.replace('.', '_')
    cache_path = os.path.join(FUNDAMENTALS_DIR, f"{safe_ticker}.csv")
    if os.path.exists(cache_path):
        warn_if_cache_is_stale()
        logger.info(f"Loaded cached fundamentals for {ticker} from {cache_path}")
        df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        return df

    # 2. If not in cache, try fetching from Yahoo Finance (fallback for local runs)
    session = requests.Session()
    # Use a standard Chrome user agent to help prevent silent blocks by Yahoo Finance
    session.headers.update({
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/115.0.0.0 Safari/537.36'
    })
    
    tickers_to_try = [ticker]
    if ticker.endswith('.DE'):
        # Safely try the Frankfurt exchange if Xetra fails
        tickers_to_try.append(ticker[:-3] + '.F')
        
    from config.universe import FUNDAMENTAL_UNIVERSE
        
    for t in tickers_to_try:
        max_retries = 3
        backoff_delay = 2.0
        
        for attempt in range(max_retries):
            # Introduce an increased jitter of 2.0 to 4.0 seconds
            jitter = random.uniform(2.0, 4.0)
            time.sleep(jitter)
            
            logger.info(f"Fetching fundamental data for {t} (Attempt {attempt+1}/{max_retries})...")
            try:
                stock = yf.Ticker(t, session=session)
                
                # Fetching quarterly financials, balance sheet, and cashflow
                financials = stock.quarterly_financials.T
                balance_sheet = stock.quarterly_balance_sheet.T
                cashflow = stock.quarterly_cashflow.T
                
                # Combine them into one dataframe
                fundamentals = pd.concat([financials, balance_sheet, cashflow], axis=1)
                
                # Drop duplicated columns
                fundamentals = fundamentals.loc[:, ~fundamentals.columns.duplicated()]
                
                # Filter strictly by the useful variable universe
                cols_to_keep = [c for c in FUNDAMENTAL_UNIVERSE if c in fundamentals.columns]
                fundamentals = fundamentals[cols_to_keep]
                
                if fundamentals.empty:
                    logger.warning(f"No fundamental data found for {t} on attempt {attempt+1}.")
                    # If empty, wait longer before retry
                    time.sleep(backoff_delay)
                    backoff_delay *= 2
                    continue
                    
                # Ensure the index is datetime
                fundamentals.index = pd.to_datetime(fundamentals.index)
                fundamentals = fundamentals.sort_index()
                
                # Return the raw quarterly data, sorted by date (oldest to newest)
                return fundamentals
                
            except Exception as e:
                logger.warning(f"Failed to fetch fundamental data for {t} on attempt {attempt+1}: {e}")
                time.sleep(backoff_delay)
                backoff_delay *= 2
                
    logger.error(f"Exhausted all ticker variations and retries for {ticker}. Returning empty DataFrame.")
    return pd.DataFrame()
