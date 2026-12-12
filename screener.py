#!/usr/bin/env python3
"""
SteVestor Screener v2 — Algoritmo de descoberta de tickers
Corre semanalmente, varre US + Europa, pontua por crescimento + qualidade,
e identifica candidatos a oportunidade (qualidade + preço deprimido + sem
red flags). Grava tudo no Supabase, nunca apaga scans antigos — cada ticker
que já foi candidato fica rastreável para sempre via a view
screener_candidatos_historico (ver supabase/screener_schema_v2.sql).

Uso:
  python screener.py                    # Corre o scan completo
  python screener.py --universo us      # Só US
  python screener.py --universo europa  # Só Europa
  python screener.py --dry-run          # Não grava no Supabase, exporta CSV
  python screener.py --tickers AAPL,RKLB,NVO  # Testar tickers específicos
  python screener.py --no-explicacao    # Salta a chamada à Anthropic API
  python screener.py --no-email         # Não envia email de notificação
"""

import os
import sys
import json
import argparse
import time
import logging
from datetime import datetime, date, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

import pandas as pd
import numpy as np
import yfinance as yf

# ---------------------------------------------------------------------------
# Configuração
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("screener")

# Supabase — ler das env vars (Railway injeta estas)
SUPABASE_URL = os.environ.get("SUPABASE_URL", "")
SUPABASE_KEY = os.environ.get("SUPABASE_SERVICE_KEY", "") or os.environ.get("SUPABASE_KEY", "")

# Anthropic — para explicações em linguagem simples dos candidatos
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
ANTHROPIC_MODEL = "claude-sonnet-5"

# Resend — notificação por email quando há candidatos novos.
# ALERT_EMAIL tem de vir definido nas env vars do serviço Railway — sem
# fallback hardcoded aqui (define-o nas variáveis do serviço, igual ao
# backend principal).
RESEND_API_KEY = os.environ.get("RESEND_API_KEY", "")
ALERT_EMAIL = os.environ.get("ALERT_EMAIL", "")
FROM_EMAIL = "SteVestor <onboarding@resend.dev>"

# Thresholds mínimos por fase
THRESHOLDS = {
    "pre_lucro": {
        "revenue_growth": 0.20,
        "gross_margin": 0.35,
        "min_score": 55,
        "max_debt_equity": 3.0,
    },
    "crescimento": {
        "revenue_growth": 0.10,
        "gross_margin": 0.30,
        "min_score": 50,
        "max_debt_equity": 2.0,
    },
    "madura": {
        "revenue_growth": 0.03,
        "gross_margin": 0.25,
        "min_score": 45,
        "max_debt_equity": 1.5,
    },
}

# Pré-filtros globais
MIN_MARKET_CAP = 300_000_000  # $300M
MIN_AVG_VOLUME = 100_000

# Sectores a excluir (métricas fundamentais não comparáveis)
EXCLUDED_SECTORS = {"Financial Services"}

# Máximo de threads para yfinance
MAX_WORKERS = 10

# Delay entre requests para não ser rate-limited
REQUEST_DELAY = 0.3  # segundos

# Parâmetros do DCF reverso (stage 3)
DCF_ANOS = 5
DCF_TAXA_DESCONTO = 0.09
DCF_CRESCIMENTO_TERMINAL = 0.025


# ---------------------------------------------------------------------------
# 1. Obter universo de tickers
# ---------------------------------------------------------------------------

def get_sp500_tickers() -> list[str]:
    """S&P 500 via Wikipedia."""
    try:
        tables = pd.read_html("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies")
        df = tables[0]
        tickers = df["Symbol"].str.replace(".", "-", regex=False).tolist()
        log.info(f"S&P 500: {len(tickers)} tickers")
        return tickers
    except Exception as e:
        log.error(f"Erro ao obter S&P 500: {e}")
        return []


def get_nasdaq100_tickers() -> list[str]:
    """NASDAQ 100 via Wikipedia."""
    try:
        tables = pd.read_html("https://en.wikipedia.org/wiki/Nasdaq-100")
        for t in tables:
            if "Ticker" in t.columns:
                tickers = t["Ticker"].str.replace(".", "-", regex=False).tolist()
                log.info(f"NASDAQ 100: {len(tickers)} tickers")
                return tickers
        log.warning("Tabela NASDAQ 100 não encontrada")
        return []
    except Exception as e:
        log.error(f"Erro ao obter NASDAQ 100: {e}")
        return []


def get_russell2000_tickers() -> list[str]:
    """Russell 2000 via holdings públicos do ETF IWM (iShares).
    Fallback: lista vazia (o universo US já cobre S&P500+Nasdaq100)."""
    try:
        import requests as req
        url = (
            "https://www.ishares.com/us/products/239710/"
            "ishares-russell-2000-etf/1467271812596.ajax"
            "?fileType=csv&fileName=IWM_holdings&dataType=fund"
        )
        resp = req.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
        if resp.status_code != 200 or len(resp.text) < 1000:
            raise ValueError("resposta vazia ou inválida")

        lines = resp.text.splitlines()
        start = next(i for i, l in enumerate(lines) if l.startswith("Ticker"))
        from io import StringIO
        csv_body = "\n".join(lines[start:])
        df = pd.read_csv(StringIO(csv_body))
        tickers = (
            df["Ticker"].dropna().astype(str).str.strip()
            .replace("", np.nan).dropna().tolist()
        )
        tickers = [t for t in tickers if t.isalnum() and len(t) <= 6]
        log.info(f"Russell 2000 (via IWM holdings): {len(tickers)} tickers")
        return tickers
    except Exception as e:
        log.warning(f"Russell 2000 indisponível ({e}) — a prosseguir sem ele")
        return []


def get_stoxx600_tickers() -> list[str]:
    """Europa — blue chips + mid caps via listas curadas (mais fiável que
    scraping da Wikipedia, que raramente tem a tabela completa com tickers
    yfinance-compatíveis)."""
    european_blue_chips = [
        # UK — FTSE 100
        "AZN.L", "SHEL.L", "ULVR.L", "HSBA.L", "BP.L", "GSK.L", "RIO.L",
        "LSEG.L", "DGE.L", "REL.L", "BATS.L", "PRU.L", "NG.L", "VOD.L",
        "AAL.L", "LLOY.L", "BARC.L", "STAN.L", "ABF.L", "CRH.L",
        "III.L", "ANTO.L", "AHT.L", "BA.L", "BDEV.L", "BKG.L", "BNZL.L",
        "CPG.L", "DCC.L", "EXPN.L", "FRES.L", "GLEN.L", "HLMA.L", "IAG.L",
        "IHG.L", "IMB.L", "ITRK.L", "JD.L", "KGF.L", "LAND.L", "LGEN.L",
        "MNG.L", "MRO.L", "NXT.L", "PSON.L", "PSN.L", "RKT.L", "RMV.L",
        "RTO.L", "SBRY.L", "SGE.L", "SGRO.L", "SMDS.L", "SMIN.L", "SN.L",
        "SPX.L", "SSE.L", "TSCO.L", "WEIR.L", "WPP.L", "WTB.L",
        # Netherlands
        "ASML.AS", "UNA.AS", "INGA.AS", "PHIA.AS", "AD.AS", "WKL.AS",
        "RAND.AS", "HEIA.AS", "AGN.AS", "NN.AS", "ASM.AS", "BESI.AS",
        "DSFIR.AS", "EXO.AS", "IMCD.AS", "KPN.AS", "PRX.AS", "URW.AS",
        # France
        "MC.PA", "OR.PA", "TTE.PA", "SAN.PA", "AI.PA", "SU.PA", "BN.PA",
        "CS.PA", "AIR.PA", "SAF.PA", "DSY.PA", "HO.PA", "RI.PA", "KER.PA",
        "BNP.PA", "ACA.PA", "GLE.PA", "VIV.PA", "CAP.PA", "SGO.PA",
        "EL.PA", "ENGI.PA", "LR.PA", "ML.PA", "ORA.PA", "PUB.PA", "RMS.PA",
        "STLAP.PA", "STMPA.PA", "TEP.PA", "VIE.PA", "WLN.PA",
        # Germany
        "SAP.DE", "SIE.DE", "ALV.DE", "DTE.DE", "BAS.DE", "MRK.DE",
        "BMW.DE", "VOW3.DE", "ADS.DE", "MUV2.DE", "DHL.DE", "HEN3.DE",
        "RWE.DE", "IFX.DE", "BEI.DE", "FRE.DE", "1COV.DE", "AIR.DE",
        "BAYN.DE", "CON.DE", "DB1.DE", "DBK.DE", "DPW.DE", "EOAN.DE",
        "FME.DE", "HEI.DE", "HFG.DE", "MBG.DE", "MTX.DE", "PAH3.DE",
        "PUM.DE", "QIA.DE", "SRT3.DE", "SY1.DE", "VNA.DE", "ZAL.DE",
        # Switzerland
        "NESN.SW", "ROG.SW", "NOVN.SW", "UBSG.SW", "ABBN.SW", "SIKA.SW",
        "ZURN.SW", "LONN.SW", "GIVN.SW", "CFR.SW", "GEBN.SW", "HOLN.SW",
        "LOGN.SW", "PGHN.SW", "SCMN.SW", "SGSN.SW", "SLHN.SW", "SOON.SW",
        "STMN.SW", "UHR.SW",
        # Denmark / Sweden / Norway
        "NVO", "NOVO-B.CO", "DSV.CO", "VWS.CO", "CARL-B.CO", "AMBU-B.CO",
        "CHR.CO", "COLO-B.CO", "DANSKE.CO", "GN.CO", "GMAB.CO", "ISS.CO",
        "MAERSK-B.CO", "ORSTED.CO", "PNDORA.CO", "RBREW.CO", "TRYG.CO",
        "VOLV-B.ST", "ERIC-B.ST", "ASSA-B.ST", "SAND.ST", "HEXA-B.ST",
        "ALFA.ST", "ATCO-A.ST", "BOL.ST", "ELUX-B.ST", "EPI-A.ST",
        "ESSITY-B.ST", "EVO.ST", "HM-B.ST", "INVE-B.ST", "KINV-B.ST",
        "NDA-SE.ST", "SEB-A.ST", "SHB-A.ST", "SKF-B.ST", "SWED-A.ST",
        "TELIA.ST", "EQNR.OL", "DNB.OL", "TEL.OL", "MOWI.OL", "ORK.OL",
        "YAR.OL", "AKRBP.OL", "NHY.OL", "SALM.OL",
        # Spain / Italy
        "SAN.MC", "IBE.MC", "ITX.MC", "TEF.MC", "BBVA.MC", "AENA.MC",
        "ACS.MC", "AMS.MC", "CABK.MC", "CLNX.MC", "COL.MC", "ELE.MC",
        "FER.MC", "GRF.MC", "IAG.MC", "MAP.MC", "MTS.MC", "NTGY.MC",
        "REE.MC", "REP.MC", "ENI.MI", "ENEL.MI", "ISP.MI", "UCG.MI",
        "STM.MI", "G.MI", "RACE.MI", "TIT.MI", "ATL.MI", "CPR.MI",
        "FBK.MI", "LDO.MI", "MB.MI", "PRY.MI", "PST.MI", "SRG.MI",
        "TRN.MI", "UNI.MI",
        # Finland / Belgium / Austria / Portugal
        "NOKIA.HE", "NESTE.HE", "KNEBV.HE", "FORTUM.HE", "UPM.HE",
        "ABI.BR", "KBC.BR", "UCB.BR", "SOLB.BR", "UMI.BR", "GLPG.BR",
        "OMV.VI", "EBS.VI", "VER.VI", "EDP.LS", "GALP.LS", "JMT.LS",
        "EDPR.LS",
    ]
    log.info(f"Europa (lista curada): {len(european_blue_chips)} tickers")
    return european_blue_chips


def build_universe(scope: str = "all") -> list[str]:
    """Constrói o universo de tickers sem duplicados."""
    tickers = set()

    if scope in ("all", "us"):
        tickers.update(get_sp500_tickers())
        tickers.update(get_nasdaq100_tickers())
        extras_us = get_russell2000_tickers()
        if extras_us:
            tickers.update(extras_us)

    if scope in ("all", "europa"):
        tickers.update(get_stoxx600_tickers())

    tickers = {t.strip() for t in tickers if t and isinstance(t, str)}
    log.info(f"Universo total: {len(tickers)} tickers únicos")
    return sorted(tickers)


# ---------------------------------------------------------------------------
# 2. Fetch de dados fundamentais via yfinance (stage 1 — barato, em massa)
# ---------------------------------------------------------------------------

def fetch_ticker_data(ticker: str) -> Optional[dict]:
    """Busca dados fundamentais de um ticker via yfinance."""
    try:
        time.sleep(REQUEST_DELAY)
        t = yf.Ticker(ticker)
        info = t.info

        if not info or info.get("quoteType") in ("ETF", "MUTUALFUND", "INDEX"):
            return None

        market_cap = info.get("marketCap")
        if not market_cap or market_cap < MIN_MARKET_CAP:
            return None

        avg_volume = info.get("averageVolume") or info.get("averageDailyVolume10Day", 0)
        if avg_volume < MIN_AVG_VOLUME:
            return None

        sector = info.get("sector", "")
        if sector in EXCLUDED_SECTORS:
            return None

        data = {
            "ticker": ticker,
            "nome": info.get("shortName") or info.get("longName", ""),
            "exchange": info.get("exchange", ""),
            "sector": sector,
            "industry": info.get("industry", ""),
            "country": info.get("country", ""),
            "market_cap": market_cap,
            "shares_outstanding": info.get("sharesOutstanding"),
            # Crescimento
            "revenue_growth": info.get("revenueGrowth"),
            "earnings_growth": info.get("earningsGrowth"),
            # Margens
            "gross_margin": info.get("grossMargins"),
            "operating_margin": info.get("operatingMargins"),
            "profit_margin": info.get("profitMargins"),
            # Rentabilidade
            "roe": info.get("returnOnEquity"),
            "roa": info.get("returnOnAssets"),
            # Valuation
            "forward_pe": info.get("forwardPE"),
            "trailing_pe": info.get("trailingPE"),
            "ev_ebitda": info.get("enterpriseToEbitda"),
            "ps_ratio": info.get("priceToSalesTrailing12Months"),
            "pb_ratio": info.get("priceToBook"),
            # FCF
            "free_cashflow": info.get("freeCashflow"),
            "operating_cashflow": info.get("operatingCashflow"),
            "revenue": info.get("totalRevenue"),
            "net_income": info.get("netIncomeToCommon"),
            # Saúde financeira
            "debt_equity": info.get("debtToEquity"),
            "current_ratio": info.get("currentRatio"),
            "total_cash": info.get("totalCash"),
            "total_debt": info.get("totalDebt"),
            # Preço
            "price": info.get("currentPrice") or info.get("previousClose"),
            "fifty_two_week_low": info.get("fiftyTwoWeekLow"),
            "fifty_two_week_high": info.get("fiftyTwoWeekHigh"),
            "beta": info.get("beta"),
        }

        if data["free_cashflow"] and data["revenue"] and data["revenue"] > 0:
            data["fcf_margin"] = data["free_cashflow"] / data["revenue"]
        else:
            data["fcf_margin"] = None

        if data["free_cashflow"] and data["market_cap"] and data["market_cap"] > 0:
            data["fcf_yield"] = data["free_cashflow"] / data["market_cap"]
        else:
            data["fcf_yield"] = None

        return data

    except Exception as e:
        log.debug(f"Erro ao buscar {ticker}: {e}")
        return None


def fetch_all_data(tickers: list[str], workers: int = MAX_WORKERS) -> list[dict]:
    """Busca dados de todos os tickers em paralelo (stage 1)."""
    results = []
    total = len(tickers)
    completed = 0
    failed = 0

    log.info(f"[Stage 1] A buscar dados fundamentais de {total} tickers ({workers} threads)...")

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(fetch_ticker_data, t): t for t in tickers}

        for future in as_completed(futures):
            completed += 1
            ticker = futures[future]
            try:
                data = future.result()
                if data:
                    results.append(data)
                else:
                    failed += 1
            except Exception:
                failed += 1

            if completed % 100 == 0:
                log.info(
                    f"Progresso: {completed}/{total} "
                    f"({len(results)} válidos, {failed} excluídos)"
                )

    log.info(
        f"[Stage 1] Completo: {len(results)} tickers válidos de {total} "
        f"({failed} excluídos no pré-filtro)"
    )
    return results


# ---------------------------------------------------------------------------
# 3. Classificação de maturidade
# ---------------------------------------------------------------------------

def classify_phase(row: dict) -> str:
    """Classifica o ticker por fase de maturidade."""
    net_income = row.get("net_income")
    revenue_growth = row.get("revenue_growth")

    if net_income is not None and net_income < 0:
        return "pre_lucro"

    if revenue_growth is not None and revenue_growth > 0.15:
        return "crescimento"

    return "madura"


# ---------------------------------------------------------------------------
# 4. Scoring
# ---------------------------------------------------------------------------

def normalize_score(value: Optional[float], low: float, high: float) -> float:
    """Normaliza um valor para 0-100. Valores fora do range são clipped."""
    if value is None:
        return 0
    clipped = max(low, min(high, value))
    return ((clipped - low) / (high - low)) * 100 if high != low else 50


def _momentum_score(row: dict) -> float:
    """Posição no range de 52 semanas — preferimos meio do range (0.3-0.7),
    penalizamos extremos (sobrecomprado ou em queda livre)."""
    price = row.get("price")
    low52 = row.get("fifty_two_week_low")
    high52 = row.get("fifty_two_week_high")
    if price and low52 and high52 and high52 > low52:
        position = (price - low52) / (high52 - low52)
        momentum = 100 - abs(position - 0.5) * 200
        return max(0, momentum)
    return 0


def score_pre_lucro(row: dict) -> float:
    scores = {}
    scores["revenue_growth"] = normalize_score(row.get("revenue_growth"), 0.10, 0.80) * 0.35
    scores["gross_margin"] = normalize_score(row.get("gross_margin"), 0.30, 0.80) * 0.20

    op_margin = row.get("operating_margin")
    if op_margin is not None:
        scores["op_margin_trend"] = normalize_score(op_margin, -0.50, 0.0) * 0.15
    else:
        scores["op_margin_trend"] = 0

    scores["liquidity"] = normalize_score(row.get("current_ratio"), 0.5, 5.0) * 0.15
    scores["momentum"] = _momentum_score(row) * 0.15

    return sum(scores.values())


def score_crescimento(row: dict) -> float:
    scores = {}
    scores["revenue_growth"] = normalize_score(row.get("revenue_growth"), 0.10, 0.60) * 0.22
    scores["gross_margin"] = normalize_score(row.get("gross_margin"), 0.30, 0.75) * 0.13
    scores["fcf_margin"] = normalize_score(row.get("fcf_margin"), 0.0, 0.30) * 0.13
    scores["roe"] = normalize_score(row.get("roe"), 0.05, 0.40) * 0.13
    scores["roic"] = normalize_score(row.get("roic"), 0.05, 0.30) * 0.10
    scores["acceleration"] = normalize_score(row.get("earnings_growth"), 0.0, 0.50) * 0.09
    scores["momentum"] = _momentum_score(row) * 0.08

    fwd_pe = row.get("forward_pe")
    if fwd_pe and fwd_pe > 0:
        scores["valuation"] = normalize_score(1 / fwd_pe, 1 / 60, 1 / 10) * 0.07
    else:
        scores["valuation"] = 0

    de = row.get("debt_equity")
    if de is not None and de >= 0:
        scores["health"] = normalize_score(1 / (1 + de / 100), 0.3, 1.0) * 0.05
    else:
        scores["health"] = 2.5

    return sum(scores.values())


def score_madura(row: dict) -> float:
    scores = {}
    scores["roe"] = normalize_score(row.get("roe"), 0.08, 0.35) * 0.20
    scores["roic"] = normalize_score(row.get("roic"), 0.06, 0.25) * 0.10
    scores["fcf_margin"] = normalize_score(row.get("fcf_margin"), 0.05, 0.30) * 0.18
    scores["revenue_growth"] = normalize_score(row.get("revenue_growth"), 0.03, 0.20) * 0.14
    scores["fcf_yield"] = normalize_score(row.get("fcf_yield"), 0.02, 0.10) * 0.13
    scores["momentum"] = _momentum_score(row) * 0.05

    de = row.get("debt_equity")
    if de is not None and de >= 0:
        scores["health"] = normalize_score(1 / (1 + de / 100), 0.4, 1.0) * 0.10
    else:
        scores["health"] = 5

    fwd_pe = row.get("forward_pe")
    if fwd_pe and fwd_pe > 0:
        scores["valuation"] = normalize_score(1 / fwd_pe, 1 / 30, 1 / 8) * 0.08
    else:
        scores["valuation"] = 0

    pm = row.get("profit_margin")
    if pm and pm > 0.05:
        scores["consistency"] = 2.0
    elif pm and pm > 0:
        scores["consistency"] = 1.0
    else:
        scores["consistency"] = 0

    return sum(scores.values())


def compute_roic(ticker_obj: yf.Ticker, row: dict) -> Optional[float]:
    """ROIC = NOPAT / Capital Investido médio.
    NOPAT ≈ EBIT * (1 - taxa de imposto efetiva).
    Capital investido ≈ Dívida total + Capital próprio - Caixa.
    Best-effort: devolve None se faltarem dados essenciais."""
    try:
        fin = ticker_obj.financials
        bs = ticker_obj.balance_sheet
        if fin is None or fin.empty or bs is None or bs.empty:
            return None

        ebit = None
        for key in ("EBIT", "Operating Income"):
            if key in fin.index:
                ebit = fin.loc[key].iloc[0]
                break
        if ebit is None:
            return None

        tax_rate = 0.21  # aproximação (tax rate corporativo EUA); refinável
        pretax = None
        tax_exp = None
        for key in ("Pretax Income",):
            if key in fin.index:
                pretax = fin.loc[key].iloc[0]
        for key in ("Tax Provision",):
            if key in fin.index:
                tax_exp = fin.loc[key].iloc[0]
        if pretax and tax_exp is not None and pretax != 0:
            implied_rate = tax_exp / pretax
            if 0 <= implied_rate <= 0.5:
                tax_rate = implied_rate

        nopat = ebit * (1 - tax_rate)

        total_debt = row.get("total_debt") or 0
        total_cash = row.get("total_cash") or 0
        equity = None
        for key in ("Stockholders Equity", "Common Stock Equity"):
            if key in bs.index:
                equity = bs.loc[key].iloc[0]
                break
        if equity is None:
            return None

        invested_capital = total_debt + equity - total_cash
        if invested_capital <= 0:
            return None

        return float(nopat / invested_capital)
    except Exception:
        return None


def calculate_scores(data: list[dict]) -> list[dict]:
    """Calcula fase e score para cada ticker (stage 1)."""
    score_fns = {
        "pre_lucro": score_pre_lucro,
        "crescimento": score_crescimento,
        "madura": score_madura,
    }

    for row in data:
        fase = classify_phase(row)
        row["fase"] = fase
        row["roic"] = None  # calculado em stage 2 só para quem passa thresholds
        row["score"] = round(score_fns[fase](row), 1)

    return data


# ---------------------------------------------------------------------------
# 5. Filtragem por thresholds (stage 1 → stage 2)
# ---------------------------------------------------------------------------

def apply_thresholds(data: list[dict]) -> list[dict]:
    passed = []

    for row in data:
        fase = row["fase"]
        th = THRESHOLDS[fase]

        if row["score"] < th["min_score"]:
            continue

        rg = row.get("revenue_growth")
        if rg is not None and rg < th["revenue_growth"]:
            continue

        gm = row.get("gross_margin")
        if gm is not None and gm < th["gross_margin"]:
            continue

        de = row.get("debt_equity")
        if de is not None and de / 100 > th["max_debt_equity"]:
            continue

        passed.append(row)

    log.info(f"Após thresholds: {len(passed)} tickers passaram (de {len(data)})")
    return passed


# ---------------------------------------------------------------------------
# 6. Stage 2/3 — sinais de oportunidade (só para quem passou thresholds)
# ---------------------------------------------------------------------------

def _historical_ps_series(ticker_obj: yf.Ticker, current_revenue: Optional[float]) -> Optional[list[float]]:
    """Aproxima o P/S histórico trimestral: market cap em cada fim de
    trimestre (preço nessa data × ações atuais) / receita TTM reportada
    nesse trimestre. É uma aproximação (ações assumidas constantes), mas
    suficiente para detetar se o ticker está hoje barato vs. a sua própria
    história recente."""
    try:
        qf = ticker_obj.quarterly_financials
        if qf is None or qf.empty:
            return None
        rev_row = None
        for key in ("Total Revenue",):
            if key in qf.index:
                rev_row = qf.loc[key]
                break
        if rev_row is None:
            return None

        shares = ticker_obj.info.get("sharesOutstanding")
        if not shares:
            return None

        hist = ticker_obj.history(period="3y", interval="1mo")
        if hist.empty:
            return None

        ps_values = []
        quarters = rev_row.index[:8]  # até 8 trimestres (2 anos)
        for i, qdate in enumerate(quarters):
            window = rev_row.iloc[i:i + 4]
            if len(window) < 4:
                continue
            ttm_rev = window.sum()
            if not ttm_rev or ttm_rev <= 0:
                continue
            try:
                idx = hist.index.get_indexer([qdate], method="nearest")[0]
                price_then = hist["Close"].iloc[idx]
            except Exception:
                continue
            mcap_then = price_then * shares
            ps_values.append(mcap_then / ttm_rev)

        return ps_values if len(ps_values) >= 2 else None
    except Exception:
        return None


def _implied_growth_dcf_reverso(row: dict) -> Optional[float]:
    """DCF reverso simplificado: resolve a taxa de crescimento g que faz o
    valor presente do FCF (crescendo a g por DCF_ANOS, depois crescimento
    terminal) igualar o market cap atual. Mesma convenção usada no resto da
    app (DCF Reverso)."""
    fcf = row.get("free_cashflow")
    mcap = row.get("market_cap")
    if not fcf or fcf <= 0 or not mcap or mcap <= 0:
        return None

    def valor_presente(g):
        fluxo = fcf
        vp = 0.0
        for ano in range(1, DCF_ANOS + 1):
            fluxo = fluxo * (1 + g)
            vp += fluxo / ((1 + DCF_TAXA_DESCONTO) ** ano)
        terminal = (fluxo * (1 + DCF_CRESCIMENTO_TERMINAL)) / (DCF_TAXA_DESCONTO - DCF_CRESCIMENTO_TERMINAL)
        vp += terminal / ((1 + DCF_TAXA_DESCONTO) ** DCF_ANOS)
        return vp

    lo, hi = -0.30, 0.60
    for _ in range(40):
        mid = (lo + hi) / 2
        if valor_presente(mid) < mcap:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _diluicao_anual(ticker_obj: yf.Ticker) -> Optional[float]:
    """Variação de ações em circulação no último ano (positivo = diluição)."""
    try:
        shares_hist = ticker_obj.get_shares_full(
            start=(datetime.today() - timedelta(days=380)).strftime("%Y-%m-%d")
        )
        if shares_hist is None or len(shares_hist) < 2:
            return None
        inicio = shares_hist.iloc[0]
        fim = shares_hist.iloc[-1]
        if inicio <= 0:
            return None
        return float((fim - inicio) / inicio)
    except Exception:
        return None


def _owner_fcf_yield(ticker_obj: yf.Ticker, row: dict) -> Optional[float]:
    """Owner FCF yield ≈ (CFO - capex - SBC) / market cap.
    Fallback para FCF/market cap simples se não encontrar SBC."""
    try:
        cf = ticker_obj.cashflow
        if cf is None or cf.empty:
            return row.get("fcf_yield")

        sbc = None
        for key in ("Stock Based Compensation", "Stock-based compensation"):
            if key in cf.index:
                sbc = cf.loc[key].iloc[0]
                break

        cfo = row.get("operating_cashflow")
        fcf = row.get("free_cashflow")
        mcap = row.get("market_cap")
        if not mcap or mcap <= 0:
            return None

        if cfo is not None and fcf is not None and sbc:
            capex = cfo - fcf
            owner_fcf = cfo - abs(capex) - abs(sbc)
            return float(owner_fcf / mcap)

        return row.get("fcf_yield")
    except Exception:
        return row.get("fcf_yield")


def compute_deep_signals(row: dict) -> dict:
    """Stage 2/3: só corre para quem já passou os thresholds — busca dados
    adicionais (histórico de preço/receita, ações em circulação, cashflow)
    e calcula os sinais de oportunidade."""
    ticker = row["ticker"]
    try:
        t = yf.Ticker(ticker)

        row["roic"] = compute_roic(t, row)

        price = row.get("price")
        high52 = row.get("fifty_two_week_high")
        row["drawdown_52w"] = (
            (price - high52) / high52 if price and high52 and high52 > 0 else None
        )

        ps_hist = _historical_ps_series(t, row.get("revenue"))
        ps_atual = row.get("ps_ratio")
        if ps_hist and ps_atual:
            mediana_hist = float(np.median(ps_hist))
            row["ps_vs_hist"] = (ps_atual - mediana_hist) / mediana_hist if mediana_hist > 0 else None
        else:
            row["ps_vs_hist"] = None

        row["implied_growth"] = _implied_growth_dcf_reverso(row)
        row["diluicao_anual"] = _diluicao_anual(t)
        row["owner_fcf_yield"] = _owner_fcf_yield(t, row)

    except Exception as e:
        log.debug(f"Erro em deep signals para {ticker}: {e}")

    return row


def generate_sinais_e_flags(row: dict) -> dict:
    """Gera a lista de sinais de oportunidade e red flags a partir dos
    dados stage 1+2/3. candidato = tem ≥1 sinal e 0 red flags."""
    sinais = []
    flags = []
    fase = row["fase"]
    th = THRESHOLDS[fase]

    dd = row.get("drawdown_52w")
    if dd is not None and dd <= -0.30 and row["score"] >= th["min_score"] + 10:
        sinais.append({
            "codigo": "drawdown_qualidade",
            "texto": f"A {abs(dd)*100:.0f}% do máximo de 52 semanas, com qualidade acima da média da fase (score {row['score']:.0f}).",
        })

    ps_vs_hist = row.get("ps_vs_hist")
    if ps_vs_hist is not None and ps_vs_hist <= -0.25:
        sinais.append({
            "codigo": "ps_barato_vs_historico",
            "texto": f"P/S {abs(ps_vs_hist)*100:.0f}% abaixo da sua própria média histórica (3 anos).",
        })

    implied = row.get("implied_growth")
    real_growth = row.get("revenue_growth")
    if implied is not None and real_growth is not None and (real_growth - implied) >= 0.08:
        sinais.append({
            "codigo": "crescimento_subestimado",
            "texto": f"O preço implica crescimento de {implied*100:.0f}%/ano, mas a empresa cresce {real_growth*100:.0f}%/ano.",
        })

    owner_yield = row.get("owner_fcf_yield")
    if owner_yield is not None and owner_yield >= 0.06 and fase != "pre_lucro":
        sinais.append({
            "codigo": "owner_fcf_yield_alto",
            "texto": f"Owner FCF yield de {owner_yield*100:.1f}%, acima do que o mercado em geral oferece.",
        })

    dil = row.get("diluicao_anual")
    if dil is not None and dil > 0.08:
        flags.append({
            "codigo": "diluicao_elevada",
            "texto": f"Diluição de {dil*100:.1f}% no último ano — acionistas a perder participação.",
        })

    if fase != "pre_lucro":
        fcf_margin = row.get("fcf_margin")
        if fcf_margin is not None and fcf_margin < -0.30:
            flags.append({
                "codigo": "fcf_muito_negativo",
                "texto": "Margem de FCF muito negativa para uma empresa já fora da fase pré-lucro.",
            })
        rg = row.get("revenue_growth")
        if rg is not None and rg < 0:
            flags.append({
                "codigo": "receita_em_contracao",
                "texto": f"Receita em contração ({rg*100:.1f}% YoY).",
            })

    cr = row.get("current_ratio")
    if cr is not None and cr < 1.0 and fase != "madura":
        flags.append({
            "codigo": "liquidez_apertada",
            "texto": f"Current ratio de {cr:.2f} — liquidez de curto prazo apertada.",
        })

    row["sinais"] = sinais
    row["red_flags"] = flags
    row["n_sinais"] = len(sinais)
    row["candidato"] = len(sinais) > 0 and len(flags) == 0

    return row


# ---------------------------------------------------------------------------
# 7. Explicação em linguagem simples (só para candidatos finais, via Anthropic)
# ---------------------------------------------------------------------------

def gerar_explicacao(row: dict) -> Optional[str]:
    if not ANTHROPIC_API_KEY:
        return None
    try:
        import requests as req
        sinais_txt = "; ".join(s["texto"] for s in row.get("sinais", []))
        prompt = (
            f"Ticker {row['ticker']} ({row.get('nome','')}), setor {row.get('sector','')}, "
            f"fase {row['fase']}, score {row['score']:.0f}/100.\n"
            f"Sinais de oportunidade detetados: {sinais_txt}\n\n"
            "Escreve UMA frase curta (máx. 30 palavras), em português europeu, "
            "em linguagem simples (sem jargão técnico), a explicar porque este "
            "ticker pode valer a pena estudar. Não dês conselho de compra. "
            "Responde só com a frase, sem aspas."
        )
        resp = req.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": ANTHROPIC_API_KEY,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            json={
                "model": ANTHROPIC_MODEL,
                "max_tokens": 150,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=20,
        )
        if resp.status_code != 200:
            log.warning(f"Anthropic API erro {resp.status_code} para {row['ticker']}")
            return None
        data = resp.json()
        texto = "".join(b.get("text", "") for b in data.get("content", []))
        return texto.strip() or None
    except Exception as e:
        log.debug(f"Erro a gerar explicação para {row['ticker']}: {e}")
        return None


# ---------------------------------------------------------------------------
# 8. Notificação por email (Resend) — só quando há candidatos novos
# ---------------------------------------------------------------------------

def enviar_email_candidatos(novos_candidatos: list[dict], scan_date: date):
    if not RESEND_API_KEY:
        log.info("RESEND_API_KEY não definida — a saltar notificação por email")
        return
    if not ALERT_EMAIL:
        log.info("ALERT_EMAIL não definida — a saltar notificação por email")
        return
    if not novos_candidatos:
        return
    try:
        import requests as req

        linhas = ""
        for r in sorted(novos_candidatos, key=lambda x: x["score"], reverse=True)[:20]:
            linhas += f"""
            <tr>
              <td style="padding:8px 12px;border-bottom:1px solid #eee;font-weight:700">{r['ticker']}</td>
              <td style="padding:8px 12px;border-bottom:1px solid #eee">{r.get('nome','')[:30]}</td>
              <td style="padding:8px 12px;border-bottom:1px solid #eee">{r['score']:.0f}</td>
              <td style="padding:8px 12px;border-bottom:1px solid #eee;font-size:12px;color:#555">{r.get('explicacao') or '; '.join(s['texto'] for s in r.get('sinais', []))}</td>
            </tr>"""

        html = f"""
<!DOCTYPE html>
<html><head><meta charset="utf-8"></head>
<body style="font-family:sans-serif;background:#f8fafc;margin:0;padding:20px">
  <div style="max-width:640px;margin:0 auto;background:#fff;border-radius:12px;overflow:hidden;border:1px solid #e5e7eb">
    <div style="background:#78350f;padding:20px 24px">
      <div style="font-size:20px;font-weight:700;color:#fff">⭐ Novos candidatos no Screener SteVestor</div>
      <div style="font-size:13px;color:rgba(255,255,255,0.85);margin-top:4px">Scan de {scan_date.isoformat()} · {len(novos_candidatos)} candidato(s) novo(s)</div>
    </div>
    <div style="padding:16px 24px">
      <table style="width:100%;border-collapse:collapse;font-size:13px">
        <thead>
          <tr style="text-align:left;color:#888;font-size:11px;text-transform:uppercase">
            <th style="padding:8px 12px">Ticker</th><th style="padding:8px 12px">Nome</th>
            <th style="padding:8px 12px">Score</th><th style="padding:8px 12px">Porquê</th>
          </tr>
        </thead>
        <tbody>{linhas}</tbody>
      </table>
    </div>
    <div style="padding:12px 24px;border-top:1px solid #f0f0f0;font-size:11px;color:#bbb;text-align:center">
      SteVestor · Lista do que estudar, não do que comprar
    </div>
  </div>
</body></html>"""

        resp = req.post(
            "https://api.resend.com/emails",
            headers={"Authorization": f"Bearer {RESEND_API_KEY}", "Content-Type": "application/json"},
            json={
                "from": FROM_EMAIL,
                "to": ALERT_EMAIL,
                "subject": f"⭐ {len(novos_candidatos)} candidato(s) novo(s) no Screener SteVestor",
                "html": html,
            },
            timeout=15,
        )
        if resp.status_code not in (200, 201):
            log.error(f"Erro Resend: {resp.status_code} — {resp.text[:200]}")
        else:
            log.info(f"Email de candidatos novos enviado ({len(novos_candidatos)} tickers)")
    except Exception as e:
        log.error(f"Erro ao enviar email de candidatos: {e}")


# ---------------------------------------------------------------------------
# 9. Gravação no Supabase
# ---------------------------------------------------------------------------

def save_to_supabase(results: list[dict], scan_date: date):
    if not SUPABASE_URL or not SUPABASE_KEY:
        log.warning("SUPABASE_URL/SUPABASE_KEY não configurados. A saltar gravação.")
        return False

    import requests as req

    headers = {
        "apikey": SUPABASE_KEY,
        "Authorization": f"Bearer {SUPABASE_KEY}",
        "Content-Type": "application/json",
        "Prefer": "resolution=merge-duplicates",
    }

    url = f"{SUPABASE_URL}/rest/v1/screener_results"

    rows = []
    for r in results:
        rows.append({
            "ticker": r["ticker"],
            "nome": r.get("nome", "")[:200],
            "exchange": r.get("exchange", ""),
            "sector": r.get("sector", ""),
            "industry": r.get("industry", ""),
            "country": r.get("country", ""),
            "market_cap": r.get("market_cap"),
            "fase": r["fase"],
            "score": r["score"],
            "revenue_growth": _round_pct(r.get("revenue_growth")),
            "gross_margin": _round_pct(r.get("gross_margin")),
            "operating_margin": _round_pct(r.get("operating_margin")),
            "fcf_margin": _round_pct(r.get("fcf_margin")),
            "roic": _round_pct(r.get("roic")),
            "roe": _round_pct(r.get("roe")),
            "debt_equity": _round_val(r.get("debt_equity")),
            "forward_pe": _round_val(r.get("forward_pe")),
            "ev_ebitda": _round_val(r.get("ev_ebitda")),
            "ps_ratio": _round_val(r.get("ps_ratio")),
            "fcf_yield": _round_pct(r.get("fcf_yield")),
            "current_ratio": _round_val(r.get("current_ratio")),
            "drawdown_52w": _round_pct(r.get("drawdown_52w")),
            "ps_vs_hist": _round_pct(r.get("ps_vs_hist")),
            "implied_growth": _round_pct(r.get("implied_growth")),
            "owner_fcf_yield": _round_pct(r.get("owner_fcf_yield")),
            "diluicao_anual": _round_pct(r.get("diluicao_anual")),
            "sinais": r.get("sinais", []),
            "red_flags": r.get("red_flags", []),
            "n_sinais": r.get("n_sinais", 0),
            "candidato": bool(r.get("candidato", False)),
            "explicacao": r.get("explicacao"),
            "descartado": False,
            "scan_date": str(scan_date),
            "raw_data": json.dumps({
                k: v for k, v in r.items()
                if k not in ("ticker", "nome", "fase", "score", "sinais", "red_flags")
            }, default=str),
        })

    batch_size = 50
    total_inserted = 0
    for i in range(0, len(rows), batch_size):
        batch = rows[i : i + batch_size]
        resp = req.post(url, headers=headers, json=batch)
        if resp.status_code in (200, 201):
            total_inserted += len(batch)
        else:
            log.error(f"Erro Supabase batch {i}: {resp.status_code} — {resp.text[:200]}")

    log.info(f"Gravados {total_inserted}/{len(rows)} resultados no Supabase")
    return True


def _round_pct(val: Optional[float]) -> Optional[float]:
    if val is None:
        return None
    return round(val * 100, 2)


def _round_val(val: Optional[float]) -> Optional[float]:
    if val is None:
        return None
    return round(val, 2)


# ---------------------------------------------------------------------------
# 10. Exportação CSV (dry-run)
# ---------------------------------------------------------------------------

def export_csv(results: list[dict], filename: str = "screener_results.csv"):
    if not results:
        log.warning("Sem resultados para exportar")
        return

    df = pd.DataFrame(results)

    cols_order = [
        "ticker", "nome", "fase", "score", "candidato", "n_sinais", "sector",
        "industry", "country", "market_cap", "revenue_growth", "gross_margin",
        "operating_margin", "fcf_margin", "roic", "roe", "forward_pe",
        "ev_ebitda", "ps_ratio", "fcf_yield", "debt_equity", "current_ratio",
        "drawdown_52w", "ps_vs_hist", "implied_growth", "owner_fcf_yield",
        "diluicao_anual", "explicacao",
    ]
    cols = [c for c in cols_order if c in df.columns]
    df = df[cols].sort_values("score", ascending=False)

    pct_cols = ["revenue_growth", "gross_margin", "operating_margin",
                "fcf_margin", "roic", "roe", "fcf_yield", "drawdown_52w",
                "ps_vs_hist", "implied_growth", "owner_fcf_yield", "diluicao_anual"]
    for col in pct_cols:
        if col in df.columns:
            df[col] = df[col].apply(
                lambda x: f"{x*100:.1f}%" if pd.notna(x) else ""
            )

    df.to_csv(filename, index=False)
    log.info(f"Exportado para {filename} ({len(df)} linhas)")
    return filename


# ---------------------------------------------------------------------------
# 11. Resumo
# ---------------------------------------------------------------------------

def print_summary(results: list[dict]):
    if not results:
        print("\n❌ Nenhum ticker passou os filtros.")
        return

    df = pd.DataFrame(results)

    print("\n" + "=" * 70)
    print(f"  SCREENER STEVESTOR — {date.today().isoformat()}")
    print(f"  {len(results)} tickers encontrados · {df['candidato'].sum() if 'candidato' in df else 0} candidatos")
    print("=" * 70)

    for fase in ["pre_lucro", "crescimento", "madura"]:
        subset = df[df["fase"] == fase].sort_values("score", ascending=False)
        if subset.empty:
            continue

        fase_label = {"pre_lucro": "PRÉ-LUCRO", "crescimento": "CRESCIMENTO", "madura": "MADURA"}[fase]

        print(f"\n{'─' * 70}")
        print(f"  {fase_label} ({len(subset)} tickers)")
        print(f"{'─' * 70}")

        top = subset.head(15)
        for _, row in top.iterrows():
            rg = f"{row['revenue_growth']*100:.0f}%" if pd.notna(row.get("revenue_growth")) else "n/a"
            gm = f"{row['gross_margin']*100:.0f}%" if pd.notna(row.get("gross_margin")) else "n/a"
            score = f"{row['score']:.0f}"
            cand = "⭐" if row.get("candidato") else "  "
            print(
                f"  {cand} {row['ticker']:>8s}  Score: {score:>3s}  "
                f"Rev Growth: {rg:>5s}  Gross Margin: {gm:>5s}  "
                f"| {row.get('nome', '')[:30]}"
            )

    print(f"\n{'=' * 70}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="SteVestor Screener v2")
    parser.add_argument("--universo", choices=["all", "us", "europa"], default="all")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--tickers", type=str, default="")
    parser.add_argument("--min-score", type=float, default=None)
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    parser.add_argument("--no-explicacao", action="store_true", help="Salta a chamada à Anthropic API")
    parser.add_argument("--no-email", action="store_true", help="Não envia email de notificação")
    args = parser.parse_args()

    workers = args.workers
    start_time = time.time()

    if args.tickers:
        tickers = [t.strip().upper() for t in args.tickers.split(",")]
        log.info(f"Modo teste: {len(tickers)} tickers")
    else:
        tickers = build_universe(args.universo)

    if not tickers:
        log.error("Nenhum ticker no universo. A abortar.")
        sys.exit(1)

    data = fetch_all_data(tickers, workers=workers)
    if not data:
        log.error("Nenhum dado válido. A abortar.")
        sys.exit(1)

    data = calculate_scores(data)

    if args.min_score is not None:
        for fase in THRESHOLDS:
            THRESHOLDS[fase]["min_score"] = args.min_score

    results = apply_thresholds(data)

    log.info(f"[Stage 2/3] A calcular sinais de oportunidade para {len(results)} tickers...")
    with ThreadPoolExecutor(max_workers=min(workers, 6)) as executor:
        results = list(executor.map(compute_deep_signals, results))

    results = [generate_sinais_e_flags(r) for r in results]

    candidatos = [r for r in results if r.get("candidato")]
    if not args.no_explicacao and candidatos:
        log.info(f"A gerar explicações para {len(candidatos)} candidatos...")
        for r in candidatos:
            r["explicacao"] = gerar_explicacao(r)
            time.sleep(0.5)

    results.sort(key=lambda x: x["score"], reverse=True)

    print_summary(results)

    today = date.today()

    if args.dry_run:
        filename = export_csv(results)
        if filename:
            print(f"\n📄 Resultados exportados para: {filename}")
    else:
        saved = save_to_supabase(results, today)
        if saved:
            print(f"\n✅ Resultados gravados no Supabase ({len(results)} tickers, {len(candidatos)} candidatos)")
            if not args.no_email:
                enviar_email_candidatos(candidatos, today)
        else:
            filename = export_csv(results)
            print(f"\n⚠️  Supabase indisponível. Exportado para: {filename}")

    elapsed = time.time() - start_time
    log.info(f"Tempo total: {elapsed/60:.1f} minutos")


if __name__ == "__main__":
    main()
