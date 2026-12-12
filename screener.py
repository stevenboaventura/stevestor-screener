#!/usr/bin/env python3
"""
SteVestor Screener v3 — Descoberta de tickers (fusão do motor de scoring +
sinais de oportunidade)

Pipeline em 3 fases:
  Stage 1 — Quick scan (.info) em todo o universo → pré-filtro básico
  Stage 2 — Deep analysis (financial statements) → tendências, SBC, ROIC,
            earnings quality, Rule of 40 (corre só para quem passou o
            pré-filtro de market cap/volume/setor do stage 1)
  Stage 3 — Scoring por percentil dentro de cada fase de maturidade, depois
            sinais de oportunidade (drawdown vs. qualidade, P/S vs. histórico
            próprio, crescimento implícito via DCF reverso, owner FCF yield,
            diluição) e red flags. candidato = ≥1 sinal e 0 red flags.

Nunca apaga scans antigos — cada ticker que já foi candidato fica
rastreável para sempre via a view screener_candidatos_historico
(ver supabase/screener_schema_v2.sql), mesmo que saia e volte a entrar.

Uso:
  python screener.py                          # Scan completo US + Europa
  python screener.py --universo us            # Só US
  python screener.py --universo europa        # Só Europa
  python screener.py --dry-run                # Não grava no Supabase, exporta CSV
  python screener.py --tickers AAPL,RKLB,NVO  # Testar tickers específicos
  python screener.py --skip-deep              # Salta stage 2 (mais rápido, scoring menos rico)
  python screener.py --no-explicacao          # Salta a chamada à Anthropic API
  python screener.py --no-email               # Não envia email de notificação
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

# ═══════════════════════════════════════════════════════════════════════
# CONFIGURAÇÃO
# ═══════════════════════════════════════════════════════════════════════

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("screener")

# Supabase — ler das env vars (Railway injeta estas)
SUPABASE_URL = os.environ.get("SUPABASE_URL", "")
SUPABASE_KEY = (
    os.environ.get("SUPABASE_SERVICE_KEY", "")
    or os.environ.get("SUPABASE_KEY", "")
)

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

# ── Pré-filtros globais ──
MIN_MARKET_CAP = 300_000_000   # $300M
MIN_AVG_VOLUME = 100_000
EXCLUDED_SECTORS = {"Financial Services"}

# ── Thresholds mínimos por fase (calibrados para o scoring por percentil) ──
THRESHOLDS = {
    "pre_lucro": {
        "revenue_growth": 0.15,
        "gross_margin": 0.30,
        "min_score": 45,
        "max_debt_equity": 4.0,
    },
    "crescimento": {
        "revenue_growth": 0.08,
        "gross_margin": 0.25,
        "min_score": 40,
        "max_debt_equity": 2.5,
    },
    "madura": {
        "revenue_growth": 0.02,
        "gross_margin": 0.20,
        "min_score": 38,
        "max_debt_equity": 2.0,
    },
}

# ── Pesos do scoring por fase (inclui ROIC em crescimento/madura — não em
#    pré-lucro, onde o ROIC raramente é significativo) ──
WEIGHTS = {
    "pre_lucro": {
        "revenue_growth":     0.20,
        "rev_acceleration":   0.10,
        "gross_margin":       0.15,
        "gross_margin_trend": 0.05,
        "op_margin_trend":    0.10,
        "liquidity":          0.10,
        "momentum":           0.10,
        "rule_of_40":         0.05,
        "sbc_penalty":        0.05,
        "earnings_quality":   0.05,
        "rev_cagr_3y":        0.05,
    },
    "crescimento": {
        "revenue_growth":     0.15,
        "rev_acceleration":   0.08,
        "rev_cagr_3y":        0.07,
        "gross_margin":       0.10,
        "gross_margin_trend": 0.05,
        "fcf_margin":         0.10,
        "roe":                0.05,
        "roic":               0.08,
        "rule_of_40":         0.08,
        "earnings_quality":   0.07,
        "sbc_penalty":        0.05,
        "valuation":          0.08,
        "momentum":           0.04,
    },
    "madura": {
        "roe":                0.10,
        "roic":               0.08,
        "fcf_margin":         0.15,
        "fcf_yield":          0.10,
        "earnings_quality":   0.10,
        "revenue_growth":     0.08,
        "rev_cagr_3y":        0.05,
        "gross_margin":       0.08,
        "gross_margin_trend": 0.04,
        "valuation":          0.10,
        "sbc_penalty":        0.05,
        "health":             0.05,
        "momentum":           0.02,
    },
}

MAX_WORKERS = 10
REQUEST_DELAY = 0.3

# Parâmetros do DCF reverso (stage 3 — sinais de oportunidade)
DCF_ANOS = 5
DCF_TAXA_DESCONTO = 0.09
DCF_CRESCIMENTO_TERMINAL = 0.025


# ═══════════════════════════════════════════════════════════════════════
# 1. UNIVERSO DE TICKERS
# ═══════════════════════════════════════════════════════════════════════

def _fetch_wikipedia_tables(url: str) -> list:
    """Busca uma página da Wikipedia com um User-Agent de browser real
    (o default do pandas/urllib é bloqueado com 403 em IPs de datacenter,
    como o do Railway) e devolve as tabelas HTML encontradas."""
    import requests as req
    from io import StringIO

    resp = req.get(
        url,
        timeout=20,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            )
        },
    )
    resp.raise_for_status()
    return pd.read_html(StringIO(resp.text))


def get_sp500_tickers() -> list[str]:
    """S&P 500 via Wikipedia."""
    try:
        tables = _fetch_wikipedia_tables("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies")
        tickers = tables[0]["Symbol"].str.replace(".", "-", regex=False).tolist()
        log.info(f"S&P 500: {len(tickers)} tickers")
        return tickers
    except Exception as e:
        log.error(f"Erro ao obter S&P 500: {e}")
        return []


def get_nasdaq100_tickers() -> list[str]:
    """NASDAQ 100 via Wikipedia. A partir de 2026 a Wikipedia moveu a tabela
    de componentes da página "Nasdaq-100" para uma página dedicada,
    "List of NASDAQ-100 companies" — por isso usamos essa página diretamente.
    Mantemos também deteção flexível da coluna do ticker (aceita "Ticker"
    ou "Symbol") como proteção contra futuras mudanças de nome de coluna."""
    try:
        tables = _fetch_wikipedia_tables(
            "https://en.wikipedia.org/wiki/List_of_NASDAQ-100_companies"
        )
        candidates = []
        for t in tables:
            for col in t.columns:
                col_norm = str(col).strip().lower()
                if "ticker" in col_norm or "symbol" in col_norm:
                    candidates.append((t, col))
        # Preferimos a tabela com mais linhas próxima de ~100-105 (o índice
        # tem tipicamente 101-102 constituintes).
        candidates.sort(key=lambda tc: abs(len(tc[0]) - 101))
        for t, col in candidates:
            tickers = t[col].astype(str).str.strip().str.replace(".", "-", regex=False).tolist()
            tickers = [tk for tk in tickers if tk and tk.lower() != "nan"]
            if 50 <= len(tickers) <= 150:
                log.info(f"NASDAQ 100: {len(tickers)} tickers (coluna '{col}')")
                return tickers
        log.warning("Tabela NASDAQ 100 não encontrada")
        return []
    except Exception as e:
        log.error(f"Erro ao obter NASDAQ 100: {e}")
        return []


def get_russell2000_tickers() -> list[str]:
    """Russell 2000 via holdings públicos do ETF IWM (iShares) — mais
    fiável que a tabela da Wikipedia, que costuma estar incompleta ou em
    falta. O endpoint antigo (.ajax?fileType=csv...) ficou desatualizado;
    o site passou a expor um link direto e estável "latest-holdings.csv".
    Fallback: lista vazia (o universo US já cobre S&P500+Nasdaq100)."""
    try:
        import requests as req
        url = (
            "https://www.ishares.com/us/products/239710/"
            "ishares-russell-2000-etf/latest-holdings.csv"
        )
        resp = req.get(
            url,
            timeout=20,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/120.0.0.0 Safari/537.36"
                )
            },
        )
        if resp.status_code != 200 or len(resp.text) < 1000:
            raise ValueError(f"resposta vazia ou inválida (status {resp.status_code})")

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
        # UK — FTSE 100 + extras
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


# ═══════════════════════════════════════════════════════════════════════
# 2. STAGE 1 — QUICK SCAN  (.info only)
# ═══════════════════════════════════════════════════════════════════════

def _is_crumb_error(exc: Exception) -> bool:
    """Deteta o erro "Invalid Crumb" (401) do yfinance — a sessão/crumb
    partilhada entre threads fica inválida e passa a falhar para TODOS os
    pedidos seguintes até ser renovada. Com universos grandes (Russell 2000
    incluído, 2000+ tickers) isto acontece a meio do Stage 1 e, sem retry,
    derruba silenciosamente todos os tickers restantes."""
    msg = str(exc)
    return "Invalid Crumb" in msg or "401" in msg and "Unauthorized" in msg


def fetch_ticker_info(ticker: str) -> Optional[dict]:
    """Busca dados básicos via yfinance .info (stage 1). Faz retry com
    backoff se detetar o erro de crumb inválido, dando tempo à sessão
    partilhada do yfinance para se renovar sozinha."""
    last_exc = None
    for attempt in range(3):
        try:
            time.sleep(REQUEST_DELAY)
            t = yf.Ticker(ticker)
            info = t.info
            return _parse_ticker_info(ticker, info)
        except Exception as e:
            last_exc = e
            if _is_crumb_error(e) and attempt < 2:
                time.sleep(3 + attempt * 5)
                continue
            log.debug(f"Erro ao buscar {ticker}: {e}")
            return None
    log.debug(f"Erro ao buscar {ticker} (após retries): {last_exc}")
    return None


def _parse_ticker_info(ticker: str, info: Optional[dict]) -> Optional[dict]:
    try:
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
            "revenue_growth": info.get("revenueGrowth"),
            "earnings_growth": info.get("earningsGrowth"),
            "gross_margin": info.get("grossMargins"),
            "operating_margin": info.get("operatingMargins"),
            "profit_margin": info.get("profitMargins"),
            "roe": info.get("returnOnEquity"),
            "roa": info.get("returnOnAssets"),
            "forward_pe": info.get("forwardPE"),
            "trailing_pe": info.get("trailingPE"),
            "ev_ebitda": info.get("enterpriseToEbitda"),
            "ps_ratio": info.get("priceToSalesTrailing12Months"),
            "pb_ratio": info.get("priceToBook"),
            "free_cashflow": info.get("freeCashflow"),
            "operating_cashflow": info.get("operatingCashflow"),
            "revenue": info.get("totalRevenue"),
            "net_income": info.get("netIncomeToCommon"),
            "debt_equity": info.get("debtToEquity"),
            "current_ratio": info.get("currentRatio"),
            "total_cash": info.get("totalCash"),
            "total_debt": info.get("totalDebt"),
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


def fetch_all_stage1(tickers: list[str], workers: int = MAX_WORKERS) -> list[dict]:
    """Stage 1: busca .info de todos os tickers em paralelo."""
    results = []
    total = len(tickers)
    completed = 0
    failed = 0

    log.info(f"[STAGE 1] A buscar dados de {total} tickers ({workers} threads)...")

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(fetch_ticker_info, t): t for t in tickers}
        for future in as_completed(futures):
            completed += 1
            try:
                data = future.result()
                if data:
                    results.append(data)
                else:
                    failed += 1
            except Exception:
                failed += 1

            if completed % 100 == 0:
                log.info(f"  Progresso: {completed}/{total} ({len(results)} válidos, {failed} excluídos)")

    log.info(f"[STAGE 1] Completo: {len(results)} válidos de {total} ({failed} excluídos no pré-filtro)")
    return results


# Tamanho de lote seguro por processo. Em testes, 10 threads sustentaram
# ~1500-1800 pedidos à Yahoo antes do crumb partilhado do yfinance ficar
# inválido (e, uma vez inválido, fica inválido para o resto do PROCESSO —
# um novo yf.Ticker() não basta). Mantemo-nos bem abaixo disso por lote.
STAGE1_CHUNK_SIZE = 700


def fetch_all_stage1_chunked(
    tickers: list[str], workers: int = MAX_WORKERS, chunk_size: int = STAGE1_CHUNK_SIZE
) -> list[dict]:
    """Stage 1 processado em sub-processos (um por lote de tickers).

    Cada sub-processo arranca com uma sessão/crumb da Yahoo totalmente nova,
    por isso o limite que invalida o crumb a meio de um processo longo
    (ver fetch_ticker_info/_is_crumb_error) nunca é atingido: cada lote fica
    sempre bem abaixo do limite observado. Isto evita que universos grandes
    (S&P500+Nasdaq100+Russell2000+Europa) percam, de forma enviesada
    (alfabeticamente, por causa da ordenação em build_universe), a segunda
    metade do universo."""
    import subprocess
    import tempfile

    total = len(tickers)
    if total <= chunk_size:
        return fetch_all_stage1(tickers, workers=workers)

    chunks = [tickers[i : i + chunk_size] for i in range(0, total, chunk_size)]
    log.info(
        f"[STAGE 1] Universo grande ({total} tickers) — a processar em "
        f"{len(chunks)} lotes de até {chunk_size}, cada um num processo novo"
    )

    results: list[dict] = []
    script_path = os.path.abspath(__file__)

    for i, chunk in enumerate(chunks, start=1):
        with tempfile.TemporaryDirectory() as tmp:
            in_path = os.path.join(tmp, "in.json")
            out_path = os.path.join(tmp, "out.json")
            with open(in_path, "w") as f:
                json.dump(chunk, f)

            log.info(f"[STAGE 1] Lote {i}/{len(chunks)}: {len(chunk)} tickers...")
            try:
                # Sem capture_output: o sub-processo herda stdout/stderr do
                # pai, por isso os seus logs (progresso, erros) aparecem em
                # tempo real misturados com os do processo principal.
                proc = subprocess.run(
                    [
                        sys.executable, script_path,
                        "--stage1-worker-in", in_path,
                        "--stage1-worker-out", out_path,
                        "--workers", str(workers),
                    ],
                    timeout=600,
                )
                if proc.returncode != 0:
                    log.warning(
                        f"[STAGE 1] Lote {i}/{len(chunks)} falhou (exit {proc.returncode})"
                    )
                    continue
                with open(out_path) as f:
                    chunk_results = json.load(f)
                results.extend(chunk_results)
                log.info(
                    f"[STAGE 1] Lote {i}/{len(chunks)} completo: "
                    f"{len(chunk_results)}/{len(chunk)} válidos"
                )
            except subprocess.TimeoutExpired:
                log.warning(f"[STAGE 1] Lote {i}/{len(chunks)} excedeu o tempo limite — a saltar")
            except Exception as e:
                log.warning(f"[STAGE 1] Lote {i}/{len(chunks)} erro: {e}")

    log.info(f"[STAGE 1] Completo (todos os lotes): {len(results)} válidos de {total}")
    return results


def _run_stage1_worker(in_path: str, out_path: str, workers: int):
    """Modo interno: processa um único lote de tickers e grava o resultado
    em JSON. Invocado como sub-processo por fetch_all_stage1_chunked."""
    with open(in_path) as f:
        chunk = json.load(f)
    results = fetch_all_stage1(chunk, workers=workers)
    with open(out_path, "w") as f:
        json.dump(results, f)


# ═══════════════════════════════════════════════════════════════════════
# 3. STAGE 2 — DEEP ANALYSIS  (financial statements)
# ═══════════════════════════════════════════════════════════════════════

def _safe_val(df, label, col_idx=0):
    """Extrai valor de um DataFrame de financial statement de forma segura."""
    if df is None or df.empty:
        return None
    aliases = {
        "Total Revenue": ["Total Revenue", "TotalRevenue", "Revenue"],
        "Gross Profit": ["Gross Profit", "GrossProfit"],
        "Operating Income": ["Operating Income", "OperatingIncome", "EBIT"],
        "EBIT": ["EBIT", "Operating Income", "OperatingIncome"],
        "Net Income": ["Net Income", "NetIncome", "Net Income Common Stockholders",
                        "NetIncomeCommonStockholders"],
        "Pretax Income": ["Pretax Income", "PretaxIncome"],
        "Tax Provision": ["Tax Provision", "TaxProvision"],
        "EBITDA": ["EBITDA", "Normalized EBITDA", "NormalizedEBITDA"],
        "Stock Based Compensation": ["Stock Based Compensation",
                                      "StockBasedCompensation",
                                      "Share Based Compensation"],
        "Free Cash Flow": ["Free Cash Flow", "FreeCashFlow"],
        "Operating Cash Flow": ["Operating Cash Flow", "OperatingCashFlow",
                                 "Cash Flow From Continuing Operating Activities",
                                 "CashFlowFromContinuingOperatingActivities"],
        "Capital Expenditure": ["Capital Expenditure", "CapitalExpenditure"],
        "Total Debt": ["Total Debt", "TotalDebt"],
        "Stockholders Equity": ["Stockholders Equity", "StockholdersEquity",
                                 "Total Stockholder Equity", "Common Stock Equity",
                                 "CommonStockEquity"],
        "Total Assets": ["Total Assets", "TotalAssets"],
        "Research And Development": ["Research And Development",
                                      "ResearchAndDevelopment",
                                      "Research Development"],
    }

    names_to_try = aliases.get(label, [label])
    for name in names_to_try:
        if name in df.index:
            try:
                val = df.iloc[df.index.get_loc(name), col_idx]
                if pd.notna(val):
                    return float(val)
            except (IndexError, KeyError):
                pass
    return None


def _get_revenue_series(income_stmt) -> list[Optional[float]]:
    """Extrai série de receita (mais recente primeiro) do income statement."""
    if income_stmt is None or income_stmt.empty:
        return []
    revs = []
    for i in range(min(4, income_stmt.shape[1])):
        revs.append(_safe_val(income_stmt, "Total Revenue", i))
    return revs


def _calc_cagr(newest: float, oldest: float, years: int) -> Optional[float]:
    """Calcula CAGR dado valor mais recente, mais antigo e nº de anos."""
    if oldest is None or newest is None or oldest <= 0 or years <= 0:
        return None
    return (newest / oldest) ** (1 / years) - 1


def _calc_trend(values: list[Optional[float]]) -> Optional[str]:
    """Dado uma lista de valores (mais recente primeiro), retorna tendência."""
    clean = [v for v in values if v is not None]
    if len(clean) < 2:
        return None
    mid = len(clean) // 2
    recent_avg = np.mean(clean[:mid]) if mid > 0 else clean[0]
    older_avg = np.mean(clean[mid:])
    if older_avg == 0:
        return "stable"
    change = (recent_avg - older_avg) / abs(older_avg)
    if change > 0.05:
        return "improving"
    elif change < -0.05:
        return "declining"
    return "stable"


def _compute_roic(income, balance, row: dict) -> Optional[float]:
    """ROIC = NOPAT / Capital Investido. NOPAT ≈ EBIT * (1 - taxa de imposto
    efetiva, estimada via Tax Provision/Pretax Income quando disponível,
    senão 21% por omissão). Capital investido ≈ Dívida total + Capital
    próprio - Caixa (caixa/dívida vêm do stage 1, já presentes em `row`).
    Reaproveita os demonstrativos já obtidos no stage 2 (sem chamadas extra
    à API)."""
    try:
        ebit = _safe_val(income, "EBIT", 0)
        if ebit is None:
            return None

        tax_rate = 0.21
        pretax = _safe_val(income, "Pretax Income", 0)
        tax_exp = _safe_val(income, "Tax Provision", 0)
        if pretax and tax_exp is not None and pretax != 0:
            implied_rate = tax_exp / pretax
            if 0 <= implied_rate <= 0.5:
                tax_rate = implied_rate

        nopat = ebit * (1 - tax_rate)

        equity = _safe_val(balance, "Stockholders Equity", 0)
        if equity is None:
            return None

        total_debt = row.get("total_debt") or 0
        total_cash = row.get("total_cash") or 0
        invested_capital = total_debt + equity - total_cash
        if invested_capital <= 0:
            return None

        return float(nopat / invested_capital)
    except Exception:
        return None


def fetch_deep_data(ticker: str, row: dict) -> Optional[dict]:
    """Stage 2: busca demonstrações financeiras para análise profunda —
    tendências, qualidade dos resultados e ROIC."""
    try:
        time.sleep(REQUEST_DELAY)
        t = yf.Ticker(ticker)

        try:
            income = t.income_stmt
        except Exception:
            income = getattr(t, "financials", None)

        try:
            cashflow = t.cash_flow
        except Exception:
            cashflow = getattr(t, "cashflow", None)

        try:
            balance = t.balance_sheet
        except Exception:
            balance = getattr(t, "balance_sheet", None)

        result = {"ticker": ticker}

        # ── Série de receita (3 anos) ──
        rev_series = _get_revenue_series(income)

        if len(rev_series) >= 2 and rev_series[0] and rev_series[1] and rev_series[1] > 0:
            result["rev_growth_prior"] = (rev_series[0] / rev_series[1]) - 1
        else:
            result["rev_growth_prior"] = None

        if len(rev_series) >= 3 and rev_series[1] and rev_series[2] and rev_series[2] > 0:
            result["rev_growth_2y_ago"] = (rev_series[1] / rev_series[2]) - 1
        else:
            result["rev_growth_2y_ago"] = None

        if len(rev_series) >= 4 and rev_series[0] and rev_series[3]:
            result["revenue_cagr_3y"] = _calc_cagr(rev_series[0], rev_series[3], 3)
        elif len(rev_series) >= 3 and rev_series[0] and rev_series[2]:
            result["revenue_cagr_3y"] = _calc_cagr(rev_series[0], rev_series[2], 2)
        else:
            result["revenue_cagr_3y"] = None

        rg_current = result.get("rev_growth_prior")
        rg_prior = result.get("rev_growth_2y_ago")
        if rg_current is not None and rg_prior is not None:
            result["rev_acceleration"] = rg_current - rg_prior
        else:
            result["rev_acceleration"] = None

        # ── Tendência margem bruta ──
        gp_series = []
        for i in range(min(4, income.shape[1] if income is not None else 0)):
            gp = _safe_val(income, "Gross Profit", i)
            rev = _safe_val(income, "Total Revenue", i)
            gp_series.append(gp / rev if gp is not None and rev and rev > 0 else None)
        result["gross_margin_trend"] = _calc_trend(gp_series)

        # ── Tendência margem operacional ──
        op_series = []
        for i in range(min(4, income.shape[1] if income is not None else 0)):
            op = _safe_val(income, "Operating Income", i)
            rev = _safe_val(income, "Total Revenue", i)
            op_series.append(op / rev if op is not None and rev and rev > 0 else None)
        result["op_margin_trend"] = _calc_trend(op_series)

        # ── SBC como % da receita ──
        sbc = _safe_val(cashflow, "Stock Based Compensation", 0)
        rev_latest = rev_series[0] if rev_series else None
        result["sbc_revenue_pct"] = sbc / rev_latest if sbc is not None and rev_latest and rev_latest > 0 else None

        # ── Earnings quality: FCF / Net Income ──
        fcf = _safe_val(cashflow, "Free Cash Flow", 0)
        ni = _safe_val(income, "Net Income", 0)
        result["earnings_quality"] = fcf / ni if fcf is not None and ni is not None and ni != 0 else None

        # ── FCF margin trend ──
        fcf_margin_series = []
        cf_cols = cashflow.shape[1] if cashflow is not None and not cashflow.empty else 0
        is_cols = income.shape[1] if income is not None and not income.empty else 0
        for i in range(min(4, cf_cols, is_cols)):
            f = _safe_val(cashflow, "Free Cash Flow", i)
            r = _safe_val(income, "Total Revenue", i)
            fcf_margin_series.append(f / r if f is not None and r and r > 0 else None)
        result["fcf_margin_trend"] = _calc_trend(fcf_margin_series)

        # ── Rule of 40 ──
        rg = result.get("rev_growth_prior")
        fcf_m = (fcf / rev_latest) if fcf is not None and rev_latest and rev_latest > 0 else None
        result["rule_of_40"] = (rg * 100) + (fcf_m * 100) if rg is not None and fcf_m is not None else None

        # ── R&D como % da receita ──
        rd = _safe_val(income, "Research And Development", 0)
        result["rd_revenue_pct"] = abs(rd) / rev_latest if rd is not None and rev_latest and rev_latest > 0 else None

        # ── Debt trend ──
        debt_series = []
        equity_series = []
        bs_cols = balance.shape[1] if balance is not None and not balance.empty else 0
        for i in range(min(4, bs_cols)):
            debt_series.append(_safe_val(balance, "Total Debt", i))
            equity_series.append(_safe_val(balance, "Stockholders Equity", i))
        result["debt_trend"] = _calc_trend(
            [d / e if d and e and e > 0 else None for d, e in zip(debt_series, equity_series)]
        )

        # ── ROIC (reaproveita income/balance já obtidos) ──
        result["roic"] = _compute_roic(income, balance, row)

        return result

    except Exception as e:
        log.debug(f"Deep fetch erro {ticker}: {e}")
        return None


def fetch_all_stage2(tickers_data: list[dict], workers: int = MAX_WORKERS) -> list[dict]:
    """Stage 2: busca dados profundos para quem passou o pré-filtro do stage 1."""
    total = len(tickers_data)
    log.info(f"[STAGE 2] Deep analysis de {total} candidatos ({workers} threads)...")

    deep_map = {}

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(fetch_deep_data, row["ticker"], row): row["ticker"] for row in tickers_data}
        completed = 0
        for future in as_completed(futures):
            completed += 1
            try:
                result = future.result()
                if result:
                    deep_map[result["ticker"]] = result
            except Exception:
                pass
            if completed % 50 == 0:
                log.info(f"  Deep progress: {completed}/{total}")

    enriched = 0
    for row in tickers_data:
        deep = deep_map.get(row["ticker"], {})
        for key in (
            "revenue_cagr_3y", "rev_acceleration", "rev_growth_prior",
            "gross_margin_trend", "op_margin_trend", "fcf_margin_trend",
            "sbc_revenue_pct", "earnings_quality", "rule_of_40",
            "rd_revenue_pct", "debt_trend", "roic",
        ):
            if key in deep:
                row[key] = deep[key]
        if deep:
            enriched += 1

    log.info(f"[STAGE 2] Completo: {enriched}/{total} tickers enriched")
    return tickers_data


# ═══════════════════════════════════════════════════════════════════════
# 4. CLASSIFICAÇÃO DE FASE
# ═══════════════════════════════════════════════════════════════════════

def classify_phase(row: dict) -> str:
    net_income = row.get("net_income")
    revenue_growth = row.get("revenue_growth")

    if net_income is not None and net_income < 0:
        return "pre_lucro"

    if revenue_growth is not None and revenue_growth > 0.15:
        return "crescimento"

    return "madura"


# ═══════════════════════════════════════════════════════════════════════
# 5. SCORING ENGINE — PERCENTILE-BASED (inclui ROIC)
# ═══════════════════════════════════════════════════════════════════════

def _percentile_rank(values: list[Optional[float]], value: Optional[float],
                      higher_is_better: bool = True) -> float:
    """Calcula o percentile rank (0-100) de um valor dentro de uma distribuição."""
    if value is None:
        return 25  # Score neutro-baixo para dados em falta
    clean = [v for v in values if v is not None]
    if not clean:
        return 50
    arr = np.array(clean)
    if higher_is_better:
        pct = np.sum(arr <= value) / len(arr) * 100
    else:
        pct = np.sum(arr >= value) / len(arr) * 100
    return min(100, max(0, pct))


def _trend_bonus(trend: Optional[str]) -> float:
    """Bónus/penalização por tendência: improving=+10, stable=0, declining=-10."""
    if trend == "improving":
        return 10
    elif trend == "declining":
        return -10
    return 0


def _sbc_score(sbc_pct: Optional[float]) -> float:
    """Score para SBC: quanto menor melhor. >20% = terrível, <5% = excelente."""
    if sbc_pct is None:
        return 50
    if sbc_pct <= 0.03:
        return 100
    elif sbc_pct <= 0.05:
        return 85
    elif sbc_pct <= 0.10:
        return 65
    elif sbc_pct <= 0.15:
        return 40
    elif sbc_pct <= 0.20:
        return 20
    else:
        return 5


def _earnings_quality_score(eq: Optional[float]) -> float:
    """Score para earnings quality (FCF/NI). >1.2 = excelente, <0.5 = suspeito."""
    if eq is None:
        return 40
    if eq < 0:
        return 15
    if eq > 1.5:
        return 95
    elif eq > 1.0:
        return 80
    elif eq > 0.7:
        return 60
    elif eq > 0.4:
        return 40
    else:
        return 20


def score_phase_percentile(data: list[dict], fase: str) -> list[dict]:
    """Scoring por percentil para uma fase inteira."""
    phase_data = [d for d in data if d.get("fase") == fase]
    if not phase_data:
        return data

    weights = WEIGHTS.get(fase, {})

    distributions = {}
    metric_keys = {
        "revenue_growth": ("revenue_growth", True),
        "rev_acceleration": ("rev_acceleration", True),
        "rev_cagr_3y": ("revenue_cagr_3y", True),
        "gross_margin": ("gross_margin", True),
        "fcf_margin": ("fcf_margin", True),
        "roe": ("roe", True),
        "roic": ("roic", True),
        "fcf_yield": ("fcf_yield", True),
        "rule_of_40": ("rule_of_40", True),
        "liquidity": ("current_ratio", True),
        "health": ("current_ratio", True),
    }

    for metric_name, (data_key, _) in metric_keys.items():
        distributions[metric_name] = [d.get(data_key) for d in phase_data]

    distributions["valuation_pe"] = [d.get("forward_pe") for d in phase_data]
    distributions["valuation_ev"] = [d.get("ev_ebitda") for d in phase_data]

    for row in phase_data:
        component_scores = {}

        for metric_name in ("revenue_growth", "rev_acceleration", "rev_cagr_3y",
                            "gross_margin", "fcf_margin", "roe", "roic", "fcf_yield",
                            "rule_of_40", "liquidity", "health"):
            if metric_name not in weights:
                continue
            data_key = metric_keys.get(metric_name, (metric_name, True))[0]
            val = row.get(data_key)
            pct = _percentile_rank(distributions.get(metric_name, []), val, higher_is_better=True)
            component_scores[metric_name] = pct * weights[metric_name]

        if "valuation" in weights:
            pe_score = _percentile_rank(distributions["valuation_pe"],
                                         row.get("forward_pe"), higher_is_better=False)
            ev_score = _percentile_rank(distributions["valuation_ev"],
                                         row.get("ev_ebitda"), higher_is_better=False)
            val_scores = [s for s in [pe_score, ev_score] if s != 25]
            val_score = np.mean(val_scores) if val_scores else 50
            component_scores["valuation"] = val_score * weights["valuation"]

        if "momentum" in weights:
            price = row.get("price")
            low52 = row.get("fifty_two_week_low")
            high52 = row.get("fifty_two_week_high")
            if price and low52 and high52 and high52 > low52:
                position = (price - low52) / (high52 - low52)
                mom_score = max(0, 100 - abs(position - 0.5) * 200)
            else:
                mom_score = 50
            component_scores["momentum"] = mom_score * weights["momentum"]

        if "sbc_penalty" in weights:
            sbc_s = _sbc_score(row.get("sbc_revenue_pct"))
            component_scores["sbc_penalty"] = sbc_s * weights["sbc_penalty"]

        if "earnings_quality" in weights:
            eq_s = _earnings_quality_score(row.get("earnings_quality"))
            component_scores["earnings_quality"] = eq_s * weights["earnings_quality"]

        if "gross_margin_trend" in weights:
            gm_trend = row.get("gross_margin_trend")
            trend_adj = _trend_bonus(gm_trend)
            component_scores["gross_margin_trend"] = max(0, 50 + trend_adj) * weights["gross_margin_trend"]

        if "op_margin_trend" in weights:
            op_trend = row.get("op_margin_trend")
            trend_adj = _trend_bonus(op_trend)
            component_scores["op_margin_trend"] = max(0, 50 + trend_adj) * weights["op_margin_trend"]

        total_score = sum(component_scores.values())
        row["score"] = round(min(100, max(0, total_score)), 1)

        growth_keys = ["revenue_growth", "rev_acceleration", "rev_cagr_3y", "rule_of_40"]
        quality_keys = ["earnings_quality", "sbc_penalty", "gross_margin", "gross_margin_trend", "roic"]
        value_keys = ["valuation", "fcf_yield", "momentum"]

        def _sub_score(keys):
            applicable = [k for k in keys if k in weights and k in component_scores]
            if not applicable:
                return None
            w_sum = sum(weights[k] for k in applicable)
            if w_sum <= 0:
                return None
            # Média ponderada dos percentis (component_scores[k] já é pct*peso) → 0-100
            return round(min(100, sum(component_scores[k] for k in applicable) / w_sum), 1)

        row["growth_score"] = _sub_score(growth_keys)
        row["quality_score"] = _sub_score(quality_keys)
        row["value_score"] = _sub_score(value_keys)

    return data


def calculate_scores(data: list[dict]) -> list[dict]:
    """Classifica fases e calcula scores por percentil."""
    for row in data:
        row["fase"] = classify_phase(row)

    for fase in ("pre_lucro", "crescimento", "madura"):
        data = score_phase_percentile(data, fase)

    return data


# ═══════════════════════════════════════════════════════════════════════
# 6. FILTRAGEM FINAL (stage 1+2 → candidatos a stage 3)
# ═══════════════════════════════════════════════════════════════════════

def apply_thresholds(data: list[dict]) -> list[dict]:
    passed = []
    for row in data:
        fase = row["fase"]
        th = THRESHOLDS[fase]

        if row.get("score", 0) < th["min_score"]:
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


# ═══════════════════════════════════════════════════════════════════════
# 7. STAGE 3 — SINAIS DE OPORTUNIDADE (só para quem passou os thresholds)
# ═══════════════════════════════════════════════════════════════════════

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
        quarters = rev_row.index[:8]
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
    """Stage 3: só corre para quem já passou os thresholds — busca dados
    adicionais (histórico de preço/receita, ações em circulação, cashflow)
    e calcula os sinais de oportunidade. (O ROIC já vem calculado do
    stage 2 — não é recalculado aqui.)"""
    ticker = row["ticker"]
    try:
        t = yf.Ticker(ticker)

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
    dados stage 1+2+3. candidato = tem ≥1 sinal e 0 red flags."""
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


# ═══════════════════════════════════════════════════════════════════════
# 8. EXPLICAÇÃO EM LINGUAGEM SIMPLES (só para candidatos, via Anthropic)
# ═══════════════════════════════════════════════════════════════════════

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
        for attempt in range(3):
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
            if resp.status_code == 200:
                data = resp.json()
                texto = "".join(b.get("text", "") for b in data.get("content", []))
                return texto.strip() or None
            if resp.status_code in (503, 529, 429) and attempt < 2:
                # Sobrecarga/rate-limit transitório — espera e tenta de novo.
                time.sleep(2 + attempt * 3)
                continue
            log.warning(f"Anthropic API erro {resp.status_code} para {row['ticker']}")
            return None
    except Exception as e:
        log.debug(f"Erro a gerar explicação para {row['ticker']}: {e}")
        return None


# ═══════════════════════════════════════════════════════════════════════
# 9. NOTIFICAÇÃO POR EMAIL (Resend) — só quando há candidatos novos
# ═══════════════════════════════════════════════════════════════════════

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


# ═══════════════════════════════════════════════════════════════════════
# 10. SUPABASE
# ═══════════════════════════════════════════════════════════════════════

def _r_pct(val: Optional[float]) -> Optional[float]:
    if val is None:
        return None
    try:
        v = round(val * 100, 2)
    except (TypeError, ValueError):
        return None
    if v != v or v in (float("inf"), float("-inf")):  # NaN/Infinity check
        return None
    return v


def _r_val(val: Optional[float]) -> Optional[float]:
    if val is None:
        return None
    try:
        v = round(val, 2)
    except (TypeError, ValueError):
        return None
    if v != v or v in (float("inf"), float("-inf")):  # NaN/Infinity check
        return None
    return v


def _clean_json_floats(obj):
    """Substitui recursivamente NaN/Infinity por None para garantir JSON válido."""
    if isinstance(obj, float):
        if obj != obj or obj in (float("inf"), float("-inf")):
            return None
        return obj
    if isinstance(obj, dict):
        return {k: _clean_json_floats(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_json_floats(v) for v in obj]
    return obj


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
    url = f"{SUPABASE_URL}/rest/v1/screener_results?on_conflict=ticker,scan_date"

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
            "score": r.get("score"),
            "growth_score": _r_val(r.get("growth_score")),
            "quality_score": _r_val(r.get("quality_score")),
            "value_score": _r_val(r.get("value_score")),
            "revenue_growth": _r_pct(r.get("revenue_growth")),
            "revenue_cagr_3y": _r_pct(r.get("revenue_cagr_3y")),
            "rev_acceleration": _r_pct(r.get("rev_acceleration")),
            "gross_margin": _r_pct(r.get("gross_margin")),
            "gross_margin_trend": r.get("gross_margin_trend"),
            "operating_margin": _r_pct(r.get("operating_margin")),
            "fcf_margin": _r_pct(r.get("fcf_margin")),
            "fcf_margin_trend": r.get("fcf_margin_trend"),
            "roic": _r_pct(r.get("roic")),
            "roe": _r_pct(r.get("roe")),
            "sbc_revenue_pct": _r_pct(r.get("sbc_revenue_pct")),
            "rule_of_40": _r_val(r.get("rule_of_40")),
            "earnings_quality": _r_val(r.get("earnings_quality")),
            "debt_equity": _r_val(r.get("debt_equity")),
            "forward_pe": _r_val(r.get("forward_pe")),
            "ev_ebitda": _r_val(r.get("ev_ebitda")),
            "ps_ratio": _r_val(r.get("ps_ratio")),
            "fcf_yield": _r_pct(r.get("fcf_yield")),
            "current_ratio": _r_val(r.get("current_ratio")),
            "drawdown_52w": _r_pct(r.get("drawdown_52w")),
            "ps_vs_hist": _r_pct(r.get("ps_vs_hist")),
            "implied_growth": _r_pct(r.get("implied_growth")),
            "owner_fcf_yield": _r_pct(r.get("owner_fcf_yield")),
            "diluicao_anual": _r_pct(r.get("diluicao_anual")),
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
        batch = [_clean_json_floats(row) for row in rows[i : i + batch_size]]
        try:
            resp = req.post(url, headers=headers, json=batch, timeout=30)
            if resp.status_code in (200, 201):
                total_inserted += len(batch)
            else:
                log.error(f"Erro Supabase batch {i}: {resp.status_code} — {resp.text[:200]}")
        except req.exceptions.RequestException as e:
            log.error(f"Erro de rede ao gravar batch {i} no Supabase: {e}")

    log.info(f"Gravados {total_inserted}/{len(rows)} resultados no Supabase")
    return True


# ═══════════════════════════════════════════════════════════════════════
# 11. CSV & RESUMO
# ═══════════════════════════════════════════════════════════════════════

def export_csv(results: list[dict], filename: str = "screener_results.csv"):
    if not results:
        log.warning("Sem resultados para exportar")
        return None
    df = pd.DataFrame(results)
    cols_order = [
        "ticker", "nome", "fase", "score", "growth_score", "quality_score",
        "value_score", "candidato", "n_sinais", "sector", "industry", "country",
        "market_cap", "revenue_growth", "revenue_cagr_3y", "rev_acceleration",
        "gross_margin", "gross_margin_trend", "fcf_margin", "fcf_margin_trend",
        "roic", "roe", "sbc_revenue_pct", "rule_of_40", "earnings_quality",
        "forward_pe", "ev_ebitda", "ps_ratio", "fcf_yield", "debt_equity",
        "current_ratio", "drawdown_52w", "ps_vs_hist", "implied_growth",
        "owner_fcf_yield", "diluicao_anual", "explicacao",
    ]
    cols = [c for c in cols_order if c in df.columns]
    df = df[cols].sort_values("score", ascending=False)

    pct_cols = ["revenue_growth", "revenue_cagr_3y", "rev_acceleration",
                "gross_margin", "fcf_margin", "roic", "roe", "fcf_yield",
                "sbc_revenue_pct", "drawdown_52w", "ps_vs_hist",
                "implied_growth", "owner_fcf_yield", "diluicao_anual"]
    for col in pct_cols:
        if col in df.columns:
            df[col] = df[col].apply(lambda x: f"{x*100:.1f}%" if pd.notna(x) else "")

    df.to_csv(filename, index=False)
    log.info(f"Exportado para {filename} ({len(df)} linhas)")
    return filename


def print_summary(results: list[dict]):
    if not results:
        print("\n❌ Nenhum ticker passou os filtros.")
        return

    df = pd.DataFrame(results)

    n_candidatos = int(df["candidato"].sum()) if "candidato" in df else 0
    print("\n" + "═" * 78)
    print(f"  SCREENER STEVESTOR v3 — {date.today().isoformat()}")
    print(f"  {len(results)} tickers encontrados · {n_candidatos} candidatos")
    print("═" * 78)

    for fase in ["pre_lucro", "crescimento", "madura"]:
        subset = df[df["fase"] == fase].sort_values("score", ascending=False)
        if subset.empty:
            continue

        fase_label = {
            "pre_lucro": "PRÉ-LUCRO",
            "crescimento": "CRESCIMENTO",
            "madura": "MADURA",
        }[fase]

        print(f"\n{'─' * 78}")
        print(f"  {fase_label} ({len(subset)} tickers)")
        print(f"  {'':>2s}{'Ticker':>8s}  {'Score':>5s}  {'Growth':>6s}  {'Quality':>7s}  "
              f"{'RevGr':>5s}  {'GM':>5s}  Nome")
        print(f"{'─' * 78}")

        top = subset.head(20)
        for _, row in top.iterrows():
            rg = f"{row['revenue_growth']*100:.0f}%" if pd.notna(row.get("revenue_growth")) else " n/a"
            gm = f"{row['gross_margin']*100:.0f}%" if pd.notna(row.get("gross_margin")) else " n/a"
            gs = f"{row['growth_score']:.0f}" if pd.notna(row.get("growth_score")) else " n/a"
            qs = f"{row['quality_score']:.0f}" if pd.notna(row.get("quality_score")) else " n/a"
            cand = "⭐" if row.get("candidato") else "  "

            print(
                f"  {cand}{row['ticker']:>8s}  {row['score']:5.1f}  {gs:>6s}  {qs:>7s}  "
                f"{rg:>5s}  {gm:>5s}  {row.get('nome', '')[:28]}"
            )

    print(f"\n{'═' * 78}")


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="SteVestor Screener v3")
    parser.add_argument("--universo", choices=["all", "us", "europa"], default="all")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--tickers", type=str, default="")
    parser.add_argument("--min-score", type=float, default=None)
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    parser.add_argument("--skip-deep", action="store_true",
                        help="Salta stage 2 (deep analysis) — mais rápido, scoring menos rico")
    parser.add_argument("--no-explicacao", action="store_true", help="Salta a chamada à Anthropic API")
    parser.add_argument("--no-email", action="store_true", help="Não envia email de notificação")
    # Modo interno, usado por fetch_all_stage1_chunked para correr o Stage 1
    # de um lote de tickers num sub-processo com sessão Yahoo nova. Não é
    # para uso manual.
    parser.add_argument("--stage1-worker-in", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--stage1-worker-out", type=str, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.stage1_worker_in and args.stage1_worker_out:
        _run_stage1_worker(args.stage1_worker_in, args.stage1_worker_out, args.workers)
        return

    workers = args.workers
    start_time = time.time()

    # ── 1. Universo ──
    if args.tickers:
        tickers = [t.strip().upper() for t in args.tickers.split(",")]
        log.info(f"Modo teste: {len(tickers)} tickers")
    else:
        tickers = build_universe(args.universo)

    if not tickers:
        log.error("Nenhum ticker no universo. A abortar.")
        sys.exit(1)

    # ── 2. Stage 1 — Quick scan ──
    # Universos grandes (Russell 2000 incluído, 2000+ tickers) são
    # processados em lotes, cada um num sub-processo com sessão Yahoo nova
    # (ver fetch_all_stage1_chunked) — evita o crumb partilhado invalidar-se
    # a meio e derrubar silenciosamente, de forma enviesada alfabeticamente,
    # a segunda metade do universo.
    data = fetch_all_stage1_chunked(tickers, workers=workers)
    if not data:
        log.error("Nenhum dado válido. A abortar.")
        sys.exit(1)

    # ── 3. Classificar fases (pré-scoring) ──
    for row in data:
        row["fase"] = classify_phase(row)

    # ── 4. Stage 2 — Deep analysis (financial statements + ROIC) ──
    if not args.skip_deep:
        data = fetch_all_stage2(data, workers=workers)
    else:
        log.info("[STAGE 2] Saltado (--skip-deep)")

    # ── 5. Scoring por percentil ──
    data = calculate_scores(data)

    # ── 6. Override score mínimo ──
    if args.min_score is not None:
        for fase in THRESHOLDS:
            THRESHOLDS[fase]["min_score"] = args.min_score

    # ── 7. Filtrar (stage 1+2 → candidatos a stage 3) ──
    results = apply_thresholds(data)

    # ── 8. Stage 3 — sinais de oportunidade ──
    log.info(f"[STAGE 3] A calcular sinais de oportunidade para {len(results)} tickers...")
    with ThreadPoolExecutor(max_workers=min(workers, 6)) as executor:
        results = list(executor.map(compute_deep_signals, results))
    results = [generate_sinais_e_flags(r) for r in results]

    candidatos = [r for r in results if r.get("candidato")]
    if not args.no_explicacao and candidatos:
        log.info(f"A gerar explicações para {len(candidatos)} candidatos...")
        for r in candidatos:
            r["explicacao"] = gerar_explicacao(r)
            time.sleep(0.5)

    results.sort(key=lambda x: x.get("score", 0), reverse=True)

    # ── 9. Output ──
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
