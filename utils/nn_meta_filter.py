"""
utils/nn_meta_filter.py - Pure-NumPy PyTorch-Exported Setup Meta-Filter

Loads `models/nn_meta_filter.npz` (trained offline on 60d XAUUSD 5M/15M/1H setups
with 4-fold walk-forward validation) and scores P(TP before SL) in milliseconds
without requiring PyTorch or scikit-learn inside the Railway container.
"""

import os
import math
import logging
from datetime import datetime, timezone
from typing import Optional, Tuple, Any
import numpy as np
import pandas as pd

logger = logging.getLogger("NNMetaFilter")

MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "nn_meta_filter.npz")


class NNMetaFilter:
    def __init__(self, model_path: str = MODEL_PATH, threshold: Optional[float] = None):
        self.enabled: bool = os.getenv("ENABLE_NN_META_FILTER", "true").lower() == "true"
        self.threshold: float = float(threshold if threshold is not None else os.getenv("NN_META_THRESHOLD", "0.60"))
        self.weights: Optional[dict] = None
        if os.path.exists(model_path):
            try:
                data = np.load(model_path)
                self.weights = {k: data[k] for k in data.files}
                logger.info(f"🧠 [NNMetaFilter] Loaded {model_path} (threshold={self.threshold:.2f}, enabled={self.enabled})")
            except Exception as e:
                logger.warning(f"⚠️ [NNMetaFilter] Failed to load weights: {e}")

    @staticmethod
    def _silu(a: np.ndarray) -> np.ndarray:
        return a / (1.0 + np.exp(-np.clip(a, -40.0, 40.0)))

    @staticmethod
    def _bn(a: np.ndarray, w: np.ndarray, b: np.ndarray, m: np.ndarray, v: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        return ((a - m) / np.sqrt(v + eps)) * w + b

    def _predict_prob(self, x_raw: np.ndarray) -> float:
        w = self.weights
        assert w is not None
        scale = np.where(w["scale"] == 0, 1.0, w["scale"])
        z = (x_raw - w["mean"]) / scale
        h = z @ w["l0_w"].T + w["l0_b"]
        h = self._silu(self._bn(h, w["bn1_w"], w["bn1_b"], w["bn1_mean"], w["bn1_var"]))
        h = h @ w["l4_w"].T + w["l4_b"]
        h = self._silu(self._bn(h, w["bn5_w"], w["bn5_b"], w["bn5_mean"], w["bn5_var"]))
        logit = float((h @ w["l8_w"].T + w["l8_b"]).squeeze())
        return float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, logit)))))

    @staticmethod
    def _build_features(
        engine: str,
        df: pd.DataFrame,
        side: str,
        risk_dist: float,
        fvg_size: float,
        mcp_client: Any = None,
        asset_id: int = 74,
    ) -> Optional[np.ndarray]:
        if df is None or len(df) < 20:
            return None
        d = df.copy()
        for col in ("Open", "High", "Low", "Close"):
            if col not in d.columns and col.lower() in d.columns:
                d[col] = pd.to_numeric(d[col.lower()], errors="coerce")
        d = d.dropna(subset=["Open", "High", "Low", "Close"])
        if len(d) < 20:
            return None

        tr = pd.concat([
            d["High"] - d["Low"],
            (d["High"] - d["Close"].shift(1)).abs(),
            (d["Low"] - d["Close"].shift(1)).abs(),
        ], axis=1).max(axis=1)
        atr = float(tr.rolling(14).mean().iloc[-1])
        if not np.isfinite(atr) or atr <= 0:
            atr = 2.0

        ema20 = float(d["Close"].ewm(span=20, adjust=False).mean().iloc[-1])
        ema50 = float(d["Close"].ewm(span=50, adjust=False).mean().iloc[-1])
        c = float(d["Close"].iloc[-1])
        h = float(d["High"].iloc[-1])
        l = float(d["Low"].iloc[-1])
        o = float(d["Open"].iloc[-1])
        body_r = abs(c - o) / max(1e-6, h - l)
        ret3 = float(d["Close"].pct_change(3).iloc[-1] * 100.0) if len(d) > 3 else 0.0
        ret12 = float(d["Close"].pct_change(12).iloc[-1] * 100.0) if len(d) > 12 else 0.0

        delta = d["Close"].diff()
        up = delta.clip(lower=0).rolling(14).mean().iloc[-1]
        dn = (-delta.clip(upper=0)).rolling(14).mean().iloc[-1]
        rsi = 100.0 - (100.0 / (1.0 + (up / dn))) if (pd.notna(dn) and dn > 0) else 50.0

        d_e20 = d_e50 = h1_slope = 0.0
        if mcp_client is not None:
            try:
                raw_h1 = mcp_client.get_candles(asset_id=asset_id, size=3600, count=60)
                if raw_h1 and len(raw_h1) >= 25:
                    h1_df = pd.DataFrame([{
                        "High": float(x.get("max") or x.get("high") or 0.0),
                        "Low": float(x.get("min") or x.get("low") or 0.0),
                        "Close": float(x.get("close") or 0.0),
                    } for x in raw_h1])
                    h1_e20 = h1_df["Close"].ewm(span=20, adjust=False).mean()
                    h1_e50 = h1_df["Close"].ewm(span=50, adjust=False).mean()
                    h1_tr = pd.concat([
                        h1_df["High"] - h1_df["Low"],
                        (h1_df["High"] - h1_df["Close"].shift(1)).abs(),
                        (h1_df["Low"] - h1_df["Close"].shift(1)).abs(),
                    ], axis=1).max(axis=1)
                    h1_atr = float(h1_tr.rolling(14).mean().iloc[-1])
                    h1_atr = h1_atr if (np.isfinite(h1_atr) and h1_atr > 0) else 1.0
                    h1_c = float(h1_df["Close"].iloc[-1])
                    d_e20 = (h1_c - float(h1_e20.iloc[-1])) / max(h1_atr, 0.1)
                    d_e50 = (h1_c - float(h1_e50.iloc[-1])) / max(h1_atr, 0.1)
                    if float(h1_e20.iloc[-4]) > 0:
                        h1_slope = (float(h1_e20.iloc[-1]) - float(h1_e20.iloc[-4])) / float(h1_e20.iloc[-4]) * 100.0
            except Exception:
                pass

        dir_sign = 1.0 if side.upper() == "BUY" else -1.0
        seq = d["Close"].iloc[-13:].pct_change().dropna().values * 100.0
        if len(seq) < 12:
            seq = np.pad(seq, (12 - len(seq), 0))
        else:
            seq = seq[-12:]

        hr = datetime.now(timezone.utc).hour
        feats = [
            1.0 if engine.upper() == "GUSHTEC" else 0.0,
            dir_sign,
            risk_dist / max(atr, 0.1),
            fvg_size / max(atr, 0.1),
            atr / max(c, 1.0) * 100.0,
            (c - ema20) / max(atr, 0.1) * dir_sign,
            (ema20 - ema50) / max(atr, 0.1) * dir_sign,
            d_e20 * dir_sign,
            d_e50 * dir_sign,
            h1_slope * dir_sign,
            (float(rsi) - 50.0) / 50.0 * dir_sign,
            float(body_r),
            float(ret3) * dir_sign,
            float(ret12) * dir_sign,
            math.sin(2.0 * math.pi * hr / 24.0),
            math.cos(2.0 * math.pi * hr / 24.0),
        ] + list(seq * dir_sign)

        arr = np.array(feats, dtype=np.float32)
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    def passes(
        self,
        engine: str,
        df: pd.DataFrame,
        side: str,
        risk_dist: float,
        fvg_size: float,
        mcp_client: Any = None,
        asset_id: int = 74,
    ) -> Tuple[bool, float]:
        if not self.enabled or self.weights is None:
            return True, 1.0
        feats = self._build_features(engine, df, side, risk_dist, fvg_size, mcp_client, asset_id)
        if feats is None:
            return True, 1.0
        prob = self._predict_prob(feats)
        ok = prob >= self.threshold
        if not ok:
            logger.info(f"🧠 [NNMetaFilter] Blocked {engine} {side} (p={prob:.3f} < {self.threshold:.2f})")
        else:
            logger.info(f"🧠 [NNMetaFilter] Approved {engine} {side} (p={prob:.3f} >= {self.threshold:.2f})")
        return ok, prob


nn_meta_filter = NNMetaFilter()
