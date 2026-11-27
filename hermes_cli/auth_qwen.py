"""Qwen OAuth (qwen-cli token file) runtime credentials and status.

Split out of ``hermes_cli/auth.py``; origin helpers are imported lazily per function so
``hermes_cli.auth.<helper>`` patches still intercept and no cycle forms.
"""

from __future__ import annotations

import logging
import json
import os
import time
from pathlib import Path
from typing import Any, Dict
from hermes_cli.auth_constants import (
    AuthError, DEFAULT_QWEN_BASE_URL, QWEN_ACCESS_TOKEN_REFRESH_SKEW_SECONDS, QWEN_OAUTH_CLIENT_ID,
    QWEN_OAUTH_TOKEN_URL, QWEN_SUBSCRIPTION_INFERENCE_URL, _FORM_JSON_HEADERS, _qwen_err, httpx,
)

logger = logging.getLogger("hermes_cli.auth")

_RERUN = "Re-run 'qwen auth qwen-oauth'."


def _qwen_cli_auth_path() -> Path:
    return Path.home() / ".qwen" / "oauth_creds.json"


def _qwen_subscription_auth_path() -> Path:
    """Credential file written by qwen-code >= 0.28 after the interactive ``/auth`` flow.

    Separate from ``oauth_creds.json``: that file belonged to the Qwen OAuth free tier Qwen retired on
    2026-04-15, and the subscription credentials live in their own document with a different shape
    (``tokens.accessToken`` style fields under ``tokens``, a ``clientId``, and the models the account
    may use).
    """
    return Path.home() / ".qwen" / "subscription_credentials.json"


def _read_qwen_subscription_tokens() -> dict[str, Any] | None:
    """Subscription credentials in the legacy token shape, or ``None`` when the file is absent/empty.

    Normalising here keeps one code path in :func:`resolve_qwen_runtime_credentials`, so the storage
    format of either file stays an implementation detail of its own reader.
    """
    path = _qwen_subscription_auth_path()
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        raise _qwen_err(
            f"Failed to read Qwen subscription credentials from {path}: {exc}",
            "qwen_subscription_read_failed",
        ) from exc
    if not isinstance(data, dict):
        raise _qwen_err(f"Invalid Qwen subscription credentials in {path}.", "qwen_subscription_invalid")
    tokens = data.get("tokens")
    if not isinstance(tokens, dict):
        return None
    access_token = str(tokens.get("access_token", "") or "").strip()
    if not access_token:
        return None
    return {
        "access_token": access_token,
        "refresh_token": str(tokens.get("refresh_token", "") or "").strip(),
        "token_type": str(tokens.get("token_type", "Bearer") or "Bearer").strip() or "Bearer",
        # The file stores an absolute deadline in milliseconds, like ``expiry_date`` in oauth_creds.json.
        "expiry_date": tokens.get("expiresAt"),
        "base_url": QWEN_SUBSCRIPTION_INFERENCE_URL,
        "source": "qwen-subscription",
        "models": [str(m) for m in (data.get("models") or []) if str(m).strip()],
        "auth_file": str(path),
    }


def _read_qwen_cli_tokens() -> dict[str, Any]:
    from hermes_cli.auth import _qwen_cli_auth_path
    auth_path = _qwen_cli_auth_path()
    if not auth_path.exists():
        raise _qwen_err("Qwen CLI credentials not found. Run 'qwen auth qwen-oauth' first.", "qwen_auth_missing")
    try:
        data = json.loads(auth_path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        raise _qwen_err(
            f"Failed to read Qwen CLI credentials from {auth_path}: {exc}", "qwen_auth_read_failed",
        ) from exc
    if not isinstance(data, dict):
        raise _qwen_err(f"Invalid Qwen CLI credentials in {auth_path}.", "qwen_auth_invalid")
    return data


def _save_qwen_cli_tokens(tokens: dict[str, Any]) -> Path:
    from hermes_cli.auth import _qwen_cli_auth_path, _save_private_json
    auth_path = _qwen_cli_auth_path()
    _save_private_json(auth_path, tokens, sort_keys=True)
    return auth_path


def _qwen_access_token_is_expiring(expiry_date_ms: Any, skew_seconds: int = QWEN_ACCESS_TOKEN_REFRESH_SKEW_SECONDS) -> bool:
    try:
        expiry_ms = int(expiry_date_ms)
    except Exception:
        return True
    return (time.time() + max(0, int(skew_seconds))) * 1000 >= expiry_ms


def _refresh_qwen_cli_tokens(tokens: dict[str, Any], timeout_seconds: float = 20.0) -> dict[str, Any]:
    refresh_token = str(tokens.get("refresh_token", "") or "").strip()
    if not refresh_token:
        raise _qwen_err(f"Qwen OAuth refresh token missing. {_RERUN}", "qwen_refresh_token_missing")

    try:
        response = httpx.post(
            QWEN_OAUTH_TOKEN_URL, headers=_FORM_JSON_HEADERS,
            data={"grant_type": "refresh_token", "refresh_token": refresh_token, "client_id": QWEN_OAUTH_CLIENT_ID},
            timeout=timeout_seconds,
        )
    except Exception as exc:
        raise _qwen_err(f"Qwen OAuth refresh failed: {exc}", "qwen_refresh_failed") from exc

    if response.status_code >= 400:
        body = response.text.strip()
        raise _qwen_err(
            f"Qwen OAuth refresh failed. {_RERUN}" + (f" Response: {body}" if body else ""), "qwen_refresh_failed",
        )

    try:
        payload = response.json()
    except Exception as exc:
        raise _qwen_err(f"Qwen OAuth refresh returned invalid JSON: {exc}", "qwen_refresh_invalid_json") from exc

    if not isinstance(payload, dict) or not str(payload.get("access_token", "") or "").strip():
        raise _qwen_err("Qwen OAuth refresh response missing access_token.", "qwen_refresh_invalid_response")

    try:
        expires_in_seconds = int(payload.get("expires_in"))
    except Exception:
        expires_in_seconds = 6 * 60 * 60

    refreshed = {
        "access_token": str(payload.get("access_token", "") or "").strip(),
        "refresh_token": str(payload.get("refresh_token", refresh_token) or refresh_token).strip(),
        "token_type": str(payload.get("token_type", tokens.get("token_type", "Bearer")) or "Bearer").strip() or "Bearer",
        "resource_url": str(payload.get("resource_url", tokens.get("resource_url", "portal.qwen.ai")) or "portal.qwen.ai").strip(),
        "expiry_date": int(time.time() * 1000) + max(1, expires_in_seconds) * 1000,
    }
    _save_qwen_cli_tokens(refreshed)
    return refreshed


def _mark_qwen_oauth_active(creds: dict[str, Any]) -> None:
    """Set active_provider to qwen-oauth with a minimal state entry (tokens stay in the Qwen CLI file)."""
    from hermes_cli.auth import _auth_store_lock, _load_auth_store, _save_auth_store, _save_provider_state
    with _auth_store_lock():
        auth_store = _load_auth_store()
        state: dict[str, Any] = {"base_url": str(creds["base_url"])} if creds.get("base_url") else {}
        _save_provider_state(auth_store, "qwen-oauth", state)
        _save_auth_store(auth_store)


def _qwen_base_url(default: str = DEFAULT_QWEN_BASE_URL) -> str:
    """Inference base URL: the explicit override wins, else whatever the credential source implies."""
    return os.getenv("HERMES_QWEN_BASE_URL", "").strip().rstrip("/") or default


def resolve_qwen_runtime_credentials(
    *, force_refresh: bool = False, refresh_if_expiring: bool = True,
    refresh_skew_seconds: int = QWEN_ACCESS_TOKEN_REFRESH_SKEW_SECONDS,
) -> dict[str, Any]:
    from hermes_cli.auth import _qwen_cli_auth_path, _refresh_qwen_cli_tokens

    # Subscription credentials win when present: they belong to the plan the user actually bought, and
    # the legacy endpoint rejects them (measured: HTTP 401 invalid_api_key for every model).
    subscription = _read_qwen_subscription_tokens()
    if subscription is not None:
        expired = _qwen_access_token_is_expiring(subscription.get("expiry_date"), refresh_skew_seconds)
        if expired and (refresh_if_expiring or force_refresh):
            # No HTTP refresh on purpose. Qwen's token endpoint refuses programmatic refresh — the WAF
            # answers 405 with an HTML block page for every method and path tried, and the JSON paths
            # behind it answer 500/502 — while qwen-code renews this file itself on launch (measured:
            # 6.9s including the model round-trip). Attempting the legacy refresh here would overwrite
            # a subscription file with a portal token that the portal then rejects.
            raise _qwen_err(
                f"Qwen subscription token in {_qwen_subscription_auth_path()} has expired. "
                "Run `qwen` once (or `/auth` inside Qwen Code): it renews the file, and Hermes picks "
                "the new token up on the next request.",
                "qwen_subscription_expired",
            )
        return {
            "provider": "qwen-oauth",
            "base_url": _qwen_base_url(default=subscription["base_url"]),
            "api_key": subscription["access_token"],
            "source": subscription["source"],
            "expires_at_ms": subscription.get("expiry_date"),
            "auth_file": subscription["auth_file"],
            "models": subscription.get("models") or [],
        }

    tokens = _read_qwen_cli_tokens()
    should_refresh = bool(force_refresh)
    if not should_refresh and refresh_if_expiring:
        should_refresh = _qwen_access_token_is_expiring(tokens.get("expiry_date"), refresh_skew_seconds)
    if should_refresh:
        tokens = _refresh_qwen_cli_tokens(tokens)
    access_token = str(tokens.get("access_token", "") or "").strip()
    if not access_token:
        raise _qwen_err(f"Qwen OAuth access token missing. {_RERUN}", "qwen_access_token_missing")

    return {
        "provider": "qwen-oauth",
        "base_url": _qwen_base_url(),
        "api_key": access_token, "source": "qwen-cli", "expires_at_ms": tokens.get("expiry_date"),
        "auth_file": str(_qwen_cli_auth_path()),
    }


def get_qwen_auth_status() -> dict[str, Any]:
    from hermes_cli.auth import _qwen_cli_auth_path, resolve_qwen_runtime_credentials
    auth_path = _qwen_cli_auth_path()
    try:
        # Refresh-validate: otherwise stale CLI tokens read as "logged in" and break `hermes model`.
        creds = resolve_qwen_runtime_credentials(refresh_if_expiring=True)
        return {
            # Report the file the token actually came from, not the legacy one: the two carry different
            # plans, and telling the user to inspect the wrong file hides the real state.
            "logged_in": True, "auth_file": creds.get("auth_file") or str(auth_path),
            "source": creds.get("source"),
            "api_key": creds.get("api_key"), "expires_at_ms": creds.get("expires_at_ms"),
        }
    except AuthError as exc:
        subscription = _qwen_subscription_auth_path()
        return {
            "logged_in": False,
            "auth_file": str(subscription if subscription.exists() else auth_path),
            "error": str(exc),
        }
