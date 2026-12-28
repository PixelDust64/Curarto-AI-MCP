"""Detecção de bloqueios, rate-limit, cookies expirados e CAPTCHA/checkpoints.

Regra inegociável: NUNCA tenta resolver ou contornar CAPTCHA/desafios anti-bot.
Quando detectado, pausa a plataforma e notifica o usuário para autenticar/verificar
no próprio navegador e atualizar os cookies.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

CAPTCHA_PATTERNS = [
    re.compile(r"captcha|recaptcha|hcaptcha|turnstile|arkose|funcaptcha", re.I),
    re.compile(r"challenge_required|checkpoint_required|verify you are human", re.I),
    re.compile(r"account_locked|unlock your account|security check", re.I),
    re.compile(r"cloudflare.*(challenge|attention required)", re.I),
]

AUTH_PATTERNS = [
    re.compile(r"\b401\b|unauthorized|login_required|authentication required", re.I),
    re.compile(r"please log in|must be logged in|cookies?.*(expired|invalid)", re.I),
    re.compile(r"guest token|not authorized to view|nsfw.*login", re.I),
]

RATE_LIMIT_PATTERNS = [
    re.compile(r"\b429\b|too many requests|rate[- ]limit", re.I),
    re.compile(r"please wait a few minutes before you try again", re.I),
]

FORBIDDEN_PATTERNS = [
    re.compile(r"\b403\b|forbidden|access denied|ip.*blocked", re.I),
]

NOT_FOUND_PATTERNS = [
    re.compile(r"\b404\b|not found|user not found|account suspended|page doesn't exist", re.I),
]


@dataclass
class FailureDiagnosis:
    kind: str            # captcha | auth | rate_limit | forbidden | not_found | transient | unknown
    pause_platform: bool
    rotate_credential: bool
    retryable: bool
    summary: str


def diagnose_output(output_text: str, returncode: int = 1) -> FailureDiagnosis:
    tail = "\n".join(output_text.strip().splitlines()[-40:])
    last_line = (output_text.strip().splitlines()[-1] if output_text.strip() else f"exit code {returncode}")[:280]

    for pat in CAPTCHA_PATTERNS:
        if pat.search(tail):
            return FailureDiagnosis(
                kind="captcha",
                pause_platform=True,
                rotate_credential=False,
                retryable=False,
                summary=(
                    "CAPTCHA or security checkpoint detected by platform. "
                    "Platform paused: complete verification in your browser, "
                    f"update cookies, and resume. ({last_line})"
                ),
            )

    for pat in RATE_LIMIT_PATTERNS:
        if pat.search(tail):
            return FailureDiagnosis(
                kind="rate_limit",
                pause_platform=False,
                rotate_credential=False,
                retryable=True,
                summary=f"Rate-limit (HTTP 429) reached — waiting random cooldown before resuming. ({last_line})",
            )

    for pat in AUTH_PATTERNS:
        if pat.search(tail):
            return FailureDiagnosis(
                kind="auth",
                pause_platform=False,
                rotate_credential=True,
                retryable=True,
                summary=f"Authentication required or expired cookie. ({last_line})",
            )

    for pat in NOT_FOUND_PATTERNS:
        if pat.search(tail):
            return FailureDiagnosis(
                kind="not_found",
                pause_platform=False,
                rotate_credential=False,
                retryable=False,
                summary=f"Content or profile not found / removed (404). ({last_line})",
            )

    for pat in FORBIDDEN_PATTERNS:
        if pat.search(tail):
            return FailureDiagnosis(
                kind="forbidden",
                pause_platform=False,
                rotate_credential=True,
                retryable=True,
                summary=f"Access denied (HTTP 403) — verify cookies or wait for cooldown. ({last_line})",
            )

    return FailureDiagnosis(
        kind="transient",
        pause_platform=False,
        rotate_credential=False,
        retryable=True,
        summary=last_line,
    )
