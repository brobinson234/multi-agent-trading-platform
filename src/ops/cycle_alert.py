# Portfolio excerpt — strategy-specific values redacted.
"""
cycle_alert.py — minimal, dependency-free failure alerter for unattended runs.

`send_failure_alert(stage, exc, run_ts)` sends a plain-text traceback email so a
mid-cycle failure (which never reaches the normal report email) produces an
active signal. It depends on NOTHING the cycle produces: no alloc CSVs, no
ledger, no review JSON — just the SMTP transport. It MUST NEVER raise (a raising
alerter could mask the original error), so its own send is wrapped and falls
back to stderr.

Credentials are read from the environment only (REPORT_GMAIL_USER /
REPORT_GMAIL_APP_PASSWORD) and the recipient defaults to REPORT_TO. In the
portfolio excerpt the SMTP send is shown as an in-module helper rather than a
cross-project import.

Usage:
    python -m algo3.ops.cycle_alert --dry-run     # writes ops/out/alert_SELFTEST.eml
    python -m algo3.ops.cycle_alert               # sends one real self-test email
"""
from __future__ import annotations

import os
import smtplib
import sys
import traceback
from email.message import EmailMessage
from pathlib import Path

# Output dir for dry-run .eml artifacts. Relative to this module so the excerpt
# carries no absolute, machine-specific paths.
OPS_OUT = Path(__file__).resolve().parent / "out"

# Default alert recipient. Override via the REPORT_TO env var.
DEFAULT_REPORT_TO = "user@example.com"

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _have_creds() -> bool:
    """Return True iff both SMTP env vars are set.

    Credentials are env-only in this excerpt — no on-disk secrets file and no
    cross-project config fallback. Lets the alerter work standalone (e.g. an
    acceptance test that never started the orchestrator)."""
    return bool(os.getenv("REPORT_GMAIL_USER") and os.getenv("REPORT_GMAIL_APP_PASSWORD"))


def _build_message(subject: str, body: str, to_addr: str) -> EmailMessage:
    """Build a minimal plain-text message. From header is the sender env var."""
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = os.environ.get("REPORT_GMAIL_USER", "algo-alert@local")
    msg["To"] = to_addr
    msg.set_content(body)
    return msg


def _smtp_send(msg: EmailMessage) -> None:
    """Send via Gmail SMTP over TLS using env-provided app credentials."""
    user = os.environ["REPORT_GMAIL_USER"]
    password = os.environ["REPORT_GMAIL_APP_PASSWORD"]
    with smtplib.SMTP("smtp.gmail.com", 587) as s:
        s.starttls()
        s.login(user, password)
        s.send_message(msg)


def send_failure_alert(stage: str, exc: Exception, run_ts: str, *, dry_run: bool = False) -> None:
    """Email a plain-text failure alert. Never raises."""
    try:
        subject = f"[ALGO FAILED] {stage} @ {run_ts}"
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        body = (
            f"Stage: {stage}\n"
            f"Run timestamp: {run_ts}\n"
            f"Error: {exc!r}\n\n"
            f"Traceback:\n{tb}\n"
        )

        have_creds = _have_creds()
        if not dry_run and not have_creds:
            print(f"[cycle_alert] CANNOT SEND (creds missing). Alert was:\n{subject}\n{body}",
                  file=sys.stderr)
            return

        to_addr = os.environ.get("REPORT_TO", DEFAULT_REPORT_TO)
        msg = _build_message(subject, body, to_addr)

        if dry_run:
            OPS_OUT.mkdir(parents=True, exist_ok=True)
            out = OPS_OUT / f"alert_{stage}.eml"
            out.write_bytes(msg.as_bytes())
            print(f"[cycle_alert] DRY-RUN wrote {out}")
            return

        _smtp_send(msg)
        print(f"[cycle_alert] failure alert sent: {subject}")
    except Exception as send_err:  # noqa: BLE001 — the alerter must NEVER raise
        print(f"[cycle_alert] ALERT SEND FAILED ({send_err!r}); "
              f"original stage={stage!r} exc={exc!r}", file=sys.stderr)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="Write a .eml instead of sending.")
    args = ap.parse_args()
    try:
        raise RuntimeError("cycle_alert self-test")
    except RuntimeError as _e:
        send_failure_alert("SELFTEST", _e, "<selftest-ts>", dry_run=args.dry_run)