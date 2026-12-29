"""Structured, credential-safe warnings for Lab workers and the Manager."""
import json
import re
import sys

from .redact import sanitize


def safe_detail(problem):
    """Discard untrusted remote bodies before logging, persisting or wrapping an error."""
    from .lab_http import RemoteError

    # RemoteError text includes the untrusted response body, even on a retry.
    if isinstance(problem, RemoteError):
        status = problem.status
        return f"HTTP {status}" if isinstance(status, int) and 100 <= status <= 599 else "mailbox request failed"

    # Wrapped errors can still include whole header lines. Filter before truncation.
    detail = re.sub(r"""(?i)\b(?:proxy-)?authorization["']?\s*[:=][^\r\n]*""", "<redacted>", str(problem))
    detail = re.sub(r"(?i)(https?://)[^/\s@]+@", r"\1<redacted>@", detail)
    detail = re.sub(r"""(?i)(?:\bbearer\s+|(?:\b|_)(?:token|password|api[_-]key|secret)["']?\s*[:=]\s*)"""
                    r"""(?:"[^"]*"|'[^']*'|[^\s&,;]+)""", "<redacted>", detail)
    return " ".join(sanitize(detail, encoding_errors="replace").split())[:240]


def warn(operation, problem, *, previous=None, **context):
    """Return the same safe diagnostic for state and stderr. Suppress unchanged retries."""
    error = safe_detail(problem)
    if isinstance(problem, BaseException):
        error = f"{type(problem).__name__}: {error}"
    if error != previous:
        print(json.dumps(dict(level="warning", operation=operation, error=error,
                              **sanitize(context, encoding_errors="replace"))), file=sys.stderr)
    return error
