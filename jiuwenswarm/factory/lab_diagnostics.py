"""Structured, credential-safe warnings for Lab workers and the Manager."""
import json
import re
import sys

from .redact import sanitize


def warn(operation, problem, *, previous=None, **context):
    """Return the same safe diagnostic for state and stderr. Suppress unchanged retries."""
    # Cover short, quoted credentials and URL userinfo as well as the standard
    # Factory redactions. Truncate only after sanitizing the whole message.
    detail = re.sub(r"(?i)(https?://)[^/\s@]+@", r"\1<redacted>@", str(problem))
    detail = re.sub(r"""(?i)(?:\bbearer\s+|(?:\b|_)(?:token|password|api[_-]key|secret)["']?\s*[:=]\s*)"""
                    r"""(?:"[^"]*"|'[^']*'|[^\s&,;]+)""", "<redacted>", detail)
    error = " ".join(sanitize(detail, encoding_errors="replace").split())[:240]
    if isinstance(problem, BaseException):
        error = f"{type(problem).__name__}: {error}"
    if error != previous:
        print(json.dumps(dict(level="warning", operation=operation, error=error,
                              **sanitize(context, encoding_errors="replace"))), file=sys.stderr)
    return error
