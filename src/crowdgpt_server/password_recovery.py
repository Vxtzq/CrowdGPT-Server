"""Mail delivery and the browser page for coordinator account recovery."""

import secrets
import smtplib
import ssl
from dataclasses import dataclass, field
from email.errors import HeaderParseError
from email.headerregistry import Address
from email.message import EmailMessage
from pathlib import Path
from urllib.parse import urlsplit

from fastapi.responses import HTMLResponse

RESET_PATH = "/auth/reset-password"
RESET_MINUTES = 30
RESET_SECONDS = RESET_MINUTES * 60
_PAGE = Path(__file__).with_name("password_recovery.html")


def mailbox(value):
    """Parse a single SMTP mailbox from a registration or configuration value."""
    if not isinstance(value, str) or not 0 < len(value) <= 254:
        return None
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        return None
    try:
        address = Address(addr_spec=value)
    except (ValueError, HeaderParseError):
        return None
    return address if address.username and address.domain else None


@dataclass(frozen=True)
class ResetMailer:
    public_url: str
    host: str
    port: int
    sender: Address
    username: str
    password: str = field(repr=False)

    @classmethod
    def from_env(cls, env):
        host = env.get("CROWDGPT_SMTP_HOST", "").strip()
        if not host:
            return None
        public_url = env.get("CROWDGPT_PUBLIC_URL", "").strip().rstrip("/")
        url = urlsplit(public_url)
        if (url.scheme != "https" or not url.hostname or url.port == 0 or url.username is not None
                or "?" in public_url or "#" in public_url or "\\" in public_url
                or any(char.isspace() for char in public_url)):
            raise ValueError("CROWDGPT_PUBLIC_URL must be a public HTTPS base URL")
        port = int(env.get("CROWDGPT_SMTP_PORT") or "587")
        sender = mailbox(env.get("CROWDGPT_SMTP_FROM", "").strip())
        username = env.get("CROWDGPT_SMTP_USERNAME", "")
        password = env.get("CROWDGPT_SMTP_PASSWORD", "")
        if not sender or not 1 <= port <= 65535 or bool(username) != bool(password):
            raise ValueError("Invalid SMTP configuration")
        return cls(public_url, host, port, sender, username, password)

    def send(self, recipient: Address, token: str):
        message = EmailMessage()
        message["From"] = self.sender
        message["To"] = recipient
        message["Subject"] = "Reset your CrowdGPT password"
        link = f"{self.public_url}{RESET_PATH}#token={token}"
        message.set_content(
            "Open this link to choose a new CrowdGPT password:\n\n"
            f"{link}\n\n"
            f"The link expires in {RESET_MINUTES} minutes and can be used once.\n"
            "If you did not request a password reset, you can ignore this message.\n",
            cte="quoted-printable",
        )
        context = ssl.create_default_context()
        if self.port == 465:
            connection = smtplib.SMTP_SSL(self.host, self.port, timeout=10, context=context)
        else:
            connection = smtplib.SMTP(self.host, self.port, timeout=10)
        with connection as smtp:
            if self.port != 465:
                smtp.starttls(context=context)
            if self.username:
                smtp.login(self.username, self.password)
            smtp.send_message(message, from_addr=self.sender.addr_spec, to_addrs=[recipient.addr_spec])


def recovery_page(enabled, mail_enabled=None, min_length=8):
    if mail_enabled is None:
        mail_enabled = enabled
    nonce = secrets.token_urlsafe(18)
    html = (_PAGE.read_text(encoding="utf-8")
            .replace("__NONCE__", nonce)
            .replace("__ENABLED__", "true" if enabled else "false")
            .replace("__MAIL_ENABLED__", "true" if mail_enabled else "false")
            .replace("__PASSWORD_MIN__", str(int(min_length)))
            .replace("__RESET_MINUTES__", str(RESET_MINUTES)))
    return HTMLResponse(html, headers={
        "Cache-Control": "no-store",
        "Referrer-Policy": "no-referrer",
        "X-Content-Type-Options": "nosniff",
        "Content-Security-Policy": (
            f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'; "
            "connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'"
        ),
    })
