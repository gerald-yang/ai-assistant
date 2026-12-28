"""Who may use the web board.

A browser signs in with a link that works once, and then has a cookie. The
person's own devices on Tailscale can be let in without that.

The cookie is signed with the server's token, so nothing has to be stored, and
it outlives a restart. Deleting the token file signs every browser out.
"""

import hashlib
import hmac
import ipaddress
import json
import secrets
import subprocess
import threading
import time

from .config import TAILNET

LINK_LASTS = 5 * 60
COOKIE_LASTS = 90 * 24 * 3600


class SignIn:
    def __init__(self, token, clock=time.time):
        self.token = token
        self.clock = clock
        self.codes = {}  # code -> when it stops working
        # Browsers share cookies between ports, so two servers need two names.
        self.cookie_name = "brainstorm_" + self._sign("name")[:8]

    def _sign(self, text):
        return hmac.new(self.token.encode(), f"web:{text}".encode(), hashlib.sha256).hexdigest()

    def code(self):
        now = self.clock()
        self.codes = {c: end for c, end in self.codes.items() if end > now}
        code = secrets.token_urlsafe(16)
        self.codes[code] = now + LINK_LASTS
        return code

    def redeem(self, code):
        """The cookie for a code that is still good, or None. A code works once."""
        if self.codes.pop(code, 0) <= self.clock():
            return None
        end = str(int(self.clock()) + COOKIE_LASTS)
        return f"{end}.{self._sign(end)}"

    def valid(self, cookie):
        end, _, signature = (cookie or "").partition(".")
        return (hmac.compare_digest(signature.encode(), self._sign(end).encode())
                and int(end) > self.clock())


def needs_no_sign_in(rule, address, devices):
    """What `sign_in` in the config means for a browser at this address."""
    ip = ipaddress.ip_address(address)
    if rule == "always":
        return False
    if ip.is_loopback:
        return True
    # The Wi-Fi's other computers may find a way to a Tailscale address too.
    return any(ip in network for network in TAILNET) and (rule == "never" or address in devices)


class Devices:
    """Which addresses are this person's own devices, as Tailscale says."""

    FRESH = 60  # seconds

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.lock = threading.Lock()
        self.own = frozenset()
        self.looked = None

    def __contains__(self, address):
        with self.lock:
            if self.looked is None or self.clock() - self.looked > self.FRESH:
                self.own = self._look()
                self.looked = self.clock()
            return address in self.own

    @staticmethod
    def _look():
        """Empty if Tailscale can't say; then everyone has to sign in."""
        try:
            done = subprocess.run(["tailscale", "status", "--json"], capture_output=True, text=True,
                                  timeout=5, check=True)
            status = json.loads(done.stdout)
            me = status["Self"]["UserID"]
            # A tagged device belongs to its tag, and not to a person.
            return frozenset(ip for device in [status["Self"], *(status.get("Peer") or {}).values()]
                             if device["UserID"] == me and not device.get("Tags")
                             for ip in device.get("TailscaleIPs") or [])
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
            return frozenset()
