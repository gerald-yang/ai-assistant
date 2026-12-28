"""How a browser signs in: a link that works once, then a cookie.

The cookie is signed with the server's token, so nothing has to be stored, and
it outlives a restart. Deleting the token file signs every browser out.
"""

import hashlib
import hmac
import secrets
import time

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
