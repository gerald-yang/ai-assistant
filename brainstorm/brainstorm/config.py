"""Settings: the shipped config.toml, with the person's own on top."""

import ipaddress
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

from .store import RESERVED, BoardError, check_name

SHIPPED = Path(__file__).resolve().parents[1] / "config.toml"
DEFAULT_EFFORT = "high"
SIGN_IN = ("always", "others", "never")  # others: devices that aren't the person's own
# The addresses Tailscale gives out.
TAILNET = tuple(map(ipaddress.ip_network, ("100.64.0.0/10", "fd7a:115c:a1e0::/48")))


@dataclass(frozen=True)
class Member:
    name: str
    argv: tuple
    effort: str = DEFAULT_EFFORT
    model: str | None = None
    effort_args: tuple = ()
    role: str = ""  # the chair's isn't a setting


@dataclass(frozen=True)
class Config:
    chair: Member
    seats: tuple
    max_rounds: int
    turn_timeout: float
    listen: tuple  # of (host, port); the host can be "tailscale"
    sign_in: str  # who has to: see SIGN_IN
    output_dir: Path
    role: str  # of the seats that don't have their own

    def pick(self, names):
        """The seats with these names, or all of them for None."""
        if names is None:
            return list(self.seats)
        known = {s.name: s for s in self.seats}
        if unknown := [n for n in names if n not in known]:
            raise BoardError(f"no seat {unknown[0]!r} in the config; seats: {', '.join(known)}")
        if not names:
            raise BoardError("a brainstorm needs at least one seat")
        return [known[n] for n in dict.fromkeys(names)]


def user_path():
    return Path(os.environ.get("BRAINSTORM_CONFIG") or "~/.config/brainstorm/config.toml").expanduser()


def load():
    data = _parse(SHIPPED)
    if user_path().exists():
        data |= _parse(user_path())
    try:
        return _config(data)
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        why = f"missing {e}" if isinstance(e, KeyError) else e
        raise BoardError(f"bad config ({user_path()}): {why}") from e


def _parse(path):
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as e:
        raise BoardError(f"{path}: {e}") from e


def _config(data):
    listen = data["api"]["listen"]
    listen = tuple(map(_address, [listen] if isinstance(listen, str) else listen))
    if not listen:
        raise ValueError("api.listen needs at least one address")
    sign_in = data["api"].get("sign_in", "always")
    if sign_in not in SIGN_IN:
        raise ValueError(f"api.sign_in must be one of {', '.join(SIGN_IN)}")
    if "role" in data["chair"]:
        raise ValueError("the chair can't have a role: it moderates")
    role = _role(data)
    chair, seats = _member(data["chair"]), tuple(_member({"role": role} | s) for s in data["seat"])
    names = [chair.name, *(s.name for s in seats)]
    if len(set(names)) != len(names) or RESERVED.intersection(names):
        raise ValueError(f"names must be unique and not {', '.join(sorted(RESERVED))}")
    if not seats:
        raise ValueError("at least one [[seat]] is needed")
    if type(data["max_rounds"]) is not int or data["max_rounds"] < 1:
        raise ValueError("max_rounds must be a whole number, 1 or more")
    if type(data["turn_timeout"]) not in (int, float) or not data["turn_timeout"] > 0:
        raise ValueError("turn_timeout must be a number of seconds above 0")
    output_dir = Path(data["output_dir"]).expanduser()
    if not output_dir.is_absolute():
        raise ValueError("output_dir must be a full path, or start with ~")
    return Config(chair, seats, data["max_rounds"], data["turn_timeout"], listen, sign_in, output_dir, role)


def _role(data):
    if not isinstance(data["role"], str):
        raise ValueError("role must be text" + (f" for {data['name']}" if "name" in data else ""))
    return data["role"].strip()


def _address(text):
    host, _, port = text.rpartition(":")
    host = host.strip("[]")
    if host != "tailscale":
        ip = ipaddress.ip_address(host)
        if not ip.is_loopback and not any(ip in network for network in TAILNET):
            raise ValueError(f"api.listen can't be {text}: only this computer (127.0.0.1:8020) "
                             "and Tailscale (tailscale:8020) are allowed")
    return host, int(port)


def _member(data):
    if unknown := data.keys() - {"name", "argv", "effort", "model", "effort_args", "role"}:
        raise ValueError(f"unknown setting {sorted(unknown)[0]!r} for {data.get('name')}")
    argv = data["argv"]
    if not isinstance(argv, list) or not argv or not all(isinstance(a, str) for a in argv):
        raise ValueError(f"argv of {data['name']} must be a list of strings")
    effort_args = data.get("effort_args", [])
    if not isinstance(effort_args, list) or not all(isinstance(a, str) for a in effort_args):
        raise ValueError(f"effort_args of {data['name']} must be a list of strings")
    member = Member(check_name(data["name"], "seat name"), tuple(argv),
                    data.get("effort", DEFAULT_EFFORT), data.get("model"), tuple(effort_args),
                    _role(data) if "role" in data else "")
    if not isinstance(member.effort, str) or not isinstance(member.model, str | None):
        raise ValueError(f"effort and model of {member.name} must be text")
    return member
