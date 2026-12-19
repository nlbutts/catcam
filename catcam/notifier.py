"""Pluggable notification backends.

The monitor loop calls :meth:`Notifier.send` and must never block on it, so
implementations dispatch in the background and only log failures.
"""

from __future__ import annotations

import json
import logging
import threading
import urllib.request
from typing import Any

from .config import NotificationSettings

LOGGER = logging.getLogger(__name__)


class Notifier:
    """Base class. ``send`` must be non-blocking and must not raise."""

    def send(self, title: str, message: str, **fields: Any) -> None:
        raise NotImplementedError


class NullNotifier(Notifier):
    def send(self, title: str, message: str, **fields: Any) -> None:
        LOGGER.info("notification (disabled): %s — %s", title, message)


class HomeAssistantNotifier(Notifier):
    """POSTs a JSON event to a Home Assistant webhook URL.

    The receiving automation gets the payload as ``trigger.json`` with keys:
    ``title``, ``message``, ``event``, plus whatever ``fields`` are passed.
    """

    def __init__(self, url: str, timeout: float = 5.0) -> None:
        self._url = url
        self._timeout = timeout

    def send(self, title: str, message: str, **fields: Any) -> None:
        payload = {"title": title, "message": message, **fields}
        threading.Thread(
            target=self._post, args=(payload,), name="notifier", daemon=True
        ).start()

    def _post(self, payload: dict[str, Any]) -> None:
        try:
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                self._url,
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                if resp.status >= 300:
                    body = resp.read(200).decode("utf-8", "replace")
                    LOGGER.warning(
                        "HA webhook returned %s: %s", resp.status, body
                    )
                else:
                    LOGGER.info(
                        "notification sent to Home Assistant: %s",
                        payload.get("message"),
                    )
        except Exception:
            LOGGER.error(
                "failed to notify Home Assistant webhook %s",
                self._url,
                exc_info=True,
            )


def build_notifier(cfg: NotificationSettings) -> Notifier:
    ntype = (cfg.type or "none").strip().lower()
    if ntype in ("none", "", "disabled"):
        LOGGER.info("notifications disabled (notification.type=none)")
        return NullNotifier()
    if ntype in ("homeassistant", "ha"):
        if not cfg.url:
            LOGGER.error(
                "notification.type=homeassistant but url is empty; "
                "notifications disabled"
            )
            return NullNotifier()
        LOGGER.info("notifications via Home Assistant webhook: %s", cfg.url)
        return HomeAssistantNotifier(cfg.url)
    LOGGER.error("unknown notification type %r; notifications disabled", ntype)
    return NullNotifier()