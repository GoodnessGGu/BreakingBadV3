"""
copiers/base_copier.py - Base interface for modular channel copiers
"""

import abc
import logging
from typing import Dict, Any, Optional, Callable

logger = logging.getLogger("BaseCopier")

class BaseCopier(abc.ABC):
    def __init__(self, name: str, channel_id: int, enabled: bool = True):
        self.name = name
        self.channel_id = int(channel_id)
        self.is_enabled = enabled
        self.notify_cb: Optional[Callable] = None
        self.notify_photo_cb: Optional[Callable] = None
        self.approval_cb: Optional[Callable] = None

    def set_notification_callback(self, cb: Callable):
        self.notify_cb = cb

    def set_photo_notification_callback(self, cb: Callable):
        self.notify_photo_cb = cb

    def set_approval_callback(self, cb: Callable):
        self.approval_cb = cb

    async def check_execution_approval(self, summary: str, execute_fn: Callable) -> bool:
        """
        Notify about picked-up signal and either auto-approve (returns True)
        or queue for manual user approval via Telegram buttons (returns False).
        """
        if not self.approval_cb:
            return True
        try:
            return bool(await self.approval_cb(self.name, summary, execute_fn))
        except Exception as e:
            logger.warning(f"[{self.name}] Approval callback error (failing open): {e}")
            return True

    async def notify(self, message: str):
        if self.notify_cb:
            try:
                await self.notify_cb(message)
            except Exception as e:
                logger.warning(f"[{self.name}] Notification error: {e}")

    async def notify_photo(self, photo_bytes: Optional[bytes], caption: str = ""):
        if photo_bytes and self.notify_photo_cb:
            try:
                await self.notify_photo_cb(photo_bytes, caption)
                return
            except Exception as e:
                logger.warning(f"[{self.name}] Photo notification error: {e}")
        if caption:
            await self.notify(caption)

    def enable(self):
        self.is_enabled = True
        logger.info(f"🟢 [{self.name}] Enabled")

    def disable(self):
        self.is_enabled = False
        logger.info(f"🔴 [{self.name}] Disabled")

    def toggle(self) -> bool:
        self.is_enabled = not self.is_enabled
        logger.info(f"🔄 [{self.name}] Toggled -> {'ENABLED' if self.is_enabled else 'DISABLED'}")
        return self.is_enabled

    @abc.abstractmethod
    async def handle_message(self, text: str, message_id: int, event: Any = None, msg_date: Any = None, is_startup_scan: bool = False):
        """Process incoming message from the channel."""
        pass

    @abc.abstractmethod
    def get_status(self) -> Dict[str, Any]:
        """Return status dictionary for UI/dashboard."""
        pass
