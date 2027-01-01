"""Thread-safe, turn-scoped input mailbox. Only the worker edits context."""

import threading


class SteerInbox:
    def __init__(self, turn_id, notify):
        self.turn_id = turn_id
        self._notify = notify
        self._lock = threading.Lock()
        self._open = True
        self._pending = []
        self._requests = {}
        self._pending_event = threading.Event()
        self._listeners = set()

    def has_pending(self) -> bool:
        return self._pending_event.is_set()

    def wait_pending(self, timeout: float | None = None) -> bool:
        return self._pending_event.wait(timeout)

    def subscribe(self, callback):
        fire_now = False
        with self._lock:
            self._listeners.add(callback)
            fire_now = bool(self._pending)
        if fire_now:
            try:
                callback()
            except Exception:
                pass

        def unsubscribe():
            with self._lock:
                self._listeners.discard(callback)

        return unsubscribe

    def accept(self, turn_id, request_id, text):
        listeners = ()
        with self._lock:
            if turn_id != self.turn_id:
                return {"accepted": False, "reason": "turn_mismatch"}
            if request_id in self._requests:
                if self._requests[request_id] != text:
                    return {"accepted": False, "reason": "request_mismatch"}
                return {"accepted": True}
            if not self._open:
                return {"accepted": False, "reason": "ended"}
            self._requests[request_id] = text
            self._pending.append((request_id, text))
            self._pending_event.set()
            listeners = tuple(self._listeners)
        for callback in listeners:
            try:
                callback()
            except Exception:
                pass
        return {"accepted": True}

    def take(self):
        with self._lock:
            pending, self._pending = self._pending, []
            self._pending_event.clear()
            return pending

    def finish_if_empty(self):
        """Atomically close admission, or allow another model request."""
        with self._lock:
            if self._pending:
                return False
            self._open = False
            return True

    def consumed(self, request_id, message, prior, assistant):
        self._notify(request_id, "consumed", message, prior, assistant)

    def unconsumed(self, request_id):
        self._notify(request_id, "unconsumed")

    def close(self):
        with self._lock:
            self._open = False
            pending, self._pending = self._pending, []
            self._pending_event.clear()
            self._listeners.clear()
        for request_id, _ in pending:
            self.unconsumed(request_id)
