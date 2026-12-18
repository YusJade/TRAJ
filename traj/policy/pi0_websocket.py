"""OpenPi WebSocket client adapter for single-arm Pi0 inference (`ws://host:port`)."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Dict, Optional
import numpy as np

from .base import SingleArmPolicy, encode_pi0_droid_obs

logger = logging.getLogger(__name__)


def pack_msgpack_numpy(obj: Any) -> bytes:
    """Msgpack serializer compatible with `openpi_client.msgpack_numpy`."""
    import msgpack

    def _default(x: Any) -> Any:
        if isinstance(x, np.ndarray):
            return {
                b"__ndarray__": True,
                b"data": x.tobytes(),
                b"dtype": x.dtype.str,
                b"shape": x.shape,
            }
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(f"Cannot serialize type {type(x)}")

    return msgpack.packb(obj, default=_default, use_bin_type=True)


def unpack_msgpack_numpy(raw: bytes) -> Any:
    import msgpack

    def _object_hook(d: dict) -> Any:
        if b"__ndarray__" in d or "__ndarray__" in d:
            data = d.get(b"data") if b"data" in d else d["data"]
            dtype = d.get(b"dtype") if b"dtype" in d else d["dtype"]
            shape = d.get(b"shape") if b"shape" in d else d["shape"]
            if isinstance(dtype, bytes):
                dtype = dtype.decode("utf-8")
            return np.frombuffer(data, dtype=np.dtype(dtype)).reshape(shape).copy()
        return d

    return msgpack.unpackb(raw, object_hook=_object_hook, raw=False)


class _FallbackMsgpackWsClient:
    """Lightweight synchronous WebSocket msgpack client matching `openpi_client` wire protocol."""

    def __init__(self, host: str, port: int, timeout_s: float = 30.0) -> None:
        from websockets.sync.client import connect

        self._uri = f"ws://{host}:{port}"
        self._timeout_s = timeout_s
        self._conn_cm = connect(self._uri, open_timeout=timeout_s, max_size=None)
        self._ws = self._conn_cm.__enter__()
        self.server_metadata = unpack_msgpack_numpy(self._ws.recv(timeout=timeout_s))

    def infer(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        self._ws.send(pack_msgpack_numpy(obs))
        resp = self._ws.recv(timeout=self._timeout_s)
        if isinstance(resp, str):
            raise RuntimeError(f"Remote OpenPi server error: {resp}")
        return unpack_msgpack_numpy(resp)

    def close(self) -> None:
        try:
            self._conn_cm.__exit__(None, None, None)
        except Exception:
            pass


class Pi0WebsocketPolicy(SingleArmPolicy):
    """Remote Pi0 single-arm policy communicating with OpenPi `serve_policy.py` over WebSocket."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8000,
        timeout_s: float = 30.0,
        action_horizon_exec: int = 8,
        value_token: Optional[float] = 1.0,
        lazy_connect: bool = True,
    ) -> None:
        super().__init__(
            name="pi0_websocket",
            action_horizon_exec=action_horizon_exec,
            value_token=value_token,
        )
        self.host = str(host)
        self.port = int(port)
        self.timeout_s = float(timeout_s)
        self._client: Any = None
        if not lazy_connect:
            self._client = self._connect()

    def _connect(self) -> Any:
        try:
            from openpi_client import websocket_client_policy  # type: ignore

            return websocket_client_policy.WebsocketClientPolicy(host=self.host, port=self.port)
        except ImportError:
            sibling = (
                Path(__file__).resolve().parents[3]
                / "FR_Bench"
                / "policy"
                / "pi0"
                / "packages"
                / "openpi-client"
                / "src"
            )
            if sibling.is_dir() and str(sibling) not in sys.path:
                sys.path.insert(0, str(sibling))
                try:
                    from openpi_client import websocket_client_policy  # type: ignore

                    return websocket_client_policy.WebsocketClientPolicy(host=self.host, port=self.port)
                except ImportError:
                    pass
        return _FallbackMsgpackWsClient(host=self.host, port=self.port, timeout_s=self.timeout_s)

    @staticmethod
    def _is_disconnect_error(err: Exception) -> bool:
        msg = str(err).lower()
        return (
            isinstance(err, TimeoutError)
            or "keepalive ping timeout" in msg
            or "connection closed" in msg
            or "connectionclosed" in msg
            or "no close frame" in msg
        )

    def infer_action_chunk(self, obs: Dict[str, Any]) -> np.ndarray:
        if self._client is None:
            self._client = self._connect()

        payload = encode_pi0_droid_obs(obs, instruction=self.instruction, value_token=self.value_token)
        try:
            res = self._client.infer(payload)
        except Exception as exc:
            if not self._is_disconnect_error(exc):
                raise
            logger.warning("[Pi0WebsocketPolicy] Disconnected (%s); reconnecting once...", exc)
            self._client = self._connect()
            res = self._client.infer(payload)

        actions = res["actions"] if isinstance(res, dict) and "actions" in res else res
        arr = np.asarray(actions, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.shape[-1] < 8:
            raise ValueError(f"Expected Pi0 action_dim >= 8 for single-arm qpos, got shape {arr.shape}.")
        return arr[:, :8]
