# Modified by Hygon Information Technology Co., Ltd., 2026.

"""KVServe LC and Original MixHQ for the HCU Mooncake P/D transport."""

from concurrent.futures import ThreadPoolExecutor
import ctypes
import hashlib
import json
import logging
import os
from queue import SimpleQueue
import socket
import struct
import threading
import time
import uuid
from pathlib import Path

import msgspec
import torch
import zmq

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.utils.network import NetworkAddress

from qwen_qsa_replica import ENABLED as QSA_DEDUP

from qwen_kv_tune import FRAME_FULL, FRAME_OVERLAP, FRAME_SMALL, RESTORE_FENCE, active

logger = logging.getLogger(__name__)
REGISTRATION = b"KVSERVE_LC_V1"
READY = b"KVSERVE_LC_READY"
ACK = b"KVSERVE_LC_ACK"
ALGORITHM = "TUPL8_1 BIT_8 RZE_2"
PIPELINE = os.environ.get("QWEN_PD_LC_PIPELINE", "off")
TRACE_FRAME = os.environ.get("QWEN_PD_LC_TRACE") == "1"

def _digest(value):
    return hashlib.sha256(value.cpu().numpy().tobytes()).hexdigest()
_reserved = {}


def prepare_runtime(kvc):
    """Charge the fixed codec buffers against the KV memory budget."""
    path = os.environ.get("SGLANG_KVSERVE_CONFIG")
    if not path or kvc.is_draft_worker or kvc.gpu_id in _reserved:
        return
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("SGLANG_KVSERVE_CONFIG must contain a JSON object")
    enabled = config.get("enable-compression-pipeline", False)
    if type(enabled) is not bool:
        raise ValueError("enable-compression-pipeline must be a boolean")
    if not enabled:
        return
    if set(config) - {
        "enable-compression-pipeline",
        "chunk_bytes",
        "profile",
        "head_mask_path",
        "verify_tail",
    }:
        raise ValueError("Unknown KVServe profile setting")
    profile = config.get("profile", "lossless")
    if profile not in ("lossless", "original-mixhq-lc"):
        raise ValueError("Unknown KVServe profile")
    from sglang.srt.runtime_context import get_disagg, get_memory

    disagg = get_disagg()
    if (
        disagg.disaggregation_mode not in ("prefill", "decode")
        or disagg.disaggregation_transfer_backend != "mooncake"
    ):
        raise ValueError("KVServe requires Mooncake P/D disaggregation")
    if (
        torch.version.hip is None
        or kvc.use_mla_backend
        or kvc.is_hybrid_swa
        or kvc.ps.pp_size != 1
        or kvc.ps.attn_cp_size != 1
        or kvc.ps.attn_dcp_size != 1
        or kvc.server_args.enable_hisparse
        or get_memory().enable_unified_memory
    ):
        raise ValueError("KVServe requires a HCU MHA pool with PP1 and CP1")
    if kvc.mambaish_config is not None:
        from sglang.srt.layers.attention.qsa.config import parse_qsa_profile

        if parse_qsa_profile(kvc.model_config.hf_text_config) is not None:
            raise ValueError(
                "This SGLang release cannot transfer QSA index state in P/D"
            )
    chunk_bytes = config.get("chunk_bytes", 16 * 1024**2)
    if type(chunk_bytes) is not int or not 0 < chunk_bytes <= 64 * 1024**2:
        raise ValueError("KVServe chunk_bytes must be in [1, 67108864]")
    mask = None
    verify_tail = config.get("verify_tail", False)
    if type(verify_tail) is not bool:
        raise ValueError("KVServe verify_tail must be a boolean")
    if profile == "original-mixhq-lc":
        if (
            kvc.ps.attn_tp_size != 1
            or kvc.kv_cache_dtype != torch.bfloat16
            or disagg.disaggregation_decode_enable_radix_cache
        ):
            raise ValueError(
                "Original MixHQ requires BF16 TP1 without decode prefix reuse"
            )
        path = config.get("head_mask_path")
        if not path:
            raise ValueError("Original MixHQ requires a model-specific head_mask_path")
        mask = json.loads(Path(path).read_text(encoding="utf-8"))
        if (
            not isinstance(mask, list)
            or not mask
            or any(
                not isinstance(row, list)
                or not row
                or any(type(x) is not bool for x in row)
                for row in mask
            )
        ):
            raise ValueError("Invalid MixHQ head mask")
    elif "head_mask_path" in config or verify_tail:
        raise ValueError(
            "KVServe head masks and tail verification require Original MixHQ"
        )
    runtime = LCBuffers(kvc.gpu_id, chunk_bytes)
    runtime.mask = mask
    runtime.verify_tail = verify_tail
    _reserved[kvc.gpu_id] = runtime


def take_runtime(gpu_id):
    return _reserved.pop(gpu_id, None)


class LCBuffers:
    """Bind the legacy GPU LC ABI used by the HCU Operator Kit."""

    def __init__(self, gpu_id, chunk_bytes):
        path = Path(
            os.environ.get(
                "KVSERVE_OLD_LC_META_PATH", "/opt/kvserve/lc_runtime_meta.json"
            )
        )
        meta = json.loads(path.read_text(encoding="utf-8"))
        library = Path(meta["library"])
        self.lib = ctypes.CDLL(str(library))
        self.chain = int(meta["algorithms"][ALGORITHM])
        encoder_path = os.environ.get("QWEN_PD_LC_ENCODE_LIB")
        encoder = Path(encoder_path) if encoder_path else library
        self.profile = (
            hashlib.sha256(library.read_bytes()).hexdigest(),
            hashlib.sha256(encoder.read_bytes()).hexdigest(),
            self.chain,
        )
        self.encoder_lib = ctypes.CDLL(str(encoder)) if encoder_path else self.lib
        self.lib.lc_max_compressed_size.argtypes = [ctypes.c_longlong]
        self.lib.lc_max_compressed_size.restype = ctypes.c_longlong
        self.encode_stream_abi = hasattr(self.encoder_lib, "lc_encode_device_stream")
        self.decode_stream_abi = hasattr(self.lib, "lc_decode_device_stream")
        self.encode_device = (self.encoder_lib.lc_encode_device_stream if self.encode_stream_abi
                              else self.encoder_lib.lc_encode_device)
        self.decode_device = (self.lib.lc_decode_device_stream if self.decode_stream_abi
                              else self.lib.lc_decode_device)
        for function, stream_abi in (
            (self.encode_device, self.encode_stream_abi), (self.decode_device, self.decode_stream_abi)
        ):
            function.argtypes = [
                ctypes.c_ulonglong,
                ctypes.c_void_p,
                ctypes.c_longlong,
                ctypes.c_void_p,
                ctypes.c_longlong,
                ctypes.POINTER(ctypes.c_longlong),
            ] + ([ctypes.c_void_p] if stream_abi else [])
            function.restype = ctypes.c_int
        bound = self.lib.lc_max_compressed_size(chunk_bytes)
        if bound < chunk_bytes:
            raise RuntimeError("Invalid KVServe LC output bound")
        self.device = torch.device("cuda", gpu_id)
        self.mask = None
        self.verify_tail = False
        self.raw = torch.empty(chunk_bytes, dtype=torch.uint8, device=self.device)
        self.wire = torch.empty(bound, dtype=torch.uint8, device=self.device)
        self.stream = torch.cuda.Stream(device=self.device)

    def _call(self, function, stream_abi, source, size, destination, capacity):
        written = ctypes.c_longlong()
        args = (self.chain, source.data_ptr(), size, destination.data_ptr(),
                capacity, ctypes.byref(written))
        if stream_abi:
            rc = function(*args, self.stream.cuda_stream)
            self.stream.synchronize()
        else:
            self.stream.synchronize()
            rc = function(*args)
            torch.cuda.synchronize(self.device)
        if rc or not 0 < written.value <= capacity:
            raise RuntimeError(
                f"KVServe LC {function.__name__}: rc={rc}, bytes={written.value}"
            )
        return written.value

    def encode(self, size):
        capacity = self.lib.lc_max_compressed_size(size)
        written = self._call(
            self.encode_device, self.encode_stream_abi, self.raw, size, self.wire, capacity
        )
        if written < size:
            return written, True
        self.wire[:size].copy_(self.raw[:size])
        self.stream.synchronize()
        return size, False

    def decode(self, size, expected_size, compressed):
        if compressed:
            # The legacy decoder uses the original byte count in the LC header.
            if size < 8 or int(self.wire[:8].view(torch.int64).item()) != expected_size:
                raise ValueError("Invalid KVServe LC header")
            written = self._call(
                self.decode_device, self.decode_stream_abi, self.wire, size, self.raw, expected_size
            )
            if written != expected_size:
                raise ValueError("Invalid KVServe LC decoded length")
            return self.raw
        return self.wire


class RestoreQueue:
    """One owner of the restore stream and its scratch buffers."""

    def __init__(self):
        self.items = SimpleQueue()
        self.thread = None

    def submit(self, fn, *args):
        if self.thread is None:
            self.thread = threading.Thread(target=self._run, name="kvserve-restore", daemon=True)
            self.thread.start()
        self.items.put((fn, args))

    def _run(self):
        while (item := self.items.get()) is not None:
            fn, args = item
            try:
                fn(*args)
            except Exception:
                logger.exception("KVServe restore worker failed")

    def shutdown(self):
        if self.thread is not None:
            self.items.put(None)
            self.thread.join()


class ExclusiveKVRestore(RestoreQueue):
    # Exactly one runtime, one device, one stream. Never share with the model.
    def __init__(self, runtime):
        super().__init__()
        self.runtime=runtime
        self.bound=runtime.stream
        self.scoped=0
        self.ready=threading.Event()
        self.thread=threading.Thread(target=self._run, name='kvserve-exclusive-r0', daemon=True)
        self.thread.start()
        if not self.ready.wait(10):
            self.items.put(None)
            raise RuntimeError('restore stream worker startup failed')

    def _run(self):
        with torch.cuda.device(self.runtime.device),torch.cuda.stream(self.bound):
            if torch.cuda.current_stream(self.runtime.device)!=self.bound:
                raise RuntimeError('wrong worker stream')
            self.ready.set()
            super()._run()

    def owns(self, runtime):
        if (self.runtime is runtime and runtime.stream is self.bound
            and threading.current_thread() is self.thread):
            if torch.cuda.current_stream(runtime.device)!=self.bound:
                raise RuntimeError('restore stream changed')
            self.scoped+=1
            return True
        return False

from contextlib import nullcontext as _noop_scope

class StreamControlInbox:
    """Receive one kind of KVServe control message on an isolated socket."""

    def __init__(self, adapter, tag, handler, label):
        self.ready = threading.Event()
        self.port = None
        self.failure = None
        self.adapter = adapter
        self.tag = tag
        self.handler = handler
        self.label = label
        self.worker = threading.Thread(target=self._receive, name=f"kvserve-{label}", daemon=True)
        self.worker.start()
        if not self.ready.wait(10):
            raise TimeoutError(f"KVServe {label} listener did not start")
        if self.failure is not None:
            raise RuntimeError(f"KVServe {label} listener could not bind") from self.failure

    def _receive(self):
        manager = self.adapter.manager
        try:
            address = NetworkAddress(manager.local_ip, 1)
            endpoint = address.to_tcp().rsplit(":", 1)[0]
            with manager._zmq_ctx.socket(zmq.PULL) as socket:
                if address.is_ipv6:
                    socket.setsockopt(zmq.IPV6, 1)
                self.port = socket.bind_to_random_port(endpoint)
                self.ready.set()
                while True:
                    frames = socket.recv_multipart()
                    if len(frames) != 2 or frames[0] != self.tag:
                        logger.warning("Ignoring unexpected message on KVServe %s listener", self.label)
                        continue
                    try:
                        self.handler(frames[1])
                    except (ValueError, TypeError, IndexError, zmq.ZMQError) as exc:
                        logger.warning("Ignoring invalid KVServe %s: %s", self.label, exc)
        except Exception as exc:
            self.failure = exc
            self.ready.set()
            logger.exception("KVServe %s listener stopped", self.label)


_READY_TCP_HEADER = struct.Struct("!I")
_READY_TCP_LIMIT = 64 * 1024


def _read_exact(sock, size):
    buffer = bytearray(size)
    view = memoryview(buffer)
    offset = 0
    while offset < size:
        received = sock.recv_into(view[offset:])
        if not received:
            if offset:
                raise EOFError("Truncated KVServe TCP READY frame")
            return None
        offset += received
    return buffer


class TcpReadyInbox:
    """Receive framed READY messages from the one registered Prefill rank."""

    def __init__(self, adapter):
        self.adapter = adapter
        address = NetworkAddress(adapter.manager.local_ip, 0)
        self.listener = socket.socket(address.family, socket.SOCK_STREAM)
        try:
            self.listener.bind(address.to_bind_tuple())
            self.listener.listen(4)
        except OSError:
            self.listener.close()
            raise
        self.port = self.listener.getsockname()[1]
        self.failure = None
        self.worker = threading.Thread(target=self._serve, name="kvserve-ready-tcp", daemon=True)
        self.worker.start()

    def _serve(self):
        try:
            with self.listener:
                while True:
                    conn, remote = self.listener.accept()
                    with conn:
                        peer = self.adapter.prefill_peer
                        if peer is None or remote[0] != peer[0]:
                            logger.warning("Ignoring unknown KVServe READY TCP peer")
                            continue
                        try:
                            self._read_connection(conn)
                        except (OSError, EOFError, ValueError, TypeError, IndexError) as exc:
                            logger.warning("KVServe READY TCP connection closed: %s", exc)
        except OSError as exc:
            self.failure = exc
            logger.exception("KVServe READY TCP listener stopped")

    def _read_connection(self, conn):
        while (header := _read_exact(conn, _READY_TCP_HEADER.size)) is not None:
            size, = _READY_TCP_HEADER.unpack(header)
            if not 0 < size <= _READY_TCP_LIMIT:
                raise ValueError("Invalid KVServe TCP READY frame size")
            body = _read_exact(conn, size)
            if body is None:
                raise EOFError("Missing KVServe TCP READY payload")
            self.adapter.handle_ready(body)


class TcpReadySender:
    """A cached TCP connection used only by the serialized streamed-pair path."""

    def __init__(self, peer, local_ip):
        address = NetworkAddress(*peer)
        source = NetworkAddress(local_ip, 0)
        self.sock = socket.create_connection(address.to_bind_tuple(), timeout=3,
                                             source_address=source.to_bind_tuple())
        try:
            self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.sock.settimeout(30)
        except OSError:
            self.sock.close()
            raise

    def send(self, message):
        body = msgspec.msgpack.encode(message)
        if not 0 < len(body) <= _READY_TCP_LIMIT:
            raise ValueError("Invalid KVServe TCP READY frame size")
        try:
            self.sock.sendall(_READY_TCP_HEADER.pack(len(body)) + body)
        except OSError:
            # The receiver may have consumed some or all of this frame. Do not
            # replay it over a second channel; the caller quarantines the pair.
            self.sock.close()
            raise


class MooncakeLC:
    """One registered staging arena per rank, with reuse gated by a restore ACK."""

    def __init__(self, manager, runtime):
        self.manager = manager
        self.runtime = runtime
        self.send_lock = threading.Lock()
        self.lock = threading.Lock()
        self.pending_ack = None
        self.streamed_pairs = {}
        self.lookahead_wire = None
        self.window = (int(os.getenv("KVSERVE_PD_R0_WINDOW","0"))
                       if getattr(manager, "attn_tp_rank", None)==0 and (
                           getattr(manager,"attn_tp_size",None)==8 or
                           (getattr(manager,"attn_tp_size",None) in (2,4)
                            and os.getenv("KVSERVE_PD_R0_DENSE")=="1")) else 0)
        self.second_spare = None
        self.meta16 = self.window==15 and os.getenv("KVSERVE_PD_R0_DENSE")=="1"
        if self.window not in (0,1,2,3,7,11,15):
            raise ValueError("Unsupported KVServe preview mode")
        self.chunk_pages = int(os.getenv("KVSERVE_PD_R0_CHUNK_PAGES", "0"))
        self.dual_bank = self.meta16 and os.getenv("KVSERVE_PD_R0_DUAL_BANK")=="1"
        self.notify_bank = int(os.environ.get("KVSERVE_PD_R0_NOTIFY","0")) if self.dual_bank else 0
        if self.notify_bank not in (0,1):
            raise ValueError("Unexpected rank 0 READY policy")
        if self.dual_bank and self.chunk_pages:
            raise ValueError("Second preview and subframe protocol cannot coexist")
        self.stream_ack = None
        self.stream_ready = None
        self.ready_tcp_senders = {}
        self.rooms = {}
        self.prefill_peer = None
        self.poisoned = False
        self.mixhq = None
        self.split = None
        self.qsa_replica = None
        self.qsa_int4 = None
        self.trace_room = None
        self.extra_wire = None
        self.restore_pool = None
        self.rdma_pool = None
        self.restore_lock = threading.Lock()

    def bind(self, main_pool, draft_pool=None):
        args = self.manager.kv_args
        buffers = {}
        self.page_size = main_pool.page_size
        if self.runtime.mask is not None:
            from sglang.srt.disaggregation.mooncake.kvserve_mixhq import MixHQFrames

            if draft_pool is not None:
                raise ValueError("Original MixHQ requires a target-only KV pool")
            self.mixhq = MixHQFrames(self.runtime, self.page_size)
        for name, pool in (("target", main_pool), ("draft", draft_pool)):
            if pool is None:
                continue
            layer_ids = pool.get_kv_layer_ids()
            pool = getattr(pool, "full_kv_pool", pool)
            if pool.page_size != self.page_size:
                raise ValueError(
                    "KVServe requires matching target and draft page sizes"
                )
            for part, tensors in (
                ("k", getattr(pool, "k_buffer", [])),
                ("v", getattr(pool, "v_buffer", [])),
            ):
                if len(layer_ids) < len(tensors):
                    raise ValueError("KVServe could not identify the KV layers")
                for layer_id, tensor in zip(layer_ids, tensors):
                    buffers[tensor.data_ptr()] = (tensor, name, part, layer_id, pool)
        self.pages = []
        layout = []
        for ptr, span, page_bytes in zip(
            args.kv_data_ptrs, args.kv_data_lens, args.kv_item_lens
        ):
            if ptr not in buffers:
                raise ValueError("KVServe requires contiguous full-attention K/V pages")
            tensor, name, part, layer_id, pool = buffers[ptr]
            if (
                not tensor.is_contiguous()
                or tensor.device != self.runtime.device
                or page_bytes <= 0
                or span % page_bytes
                or span > tensor.numel() * tensor.element_size()
            ):
                raise ValueError("KVServe requires contiguous full-attention K/V pages")
            self.pages.append(
                tensor.view(torch.uint8).flatten()[:span].view(-1, page_bytes)
            )
            layout.append(
                (name, part, layer_id, str(tensor.dtype), tensor.shape[1:], page_bytes)
            )
            if self.mixhq is not None:
                self._bind_mixhq_entry(pool, tensor, part, layer_id, self.pages[-1])
        if not self.pages or len(self.pages) != len(args.kv_data_ptrs):
            raise ValueError("KVServe requires complete full-attention K/V buffers")
        self.page_bytes = sum(view.shape[1] for view in self.pages)
        self.page_capacity = min(view.shape[0] for view in self.pages)
        self.max_pages = self.runtime.raw.numel() // self.page_bytes
        if self.mixhq is not None:
            self.max_pages -= self.max_pages % self.mixhq.group_pages
            if not self.max_pages:
                raise ValueError("MixHQ chunk_bytes must hold 256 original KV tokens")
        if os.environ.get("QWEN_PD_SPLIT"):
            from qwen_direct_early import SplitFrames

            self.max_pages = min(self.max_pages, getattr(self.runtime, "split_page_limit", self.max_pages))
            self.max_pages -= self.max_pages % 4
            if not self.max_pages:
                raise ValueError("Split codec requires room for at least four pages")
            if os.environ.get("KVSERVE_PD_PACKET127") == "1":
                from qwen_packet127 import PacketFrames
                self.split = PacketFrames(self.runtime, layout, self.pages, args.engine_rank,
                                          self.max_pages,args.kv_cache_dtype_str,
                                          tp_size=self.manager.attn_tp_size,pool=main_pool)
                self.max_pages=self.split.max_pages
                self.packet127=True
                # QSA is carried in the same verified packet, so count it once.
                self.page_bytes += 12 * 4096
            else:
                self.packet127=False
                self.split = SplitFrames(
                    self.runtime, layout, self.pages, args.engine_rank, self.max_pages, args.kv_cache_dtype_str,
                    tp_size=self.manager.attn_tp_size,
                )
        if QSA_DEDUP and not getattr(self,"packet127",False):
            from qwen_qsa_replica import QSAReplica

            if self.split is None or not self.split.mixhq or self.manager.pp_size != 1 or self.manager.attn_cp_size != 1:
                raise ValueError("QSA replication requires split MixHQ, PP1 and CP1")
            self.qsa_replica = QSAReplica(main_pool, self.runtime, self.runtime.qsa_context_length)
            from qwen_qsa_int4 import QSAInt4

            self.qsa_int4 = QSAInt4(main_pool, self.qsa_replica)
            wire = self.runtime.wire
            self.runtime.wire = torch.empty(
                wire.numel() + self.qsa_int4.size(self.max_pages) + 7,
                dtype=wire.dtype, device=wire.device,
            )
        if not self.max_pages:
            raise ValueError(
                "KVServe chunk_bytes must hold at least one complete KV page"
            )
        profile = [
            self.runtime.profile,
            self.page_size,
            self.max_pages,
            args.kv_cache_dtype_str,
            layout,
        ]
        if self.mixhq is not None:
            profile += [
                "original-mixhq-lc-v1",
                self.runtime.mask,
                self.runtime.verify_tail,
            ]
        if self.split is not None:
            profile += self.split.profile
        if getattr(self,"packet127",False):profile += ["gdn-recurrent-conv-int4-v2"]
        if self.qsa_replica is not None:
            profile += self.qsa_replica.profile + ["qsa-int4-g128-v1"]
        if os.environ.get("QWEN_KV_TUNE_AB") == "1":
            profile += ["gdn-compact-bf16-int3-v1"]
        self.profile = hashlib.sha256(json.dumps(profile).encode()).hexdigest()
        wire = self.runtime.wire
        if self.manager.engine.batch_register([wire.data_ptr()], [wire.numel()]) != 0:
            raise RuntimeError("Mooncake could not register the KVServe LC arena")
        if PIPELINE not in ("off", "on", "ab"):
            raise ValueError("Invalid Qwen KVServe pipeline mode")
        if PIPELINE != "off":
            if self.split is None or not self.split.mixhq:
                raise ValueError("Qwen KVServe pipeline requires split MixHQ")
            from sglang.srt.disaggregation.utils import DisaggregationMode

            self.extra_wire = torch.empty_like(wire)
            if self.manager.engine.batch_register(
                [self.extra_wire.data_ptr()], [self.extra_wire.numel()]
            ) != 0:
                raise RuntimeError("Mooncake could not register the second KVServe arena")
            if (self.manager.disaggregation_mode == DisaggregationMode.PREFILL
                    and os.getenv("KVSERVE_PD_R0_LOOKAHEAD") == "1"
                    and self.manager.attn_tp_rank == 0 and (self.manager.attn_tp_size == 8
                    or (self.manager.attn_tp_size in (2,4) and getattr(self,"meta16",False)))
                    and self._stream_pair_enabled() and self.max_pages == 256
                    and self.page_size == 64 and self.qsa_replica is None
                    and getattr(self.split, "bulk", None) is not None):
                self._register_lookahead()
            profile_tag = "-two-slots-v1"
            if self.dual_bank:
                profile_tag += "-dual-bank-v1"
            if self.window & 2:
                profile_tag += "-half0-v1"
            if self._stream_pair_enabled():
                profile_tag += "-stream-ready-v1"
                if os.getenv("KVSERVE_PD_ACK_LANE") == "1":
                    profile_tag += "-ack-lane-v1"
                if os.getenv("KVSERVE_PD_READY_LANE") == "1":
                    profile_tag += "-ready-lane-v1"
                    if self._tcp_ready_enabled():
                        profile_tag += "-tcp-v1"
            self.profile = hashlib.sha256((self.profile + profile_tag).encode()).hexdigest()
        if os.environ.get("QWEN_BENCH_EARLY_RESTORE") == "ab":
            from sglang.srt.disaggregation.utils import DisaggregationMode

            if self.manager.disaggregation_mode == DisaggregationMode.DECODE:
                if (self.qsa_replica is None and not getattr(self,"packet127",False)) or self.extra_wire is None:
                    raise ValueError("Early restore requires the Qwen two-slot path")
                self.restore_pool = (RestoreQueue()
                    if getattr(self, "packet127", False) and os.getenv("KVSERVE_PD_RESTORE_QUEUE") == "1"
                    else ThreadPoolExecutor(max_workers=1, thread_name_prefix="kvserve-restore"))
        logger.info(
            "KVServe LC ready: profile=%s pages_per_chunk=%d",
            self.profile,
            self.max_pages,
        )

    def _bind_mixhq_entry(self, pool, tensor, part, layer_id, pages):
        from sglang.srt.disaggregation.mooncake.kvserve_mixhq import MixHQEntry

        mask = self.runtime.mask
        heads = pool.head_num
        width = pool.head_dim if part == "k" else pool.v_head_dim
        if tensor.ndim == 3:
            order, shape = "nhd", (heads, width)
        elif part == "v" and not pool.use_hnd:
            order, shape = "hdn", (heads, width, self.page_size)
        else:
            order, shape = "hnd", (heads, self.page_size, width)
        if (
            tensor.dtype != torch.bfloat16
            or tuple(tensor.shape[1:]) != shape
            or width < 1
            or width & (width - 1)
            or not 0 <= layer_id < len(mask)
            or len(mask[layer_id]) != heads
        ):
            raise ValueError(
                "Original MixHQ requires BF16 NHD/HND/HCU-FA pages and a matching head mask"
            )
        self.mixhq.entries.append(
            MixHQEntry(
                pages,
                part,
                layer_id,
                mask[layer_id],
                self.page_size,
                heads,
                width,
                order,
            )
        )

    def claim_prefill(self, infos):
        active = [info for info in infos if not info["is_dummy"]]
        if len(active) != 1:
            return False
        peer = (active[0]["rank_ip"], int(active[0]["rank_port"]))
        if self.prefill_peer is None:
            self.prefill_peer = peer
        return self.prefill_peer == peer

    def registration(self, info=None):
        fields = [self.profile, self.runtime.wire.data_ptr(), self.runtime.wire.numel()]
        if self.extra_wire is not None:
            fields.append(self.extra_wire.data_ptr())
            if (self.restore_pool is not None and self._stream_pair_enabled()
                    and os.getenv("KVSERVE_PD_READY_LANE") == "1"
                    and (os.getenv("KVSERVE_HETERO_OWNERS") != "1" or self.manager.attn_tp_rank in (0,4))):
                ready_port = self._stream_ready_endpoint()
                if ready_port is not None:
                    fields.append(ready_port)
        return REGISTRATION + msgspec.msgpack.encode(fields)

    def _stream_ready_endpoint(self):
        if self.stream_ready is None:
            try:
                if self._tcp_ready_enabled():
                    self.stream_ready = TcpReadyInbox(self)
                else:
                    self.stream_ready = StreamControlInbox(self, READY, self.handle_ready, "ready")
            except (RuntimeError, TimeoutError, OSError) as exc:
                self.stream_ready = False
                logger.warning("Using shared KVServe READY after listener startup failure: %s", exc)
        return self.stream_ready.port if self.stream_ready and self.stream_ready.failure is None else None

    def _ready_tcp_sender(self, peer):
        channel = self.ready_tcp_senders.get(peer)
        if channel is None:
            try:
                channel = TcpReadySender(peer, self.manager.local_ip)
            except OSError as exc:
                logger.warning("Using shared KVServe READY after TCP connect failure: %s", exc)
                return None
            self.ready_tcp_senders[peer] = channel
        return channel

    def _tcp_ready_enabled(self):
        owner = os.getenv("KVSERVE_PD_READY_TCP_OWNER")
        return (os.getenv("KVSERVE_PD_READY_TCP") == "1"
                and (owner is None or owner == str(self.manager.attn_tp_rank)))

    def _send_stream_ready(self, peer, message, channel):
        if channel is None:
            self._send_control(peer, READY, message)
        else:
            channel.send(message)

    def _send_control(self, peer, tag, value):
        address = NetworkAddress(*peer)
        self.manager._send_multipart_locked(
            address.to_tcp(),
            [tag, msgspec.msgpack.encode(value)],
            is_ipv6=address.is_ipv6,
        )

    def _indices(self, pages):
        if (
            not 0 < len(pages) <= self.max_pages
            or len(set(pages)) != len(pages)
            or any(
                type(page) is not int or not 0 <= page < self.page_capacity
                for page in pages
            )
        ):
            raise ValueError("Invalid KVServe page indices")
        return torch.tensor(pages, dtype=torch.long, device=self.runtime.device)

    def _views(self, buffer, count):
        offset = 0
        for page_view in self.pages:
            width = page_view.shape[1]
            size = count * width
            yield page_view, buffer[offset : offset + size].view(count, width)
            offset += size

    def _stream_pair_enabled(self):
        return (getattr(self, "packet127", False)
                and os.getenv("KVSERVE_PD_STREAM_READY") == "1"
                and os.getenv("QWEN_BENCH_EARLY_RESTORE") == "ab")

    def _stream_ack_endpoint(self):
        if self.stream_ack is None:
            try:
                self.stream_ack = StreamControlInbox(self, ACK, self.handle_ack, "ack")
            except (RuntimeError, TimeoutError) as exc:
                self.stream_ack = False
                logger.warning("Using the shared KVServe ACK inbox after listener startup failure: %s", exc)
        if self.stream_ack and self.stream_ack.failure is None:
            return self.stream_ack.port
        return None

    def _register_lookahead(self):
        # P never restores into this allocation. Reuse its storage only on the
        # source side. Neither advertised remote address nor ACK scope changes.
        spare = self.split.restore_wire.view(-1)
        first = spare.data_ptr()
        last = first + spare.numel()
        if (spare.numel() != self.runtime.wire.numel() or
                any(first < b.data_ptr() + b.numel() and b.data_ptr() < last
                    for b in (self.runtime.wire, self.extra_wire))):
            raise RuntimeError("KVServe lookahead arena overlaps an active bank or has the wrong size")
        if self.manager.engine.batch_register([first], [spare.numel()]) != 0:
            logger.warning("KVS_R0_LOOKAHEAD active=0 registration_failed=1")
            return
        self.lookahead_wire = spare
        # The flat writer bypasses BulkEncoder.wire for 252/256 pages. It
        # can serve as a fourth P bank only when all of these guards hold.
        if getattr(self,"window",0) & 4:
            bulk = getattr(self.split,"bulk",None)
            if (bulk is None or getattr(bulk._kernels,"__module__",None)!="fast0"
                    or self.chunk_pages or self.manager.attn_tp_rank!=0
                    or self.manager.attn_tp_size not in (2,4,8) or bulk.elide_qsa):
                raise RuntimeError("Second-bank preview requires rank 0 direct packets")
            second=bulk.wire.view(-1)
            start=second.data_ptr()
            if (second.numel()!=spare.numel() or not second.is_contiguous()
                    or any(start < b.data_ptr()+b.numel() and b.data_ptr() < start+second.numel()
                           for b in (self.runtime.wire,self.extra_wire,spare))):
                raise RuntimeError("KVServe second preview bank overlaps an active range")
            if self.manager.engine.batch_register([start],[second.numel()])==0:
                self.second_spare=second
                logger.info("KVS_R0_SPARE registered_bytes=%d",second.numel())
            else:
                logger.warning("KVS_R0_SPARE registration_failed=1 fallback=first_only")
        logger.info("KVS_R0_LOOKAHEAD active=1 registered_bytes=%d", spare.numel())

    def _frame_ready(self, request, sequence, dst, size, compressed, extra):
        return [request.room, sequence, dst, size, compressed, self.profile,
                self.manager.local_ip, self.manager.rank_port] + extra

    def _send_first_frame(self, session, room, source, target, size, ready=None):
        deferred = [] if ready is not None and os.getenv("KVSERVE_PD_DEFER_READY_TRACE") == "1" else None
        started = time.perf_counter_ns()
        try:
            if deferred is None:
                rc = self.manager._transfer_data(session, [(source, target, size)], room, "kvserve_frame")
            else:
                rc = self.manager._transfer_data(session, [(source, target, size)], room, "kvserve_frame",
                                                 deferred_trace=deferred)
            finished = time.perf_counter_ns()
            if rc == 0 and ready is not None:
                self._send_stream_ready(*ready)
        finally:
            if deferred:
                self.manager._emit_rdma_trace(deferred[0])
        return rc, started, finished

    def _chunk_plan(self, meta, size, peer, ack_port):
        # The dedicated READY lane identifies the source rank. The complete
        # first-slot handshake binds the peer, sequence, profile and ACK port.
        cut = getattr(self, "chunk_pages", 0)
        if (not cut or self.manager.attn_tp_rank != 0 or len(peer) != 5 or
                not ack_port or not getattr(self, "packet127", False) or
                len(meta) != 16 or meta[9] != "selected153-full-pd-v2" or
                not meta[4] or meta[11:] != [None, 0, 0, 0, 0] or
                self.max_pages != 256 or self.page_size != 64):
            return None
        pages, lengths = meta[2], meta[10]
        if (len(pages) not in (252, 256) or len(lengths) != len(pages)
                or cut not in (96, 128, 160, 192) or meta[8] != len(pages)*64):
            return None
        first = sum(lengths[:cut])
        offset = (first + 63) & ~63
        total = min(peer[2], self.extra_wire.numel())
        if sum(lengths) != size or not 0 < first < size or offset + size-first > total:
            return None
        seq = bytes.fromhex(meta[1])
        # No padding on the wire. The second destination starts on a new
        # cache line in the same registered bank, outside the first slice.
        return (first, offset,
                ["P", meta[0], seq, pages[:cut], lengths[:cut], ack_port],
                ["T", meta[0], seq, pages[cut:], lengths[cut:], ack_port])

    def _after_first(self, first, endpoint, message):
        result = first.result()
        if result[0] == 0:
            self._send_stream_ready(endpoint, message, None)
        return result

    def _transfer_frames(self, request, peer, frames, send_states=None, first_in_flight=None,
                         streamed_sequence=None, ack_port=None, ready_peer=None, ready_tcp=None,
                         prepare_next=None, post_next=None, second_ticket=None, publish_allowed=False):
        streamed = streamed_sequence is not None
        if streamed and (len(frames) != 2 or first_in_flight is None):
            raise RuntimeError("Invalid streamed frame pair")
        sequence = streamed_sequence if streamed else uuid.uuid4().hex
        addresses = [peer[1], *peer[3:4]]
        payload = [
            self._frame_ready(request, sequence, dst, size, compressed, extra)
            for _, dst, size, compressed, extra in (frames[1:] if streamed else frames)
        ]
        ready_message = (["last-slot", payload[0]] if streamed else
                         ["two-slots", payload] if len(frames) == 2 else payload[0])
        if ack_port is not None:
            ready_message.append(ack_port)
        if second_ticket is not None:
            future2, previous_src, previous_dst, previous_n, odd_offset = second_ticket
            half = (peer[2] // 128) * 64
            if (not streamed or not getattr(self,"dual_bank",False) or not ack_port
                    or ready_tcp is not None or self.chunk_pages
                    or self.manager.attn_tp_rank != 0 or self.manager.attn_tp_size not in (2,4,8)
                    or previous_src != frames[1][0].data_ptr()
                    or not 0 < previous_n == frames[1][2] <= half
                    or odd_offset not in (0,half) or previous_dst!=addresses[1]+odd_offset):
                raise RuntimeError("KVServe second preview identity mismatch")
            if odd_offset:
                ready_message[0] = "high-last"
        done, result = threading.Event(), []
        with self.lock:
            self.pending_ack = (sequence, done, result)
        try:
            overlap_ns = None
            begin = time.perf_counter_ns()
            second_packed = begin
            prep_window = None
            # The two banks have independent addresses. Only the diagnostic
            # arm lets both native writes be in flight at once.
            dual = streamed and os.getenv("KVSERVE_PD_DUAL_RDMA") == "1"
            if first_in_flight is not None and not dual:
                rc, begin, first_end = first_in_flight.result()
                if rc != 0:
                    raise RuntimeError(f"Mooncake first KVServe frame write failed: {rc}")
                overlap_ns = max(0, min(first_end, second_packed) - begin)
            skip = int(first_in_flight is not None)
            # Keep the original RDMA timestamps. Notify only after both
            # writes and the first READY succeed. Emit even on error.
            # Same RDMA trace and timing points. Notify only after a successful write,
            # then emit the record in the existing finally block before waiting for ACK.
            log_after_notice = (
                not streamed and len(frames) == 1 and getattr(self, "dual_bank", False)
                and self.manager.attn_tp_rank == 0 and self.manager.attn_tp_size in (2,4,8)
                and request.room % 8 == 6 and getattr(self, "packet127", False)
                and len(payload[0]) == 16 and payload[0][9] == "selected153-dense-pd-v49"
                and len(payload[0][2]) == 4 and payload[0][8] == 256
                and payload[0][11:] == [None,0,0,0,0]
                and ready_tcp is None and len(peer) == 5 and ready_peer == (request.endpoint, peer[4])
                and ready_peer != (request.endpoint, request.dst_port))
            defer_last = ((dual or log_after_notice) and self.manager.attn_tp_rank == 0
                          and os.getenv("KVSERVE_PD_DEFER_LAST_TRACE") == "1"
                          and os.getenv("QWEN_KV_COMM_TRACE") == "1")
            deferred_last = [] if defer_last else None
            kwargs = {"deferred_trace": deferred_last} if defer_last else {}
            try:
                notified_early = None
                plan = (self._chunk_plan(payload[0], frames[1][2], peer, ack_port)
                        if dual and ready_tcp is None and ready_peer == (request.endpoint, peer[-1])
                        and self.manager.attn_tp_rank == 0 and self.chunk_pages else None)
                if (plan is None and prepare_next is not None and dual
                        and getattr(self, "window", 0) & 1 and not self.chunk_pages):
                    # Both current frames are already externally fenced. The
                    # third P bank belongs exclusively to the next pack.
                    target = frames[1]
                    if second_ticket is None:
                        job = self.rdma_pool.submit(
                            self.manager._transfer_data, request.mooncake_session_id,
                            [(target[0].data_ptr(), addresses[1], target[2])],
                            request.room, "kvserve_frame", **kwargs)
                    else:
                        job = future2
                    # Only on the dedicated READY lane. An ACK for the
                    # current pair cannot authorize a future pair by itself.
                    policy=getattr(self,"notify_bank",0)
                    publish=(policy==1 and second_ticket is not None)
                    if (publish_allowed and publish and streamed and ready_tcp is None and ack_port
                            and ready_peer==(request.endpoint,peer[4]) and first_in_flight is not None
                            and getattr(self,"dual_bank",False) and self.manager.attn_tp_rank==0
                            and self.manager.attn_tp_size in (2,4,8)):
                        def publish_pair():
                            status=job.result()
                            # Both operations were submitted before this work
                            # item. The worker cannot wait on itself.
                            rc0=first_in_flight.result()[0]
                            arrived=time.perf_counter_ns()
                            if status or rc0:
                                return status or rc0,arrived,0
                            self._send_stream_ready(ready_peer,ready_message,None)
                            return 0,arrived,time.perf_counter_ns()
                        try:
                            publication=self.rdma_pool.submit(publish_pair)
                        except BaseException:
                            job.result()
                            raise
                    else:
                        publication=None
                    try:
                        prep_window = prepare_next()
                        prepare_next = None
                    finally:
                        # Finish every operation even after a pack error.
                        if publication is not None:
                            rc,transferred_early,notified_early=publication.result()
                        else:
                            rc=job.result()
                elif second_ticket is not None:
                    rc = future2.result()
                elif plan is None:
                    rc = self.manager._transfer_data(
                        request.mooncake_session_id,
                        [(frame.data_ptr(), addresses[i], size)
                         for i, (frame, _, size, _, _) in enumerate(frames) if i >= skip],
                        request.room, "kvserve_frame", **kwargs,
                    )
                else:
                    first_bytes, offset, prefix, ready_message = plan
                    address = frames[1][0].data_ptr()
                    rc = self.manager._transfer_data(
                        request.mooncake_session_id, [(address, addresses[1], first_bytes)],
                        request.room, "kvserve_frame", **kwargs)
                    if rc:
                        raise RuntimeError(f"KVServe prefix write failed: {rc}")
                    # The single worker orders this behind the first frame.
                    # The caller can now post the tail while P is notifying D.
                    mid = self.rdma_pool.submit(self._after_first, first_in_flight, ready_peer, prefix)
                    try:
                        rc = self.manager._transfer_data(
                            request.mooncake_session_id,
                            [(address + first_bytes, addresses[1] + offset, frames[1][2] - first_bytes)],
                            request.room, "kvserve_frame", **kwargs)
                    finally:
                        mid.result()
                if rc != 0:
                    raise RuntimeError(f"Mooncake KVServe write failed: {rc}")
                transferred = transferred_early if notified_early is not None else time.perf_counter_ns()
                if dual:
                    first_rc, begin, first_end = first_in_flight.result()
                    if first_rc != 0:
                        raise RuntimeError(f"Mooncake first KVServe frame write failed: {first_rc}")
                    overlap_ns = max(0, min(first_end, second_packed) - begin)
                    transferred = max(first_end, transferred)
                if notified_early is not None:
                    notified = notified_early
                else:
                    if streamed:
                        self._send_stream_ready(ready_peer or (request.endpoint, request.dst_port), ready_message, ready_tcp)
                    else:
                        self._send_control((request.endpoint, request.dst_port), READY, ready_message)
                    notified = time.perf_counter_ns()
            finally:
                if deferred_last:
                    for record in deferred_last:
                        self.manager._emit_rdma_trace(record)
            state_start = state_done = 0
            state_error = None
            if send_states is not None:
                state_start = time.perf_counter_ns()
                try:
                    send_states()
                except Exception as exc:
                    state_error = exc
                state_done = time.perf_counter_ns()
            if prepare_next is not None and not done.is_set():
                # Only pack. Neither receive slot can be written until this ACK.
                try:
                    prep_window = prepare_next()
                except Exception:
                    self.poisoned = True
                    done.wait(60)
                    raise
            if post_next is not None and prep_window is not None and not done.is_set():
                post_next()
            if not done.wait(60):
                raise TimeoutError("KVServe LC restoration ACK timed out")
        except Exception:
            self.poisoned = True
            raise
        finally:
            with self.lock:
                self.pending_ack = None
        status, acknowledged = result[0]
        if prep_window is not None:
            t0, t1 = prep_window
            logger.info("KVS_R0_OVERLAP room=%d pack_ns=%d ack_overlap_ns=%d post_ack_ns=%d",
                        request.room, t1-t0, max(0, min(t1, acknowledged)-t0),
                        max(0, t1-max(t0, acknowledged)))
        if overlap_ns is not None:
            logger.info("QWEN_FRAME_OVERLAP room=%d overlapped_ms=%.3f", request.room, overlap_ns / 1e6)
        logger.info("QWEN_READY_ACK room=%d frames=%d ready_ns=%d ack_ns=%d state_start_ns=%d state_end_ns=%d",
                    request.room, len(frames), notified, acknowledged, state_start, state_done)
        if state_error is not None:
            raise state_error
        if status == "cancelled":
            return False, 0, 0
        if status != "ok":
            raise RuntimeError(f"KVServe LC restore returned {status}")
        return True, transferred - begin, acknowledged - transferred

    def _transfer_frame(self, request, peer, frame, dst, size, compressed, extra, sequence):
        return self._transfer_frames(request, peer, [(frame, dst, size, compressed, extra)])

    @torch.inference_mode()
    def _send_split(self, request, peer, source, destination, num_kv_tokens, trace, qsa_replicated, send_states):
        runtime = self.runtime
        if os.environ.get("KVSERVE_HETERO_OWNERS")=="1":
            rank=self.manager.attn_tp_rank
            if self.manager.attn_tp_size!=8:raise ValueError("Replica elision requires qualified P TP8")
            if rank not in (0,4):
                if send_states is not None:send_states()
                logger.info("HETERO_REPLICA_ELIDED room=%d source=%d owner=%d pages=%d gdn_preserved=1",request.room,rank,rank//4*4,len(source))
                return True
        packed = []
        # Keep the deployed long-context profile's repeated two-slot groups.
        # The measured same-batch profile only overlaps a single pair of frames.
        tuned = os.environ.get("QWEN_KV_TUNE_AB") == "1"
        limit = self.max_pages
        if tuned and not active(request.room, FRAME_FULL) and os.environ.get('KVSERVE_HETERO_FRAME512')!='1':
            limit = min(256, limit)
        if active(request.room, FRAME_SMALL):
            limit = min(192, limit)
        grouped = (
            self.extra_wire is not None
            and request.room % 8 in (2, 6)
            and limit < len(source)
            and (getattr(self,"packet127",False) or not tuned or len(source) <= 2 * limit)
        )
        raw_total = wire_total = compressed_count = 0
        pack_ns = rdma_ns = ack_ns = 0
        ack_count = 0
        begin = time.perf_counter_ns()
        first_in_flight = None
        streamed_sequence = None
        stream_pairs = self._stream_pair_enabled() and request.room % 8 == 6
        ahead = (getattr(self, "lookahead_wire", None) is not None
                 and grouped and stream_pairs and not trace and not qsa_replicated
                 and self.manager.attn_tp_rank == 0 and (self.manager.attn_tp_size == 8
                    or (self.manager.attn_tp_size in (2,4) and getattr(self,"meta16",False)))
                 and self.qsa_replica is None and self.page_size == 64 and limit == 256
                 and len(source) == len(destination) and num_kv_tokens == len(source)*64)
        prepared = None
        ahead_count = 0
        moving = None
        current_offset = next_offset = 0
        prepared_second = None
        window = (getattr(self, "window", 0) if ahead and not self.chunk_pages and
                  len(peer) == 5 and os.getenv("KVSERVE_PD_DUAL_RDMA") == "1"
                  and os.getenv("KVSERVE_PD_READY_LANE") == "1" else 0)
        # Two independently registered arenas on D, each with two disjoint
        # halves. The current odd frame may live in either half, and a large
        # predecessor disables preview rather than aliasing its live range.
        second_jobs = {}
        odd_offset = 0
        half = (peer[2]//128)*64 if window else 0
        double = (getattr(self,"dual_bank",False) and window==15 and self.manager.attn_tp_size==2 and len(source)==1024
                  and self.second_spare is not None
                  and runtime.wire.numel()==peer[2]==421760*256
                  and getattr(self,"packet127",False)
                  and os.getenv("KVSERVE_HETERO_REPLICA_AUDIT")!="1")
        if ahead:
            def pack_next():
                nonlocal prepared, prepared_second, pack_ns, ahead_count
                # Called synchronously under send_lock on the existing encode
                # stream. Keep both banks of the previous pair leased to ACK.
                spare = (self.lookahead_wire if packed[0][0] is runtime.wire else runtime.wire)
                t0 = time.perf_counter_ns()
                rows = source[end:end + limit].tolist()
                info = self.split.encode(rows, limit*64, False, request.room, spare)
                prepared = (end, spare, info)
                if (window & 8 and ready_tcp is None and ack_port and
                        ready_peer == (request.endpoint, peer[4])):
                    # A write can overlap an unrelated write, but READY still
                    # requires the successful ACK and the native write result.
                    post_next()
                n=min(limit,len(source)-end-limit)
                if window & 4 and self.second_spare is not None and n in (252,256):
                    if prepared_second is not None:
                        raise RuntimeError("Leaked second preview")
                    free=(self.second_spare if packed[1][0] is self.extra_wire else self.extra_wire)
                    at=end+limit
                    rows2=source[at:at+n].tolist()
                    info2=self.split.encode(rows2,n*64,False,request.room,free)
                    prepared_second=(at,free,info2)
                    if (double and moving is not None and 0 < packed[1][2] <= half
                            and 0 < info2[0] <= half and info2[1] is True
                            and ready_tcp is None and ack_port and ready_peer==(request.endpoint,peer[4])):
                        meta2=info2[2]
                        if (at in second_jobs or odd_offset not in (0,half) or n not in (252,256)
                                or len(meta2)!=8 or meta2[0]!=64*n or meta2[3:]!=[None,0,0,0,0]
                                or len(meta2[2])!=n or sum(meta2[2])!=info2[0]):
                            raise ValueError("Malformed KVServe second preview")
                        delta=0 if odd_offset else half
                        blocks=(free.data_ptr(),peer[3]+delta,info2[0])
                        # Future and ranges remain leased until both the
                        # native operation and the previous ACK have succeeded.
                        ticket=self.rdma_pool.submit(self.manager._transfer_data,
                            request.mooncake_session_id,[blocks],request.room,"kvserve_frame")
                        second_jobs[at]=(ticket,*blocks,delta)
                        logger.info("KVS_TP2_SECOND_POST room=%d offset=%d",request.room,delta)
                    logger.info("KVS_R0_SECOND room=%d pages=%d",request.room,n)
                t1 = time.perf_counter_ns()
                pack_ns += t1 - t0
                ahead_count += 1
                return t0, t1
            def post_next():
                nonlocal moving, next_offset
                # Disjoint source and destination ranges are required. If a
                # peer frame fills more than half a bank, use the ACK path.
                boundary = (peer[2]//128)*64
                if min(limit, len(source)-end-limit) not in (252,256):
                    # A 253..255-page last frame uses ordinary two-slot READY.
                    # Packing the first is valid, but do not prepost its write.
                    return
                n = prepared[2][0]
                if not (0 < n <= boundary and 0 < packed[0][2] <= boundary
                        and peer[2] == runtime.wire.numel() and prepared[2][1] is True):
                    return
                if moving is not None:
                    if window & 8:
                        return
                    raise RuntimeError("Duplicate preview")
                if current_offset not in (0,boundary):
                    raise RuntimeError("Overlapping first-frame preview")
                next_offset = 0 if current_offset else boundary
                moving = self.rdma_pool.submit(
                    self._send_first_frame, request.mooncake_session_id, request.room,
                    prepared[1].data_ptr(), peer[1]+next_offset, n, None)
                logger.info("KVS_R0_MOVING room=%d payload=%d offset=%d",request.room,n,next_offset)
        ready_peer = (request.endpoint, request.dst_port)
        ready_tcp = None
        if stream_pairs and len(peer) == 5 and os.getenv("KVSERVE_PD_READY_LANE") == "1":
            private_peer = (request.endpoint, peer[4])
            if self._tcp_ready_enabled():
                ready_tcp = self._ready_tcp_sender(private_peer)
            else:
                ready_peer = private_peer
        ack_port = None
        if (grouped and stream_pairs and len(source) >= limit + 252
                and os.getenv("KVSERVE_PD_ACK_LANE") == "1"):
            ack_port = self._stream_ack_endpoint()
        try:
            for index, start in enumerate(range(0, len(source), limit)):
                end = start + limit
                frame = self.extra_wire if grouped and index % 2 else runtime.wire
                pack_start = time.perf_counter_ns()
                dst = destination[start:end].tolist()
                tokens = min(len(dst) * self.page_size, num_kv_tokens - start * self.page_size)
                if prepared is not None:
                    if prepared[0] != start or index % 2 or tokens != limit*64:
                        raise RuntimeError("KVServe lookahead page range mismatch")
                    _, frame, (size, compressed, extra) = prepared
                    prepared = None
                elif prepared_second is not None:
                    if prepared_second[0]!=start or not index%2 or tokens not in (252*64,256*64):
                        raise RuntimeError("Second preview range mismatch")
                    _,frame,(size,compressed,extra)=prepared_second
                    prepared_second=None
                else:
                    indices = source[start:end].tolist() if getattr(self,"packet127",False) else self._indices(source[start:end].tolist())
                    size, compressed, extra = self.split.encode(indices, tokens, trace, request.room, frame)
                if self.qsa_replica is not None:
                    kv_size = size
                    if qsa_replicated and self.manager.attn_tp_rank == 0 and request.room % 128 == 126:
                        qsa_start = (size + 7) & ~7
                        frame[size:qsa_start].zero_()
                        qsa_bytes = self.qsa_int4.size(len(dst))
                        qsa_end = qsa_start + qsa_bytes
                        self.qsa_int4.apply(indices, frame[qsa_start:qsa_end], request.room, restore=False)
                        runtime.stream.synchronize()
                        size = qsa_end
                    extra.extend((qsa_replicated, kv_size))
                pack_ns += time.perf_counter_ns() - pack_start
                packed.append((frame, dst, size, compressed, extra))
                if index % 2 == 0:
                    current_offset = next_offset if moving is not None else 0
                if grouped and index % 2 == 0 and end < len(source) and (getattr(self,"packet127",False) or active(request.room, FRAME_OVERLAP)):
                    if self.rdma_pool is None:
                        self.rdma_pool = ThreadPoolExecutor(
                            # A short warm-up request must not permanently
                            # serialize the two writes in later long requests.
                            max_workers=(3 if getattr(self,"dual_bank",False) else
                                         2 if (getattr(self,"window",0)&1 and not self.chunk_pages) else 1),
                            thread_name_prefix="kvserve-rdma")
                    ready = None
                    if stream_pairs and min(limit, len(source) - end) in (252, 256):
                        streamed_sequence = uuid.uuid4().hex
                        message = ["first-slot", self._frame_ready(
                            request, streamed_sequence, dst, size, compressed, extra)]
                        if ack_port is not None:
                            message.append(ack_port)
                        ready = (ready_peer, message, ready_tcp)
                    if moving is not None:
                        if ready is None or ready_tcp is not None or not (window & 2):
                            raise RuntimeError("Preview requires a dedicated first-frame READY")
                        if current_offset:
                            message[0] = "high-slot"
                        # The previous ACK has succeeded. Publish the new
                        # message only after the previous write future returns.
                        first_in_flight = self.rdma_pool.submit(
                            self._after_first, moving, ready_peer, message)
                        moving = None
                    else:
                        first_in_flight = self.rdma_pool.submit(
                            self._send_first_frame, request.mooncake_session_id, request.room,
                            frame.data_ptr(), peer[1], size, ready,
                        )
                if not grouped or index % 2 == 1 or end >= len(source):
                    ticket=second_jobs.get(start) if double and index%2 else None
                    odd_offset=ticket[-1] if ticket is not None else 0
                    final_states = send_states if end >= len(source) else None
                    ok, rdma, ack = self._transfer_frames(
                        request, peer, packed, final_states, first_in_flight, streamed_sequence,
                        ack_port if streamed_sequence is not None else None, ready_peer, ready_tcp,
                        second_ticket=ticket, publish_allowed=double,
                        post_next=(post_next if window & 2 and ready_tcp is None and ack_port
                                   and streamed_sequence is not None and ready_peer == (request.endpoint, peer[4])
                                   and first_in_flight is not None else None),
                        prepare_next=(pack_next if ahead and streamed_sequence is not None
                                      and len(source) - end >= limit + 252 else None),
                    )
                    first_in_flight = None
                    streamed_sequence = None
                    if not ok:
                        return False
                    packed.clear()
                    rdma_ns += rdma
                    ack_ns += ack
                    ack_count += 1
                raw_total += len(dst) * self.page_bytes
                wire_total += size
                compressed_count += compressed
        finally:
            if second_jobs:
                # Current and speculative jobs may finish in any order.
                # Never publish a speculative READY on error or cancellation.
                for job,*_ in second_jobs.values():
                    try:
                        if job.result():
                            self.poisoned=True
                    except Exception:
                        self.poisoned=True
            if moving is not None:
                # No READY is issued on cancellation. Drain outstanding writes
                # to the spare region even if the preceding ACK timed out.
                try:
                    if moving.result()[0]:
                        raise RuntimeError("KVServe preview write failed")
                except Exception:
                    self.poisoned = True
                    raise
            if first_in_flight is not None:
                # RDMA owns slot 0 until the future returns, even if encoding
                # slot 1 fails or the request is cancelled.
                self.poisoned = True
                first_in_flight.result()
        logger.info(
            "QWEN_KV_PIPE room=%d pipeline=%d pages=%d wall_ms=%.3f pack_ms=%.3f rdma_ms=%.3f ack_ms=%.3f ack_count=%d",
            request.room, grouped, len(source), (time.perf_counter_ns() - begin) / 1e6,
            pack_ns / 1e6, rdma_ns / 1e6, ack_ns / 1e6, ack_count,
        )
        if ahead:
            logger.info("KVS_R0_PACK_AHEAD room=%d pairs=%d prefetched=%d", request.room, ack_count, ahead_count)
        logger.info("KVServe LC sent room=%s raw_bytes=%d wire_bytes=%d compressed_chunks=%d",
                    request.room, raw_total, wire_total, compressed_count)
        return True

    @torch.inference_mode()
    def send(self, request, peer, source, destination, num_kv_tokens=None, *, qsa_replicated=False, send_states=None):
        runtime = self.runtime
        with (
            self.send_lock,
            torch.cuda.device(runtime.device),
            torch.cuda.stream(runtime.stream),
        ):
            if self.poisoned:
                raise RuntimeError(
                    "KVServe LC arena is quarantined after a transport failure"
                )
            trace = TRACE_FRAME and self.trace_room in (None, request.room)
            if trace:
                self.trace_room = request.room
            raw_total = wire_total = compressed_count = 0
            quantized_tokens = tail_bytes = 0
            if (self.mixhq is not None or self.split is not None) and (
                type(num_kv_tokens) is not int
                or not (len(source) - 1) * self.page_size
                < num_kv_tokens
                <= len(source) * self.page_size
            ):
                raise ValueError("Missing or invalid MixHQ source token count")
            if self.split is not None:
                return self._send_split(request, peer, source, destination, num_kv_tokens, trace, qsa_replicated, send_states)
            for start in range(0, len(source), self.max_pages):
                end = start + self.max_pages
                indices = source[start:end].tolist() if getattr(self,"packet127",False) else self._indices(source[start:end].tolist())
                dst = destination[start:end].tolist()
                raw_size = len(dst) * self.page_bytes
                extra = []
                if self.mixhq is None:
                    for pages, out in self._views(runtime.raw, len(dst)):
                        torch.index_select(pages, 0, indices, out=out)
                    raw_sha = _digest(runtime.raw[:raw_size]) if trace else ""
                    size, compressed = runtime.encode(raw_size)
                    wire_sha = _digest(runtime.wire[:size]) if trace else ""
                else:
                    tokens = min(
                        len(dst) * self.page_size,
                        num_kv_tokens - start * self.page_size,
                    )
                    raw_size = tokens * (self.page_bytes // self.page_size)
                    size, compressed, digest, quantized, tail = self.mixhq.encode(
                        indices, tokens
                    )
                    extra = [tokens, digest]
                    quantized_tokens += quantized
                    tail_bytes += tail
                sequence = uuid.uuid4().hex
                if trace and self.mixhq is None:
                    logger.info("QWEN_LC_FRAME phase=send room=%s seq=%s raw=%s wire=%s",
                                request.room, sequence, raw_sha, wire_sha)
                ok, _, _ = self._transfer_frame(
                    request, peer, runtime.wire, dst, size, compressed, extra, sequence
                )
                if not ok:
                    return False
                raw_total += raw_size
                wire_total += size
                compressed_count += compressed
            if self.mixhq is None:
                logger.info(
                    "KVServe LC sent room=%s raw_bytes=%d wire_bytes=%d compressed_chunks=%d",
                    request.room,
                    raw_total,
                    wire_total,
                    compressed_count,
                )
            else:
                logger.info(
                    "KVServe Original MixHQ sent room=%s raw_bytes=%d wire_bytes=%d "
                    "compressed_chunks=%d quantized_tokens=%d raw_tail_bytes=%d",
                    request.room,
                    raw_total,
                    wire_total,
                    compressed_count,
                    quantized_tokens,
                    tail_bytes,
                )
            return True

    def handle_ack(self, body):
        sequence, status = msgspec.msgpack.decode(body)
        with self.lock:
            pending = self.pending_ack
            if pending and pending[0] == sequence and not pending[1].is_set():
                pending[2].append((status, time.perf_counter_ns()))
                pending[1].set()

    def expect(self, room, pages):
        with self.lock:
            order = pages.tolist()
            state = [set(order), set(), None, order, None]
            if getattr(getattr(self, "split", None), "ordered_ids", False):
                if len(state[0]) != len(order):
                    raise ValueError("Repeated KVServe destination in the page reservation")
                # Only committed pages count. An out-of-order frame switches
                # this room to the ordinary membership path for its lifetime.
                state.append(0)
            self.rooms[room] = state

    def handle_ready(self, body):
        self._handle_ready_message(msgspec.msgpack.decode(body))

    def _handle_ready_message(self, message):
        if message[0] in ("P", "T"):
            self._handle_chunk(message)
            return
        if message[0] in ("first-slot", "last-slot", "high-slot", "high-last"):
            if len(message) not in (2, 3):
                raise ValueError("Invalid streamed KVServe READY metadata")
            self._handle_streamed_ready(message[0], message[1], message[2] if len(message) == 3 else None)
            return
        bundled = message[0] == "two-slots"
        frames = message[1] if bundled else [message]
        if bundled and (self.extra_wire is None or len(frames) != 2):
            raise ValueError("Unexpected two-slot KVServe transfer")
        expected = 16 if self.split is not None else (8 if self.mixhq is None else 10)
        for meta in frames:
            if len(meta) != expected + 2 * (self.qsa_replica is not None):
                raise ValueError("Invalid KVServe READY frame")
        room, sequence, _, _, _, _, host, port = frames[0][:8]
        peer = (host, port)
        if peer != self.prefill_peer:
            raise ValueError("Unexpected KVServe prefill rank")
        if any(meta[:2] != [room, sequence] or meta[6:8] != [host, port] for meta in frames):
            raise ValueError("Inconsistent KVServe READY batch")
        ready_at = time.perf_counter_ns()
        with self.lock:
            state = self.rooms.get(room)
            if state is not None and state[2] is None:
                state[2] = (frames, ready_at)
                if self.restore_pool is not None and room % 8 == 6:
                    self.restore_pool.submit(self._restore_pending, room, state, True)
                return
        self._send_control(peer, ACK, [sequence, "cancelled"])

    def _handle_chunk(self, message):
        if (len(message) != 6 or self.manager.attn_tp_rank != 0 or not self.chunk_pages
                or self.stream_ready is None or not self.prefill_peer or not self._stream_pair_enabled()):
            raise ValueError("Unexpected chunk protocol")
        kind, room, seq, pages, lengths, port = message
        if (type(seq) is not bytes or len(seq) != 16 or type(port) is not int
                or not 0 < port < 65536 or type(room) is not int or room % 8 != 6
                or type(pages) is not list or not 0 < len(pages) <= 192 or len(pages)%4
                or type(lengths) is not list or len(lengths) != len(pages)
                or not all(type(n) is int and 15864 <= n <= 421760 for n in lengths)):
            raise ValueError("Malformed KVServe chunk")
        sequence = seq.hex()
        peer = (self.prefill_peer[0], port)
        at = time.perf_counter_ns()
        size = sum(lengths)
        with self.lock:
            pair = self.streamed_pairs.get(room)
            state = self.rooms.get(room)
            if pair is not None and state is pair["state"]:
                if (pair["sequence"] != sequence or pair["ack_peer"] != peer
                        or pair["last_queued"] or not pair.get("chunkable")):
                    raise ValueError("Mismatched chunk ownership")
                if kind == "P":
                    if "cut" in pair or len(pages) != self.chunk_pages:
                        raise ValueError("Unexpected chunk prefix")
                    offset = 0
                    pair["cut"] = len(pages)
                    pair["offset"] = (size + 63) & ~63
                    slot = 2
                else:
                    if "cut" not in pair or pair["cut"] + len(pages) not in (252,256):
                        raise ValueError("Missing or mismatched chunk prefix")
                    offset = pair["offset"]
                    slot = 1
                    pair["last_queued"] = True
                if offset + size > self.extra_wire.numel():
                    raise ValueError("Chunk bank overflow")
                meta = [room, sequence, pages, size, True, self.profile, *self.prefill_peer,
                        64*len(pages), "selected153-full-pd-v2", lengths, None, 0, 0, 0, 0]
                self.restore_pool.submit(self._restore_streamed_slot, pair, meta, slot, at, offset)
                return
        if kind == "T":
            self._send_control(peer, ACK, [sequence, "cancelled" if state is None else "error"])

    def _handle_streamed_ready(self, kind, meta, ack_port=None):
        if (not self._stream_pair_enabled() or self.restore_pool is None
                or self.extra_wire is None or self.split is None or len(meta) != 16):
            raise ValueError("Unexpected streamed KVServe frame")
        room, sequence, _, _, _, profile, host, port = meta[:8]
        peer = (host, port)
        if room % 8 != 6 or peer != self.prefill_peer or profile != self.profile:
            raise ValueError("Unexpected streamed KVServe peer or profile")
        if ack_port is not None and (os.getenv("KVSERVE_PD_ACK_LANE") != "1"
                                     or type(ack_port) is not int or not 0 < ack_port <= 65535):
            raise ValueError("Invalid streamed KVServe ACK endpoint")
        bank_offset = 0
        recognized=(meta[9]=="selected153-full-pd-v2" or
                    (getattr(self,"meta16",False) and meta[9]=="selected153-dense-pd-v49"))
        if kind=="high-last":
            bank_offset=(self.extra_wire.numel()//128)*64
            if (not getattr(self,"dual_bank",False) or self.manager.attn_tp_rank!=0
                    or self.manager.attn_tp_size not in (2,4,8) or not self.stream_ready or self.chunk_pages
                    or self.extra_wire.numel()!=421760*256 or self.runtime.wire.numel()!=self.extra_wire.numel()
                    or ack_port is None or len(meta[2]) not in (252,256) or meta[8]!=len(meta[2])*64
                    or not recognized or meta[11:]!=[None,0,0,0,0]
                    or meta[4] is not True or type(meta[3]) is not int or not 0<meta[3]<=bank_offset):
                raise ValueError("Invalid high second-slot transport")
            kind="last-slot"
        if kind == "high-slot":
            bank_offset = (self.runtime.wire.numel()//128)*64
            if (not (getattr(self, "window", 0) & 2) or self.manager.attn_tp_rank != 0
                    or self.manager.attn_tp_size not in (2,4,8) or self.chunk_pages or not self.stream_ready
                    or ack_port is None or len(meta[2]) != 256 or meta[8] != 16384
                    or not recognized or meta[11:] != [None,0,0,0,0]
                    or meta[4] is not True or type(meta[3]) is not int or not 0 < meta[3] <= bank_offset):
                raise ValueError("Invalid high-slot transport")
            kind = "first-slot"
        ack_peer = peer if ack_port is None else (host, ack_port)
        ready_at = time.perf_counter_ns()
        with self.lock:
            state = self.rooms.get(room)
            pair = self.streamed_pairs.get(room)
            if state is not None and kind == "first-slot":
                if pair is not None or state[2] is not None:
                    raise ValueError("Overlapping streamed KVServe pair")
                pair = {"state": state, "sequence": sequence, "ack_peer": ack_peer,
                        "first_status": None, "last_queued": False}
                if self.manager.attn_tp_rank == 0 and self.chunk_pages:
                    pair["chunkable"] = (len(meta[2]) == 256 and meta[9] == "selected153-full-pd-v2"
                                         and bool(meta[4]) and meta[11:] == [None, 0, 0, 0, 0])
                self.streamed_pairs[room] = pair
                self.restore_pool.submit(self._restore_streamed_slot, pair, meta, 0, ready_at, bank_offset)
                return
            if state is not None and pair is not None and kind == "last-slot":
                if (pair["sequence"] != sequence or pair["ack_peer"] != ack_peer
                        or pair["last_queued"] or "cut" in pair):
                    raise ValueError("Unexpected streamed KVServe pair sequence")
                pair["last_queued"] = True
                if bank_offset:
                    self.restore_pool.submit(self._restore_streamed_slot, pair, meta, 1, ready_at, bank_offset)
                else:
                    self.restore_pool.submit(self._restore_streamed_slot, pair, meta, 1, ready_at)
                return
        # A first-slot notification must never release either sender bank.
        if kind == "last-slot":
            self._send_control(ack_peer, ACK, [sequence, "cancelled" if state is None else "error"])

    @torch.inference_mode()
    def _restore_streamed_slot(self, pair, meta, slot, ready_at, offset=0):
        room, sequence = meta[:2]
        with self.restore_lock:
            with self.lock:
                state = self.rooms.get(room)
                live = state is pair["state"] and self.streamed_pairs.get(room) is pair
            begin = time.perf_counter_ns()
            status = "cancelled"
            if live:
                if slot == 0 or (pair["first_status"] == "ok" and
                                (slot != 1 or "cut" not in pair or pair.get("prefix_status") == "ok")):
                    wire = self.runtime.wire if slot == 0 else self.extra_wire
                    if offset:
                        wire = wire[offset:]
                    status = self._restore_frame(room, state, meta, wire)
                else:
                    status = "error"
            finished = time.perf_counter_ns()
            if slot == 0:
                pair["first_status"] = status
            elif slot == 2:
                pair["prefix_status"] = status
            else:
                with self.lock:
                    if self.streamed_pairs.get(room) is pair:
                        del self.streamed_pairs[room]
                self._send_control(pair["ack_peer"], ACK, [sequence, status])
            logger.info(
                "QWEN_STREAM_SLOT room=%d slot=%d ready_ns=%d restore_start_ns=%d restore_end_ns=%d ack_done_ns=%d status=%s",
                room, slot, ready_at, begin, finished, 0 if slot == 0 else time.perf_counter_ns(), status,
            )

    @torch.inference_mode()
    def restore(self, room):
        if self.restore_pool is None or room % 8 != 6:
            self._restore_pending(room, None, False)

    @torch.inference_mode()
    def _restore_pending(self, room, expected, early):
        # The same lock serializes scratch use and fences page release.
        # A queued task carries the room allocation it was submitted against.
        with self.restore_lock:
            with self.lock:
                state = self.rooms.get(room)
                if state is None or state[2] is None or (early and state is not expected):
                    return
                frames, ready_at = state[2]
                state[2] = None
            start = time.perf_counter_ns()
            _, sequence, _, _, _, _, host, port = frames[0][:8]
            status = "ok"
            for slot, meta in enumerate(frames):
                wire = self.runtime.wire if slot == 0 else self.extra_wire
                status = self._restore_frame(room, state, meta, wire)
                if status != "ok":
                    break
            finish = time.perf_counter_ns()
            self._send_control((host, port), ACK, [sequence, status])
            logger.info("QWEN_RESTORE_SCHEDULE room=%d early=%d frames=%d ready_wait_ms=%.3f restore_ms=%.3f ready_ns=%d restore_end_ns=%d",
                        room, early, len(frames), (start - ready_at) / 1e6, (finish - start) / 1e6, ready_at, finish)

    def _restore_frame(self, room, state, meta, wire):
        _, sequence, pages, size, compressed, profile, _, _ = meta[:8]
        runtime = self.runtime
        trace = TRACE_FRAME and self.trace_room in (None, room)
        if trace:
            self.trace_room = room
        status = "ok"
        try:
            raw_size = len(pages) * self.page_bytes
            if (
                profile != self.profile
                or type(compressed) is not bool
                or type(size) is not int
                or not 0 < size <= wire.numel()
            ):
                raise ValueError("Invalid KVServe LC frame")
            cursor = state[5] if len(state) == 6 else None
            prefix = (cursor is not None and type(pages) is list
                      and pages == state[3][cursor:cursor + len(pages)])
            if cursor is not None and (not pages or set(map(type, pages)) != {int}):
                raise ValueError("Invalid KVServe ordered page IDs")
            if not prefix:
                page_set = set(pages)
                if cursor is not None:
                    # Split or reordered traffic remains legal. Materialize
                    # prior completions once, then use the normal set path.
                    with self.lock:
                        state[1].update(state[3][:cursor])
                        state[5] = None
                if ((len(state) == 6 and len(page_set) != len(pages)) or not page_set.issubset(state[0])
                        or not page_set.isdisjoint(state[1])):
                    raise ValueError("Invalid KVServe LC frame")
            direct_ids = (getattr(self.split, "direct_ids", False) and type(pages) is list
                          and self.qsa_replica is None and self.qsa_int4 is None)
            if direct_ids:
                # Reuse the membership set. Keep wire order for the native
                # descriptor builder and reject bool/float aliases of page IDs.
                if (not pages or (not prefix and len(page_set) != len(pages))
                        or (cursor is None and set(map(type, pages)) != {int})
                        or min(pages) < 0 or max(pages) >= self.split.capacity):
                    raise ValueError("Invalid KVServe final destination IDs")
            pool=getattr(self,'restore_pool',None)
            bound=type(pool)is ExclusiveKVRestore and pool.owns(runtime)
            with (_noop_scope() if bound else torch.cuda.device(runtime.device)), (_noop_scope() if bound else torch.cuda.stream(runtime.stream)):
                indices = pages if direct_ids else (
                    list(pages) if getattr(self,"packet127",False) else self._indices(pages))
                drained = False
                try:
                    if self.split is not None:
                        if self.qsa_replica is not None:
                            same, kv_size = meta[16:18]
                            if type(same) is not bool or state[4] not in (None, same):
                                raise ValueError("Inconsistent QSA replica decision")
                            state[4] = same
                        if self.qsa_int4 is not None:
                            expected_qsa = (
                                self.qsa_int4.size(len(pages))
                                if same and self.manager.attn_tp_rank == 0 and room % 128 == 126 else 0
                            )
                            if type(kv_size) is not int or not 0 < kv_size <= size:
                                raise ValueError("Invalid KV payload length")
                            if expected_qsa:
                                qsa_start = (kv_size + 7) & ~7
                                if qsa_start + expected_qsa != size:
                                    raise ValueError("Invalid combined KV and QSA INT4 frame")
                                self.qsa_int4.apply(indices, wire[qsa_start:size], room, restore=True)
                            elif kv_size != size:
                                raise ValueError("Unexpected QSA payload")
                        else:
                            kv_size = size
                        if direct_ids:
                            self.split._restore_rows(indices, kv_size, meta[8:16], room, wire)
                        else:
                            self.split.restore(indices, kv_size, meta[8:16], room, wire=wire)
                        # SplitFrames.restore fences its result on every successful
                        # branch. QSA was queued on the same stream before it.
                        drained = getattr(self,"packet127",False) or active(room, RESTORE_FENCE)
                    elif self.mixhq is None:
                        if size >= raw_size if compressed else size != raw_size:
                            raise ValueError("Invalid KVServe LC payload length")
                        wire_sha = _digest(runtime.wire[:size]) if trace else ""
                        raw = runtime.decode(size, raw_size, compressed)
                        raw_sha = _digest(raw[:raw_size]) if trace else ""
                        for target, src in self._views(raw, len(pages)):
                            target.index_copy_(0, indices, src)
                        if trace:
                            after = torch.cat([torch.index_select(target, 0, indices).flatten()
                                               for target in self.pages])
                            logger.info("QWEN_LC_FRAME phase=restore room=%s seq=%s raw=%s wire=%s landed=%s",
                                        room, sequence, raw_sha, wire_sha, _digest(after))
                    else:
                        quantized, tail = self.mixhq.restore(
                            indices, meta[8], size, compressed, meta[9]
                        )
                finally:
                    if not drained:
                        runtime.stream.synchronize()
            if self.mixhq is not None:
                logger.info(
                    "KVServe Original MixHQ restored room=%s quantized_tokens=%d "
                    "raw_tail_bytes=%d tail_verified=%s",
                    room,
                    quantized,
                    tail,
                    bool(tail and runtime.verify_tail),
                )
            with self.lock:
                if prefix:
                    state[5] = cursor + len(pages)
                else:
                    state[1].update(page_set)
        except Exception as exc:
            logger.exception("LC_RESTORE_FAILURE room=%s pages=%s size=%s",room,len(pages),size)
            # If GPU writes cannot be drained, propagate the fatal device error
            # before the scheduler can recycle the destination pages.
            runtime.stream.synchronize()
            self.manager.record_failure(room, str(exc))
            self.manager.update_status(room, KVPoll.Failed)
            status = "error"
        return status

    def complete(self, room):
        with self.lock:
            state = self.rooms.get(room)
            if state is not None and len(state) == 6 and state[5] is not None:
                return state[5] == len(state[3])
            return state is not None and state[0] == state[1]

    def distribute_qsa(self, room):
        with self.lock:
            state = self.rooms.get(room)
        if state is None or state[0] != state[1] or state[4] is None:
            raise ValueError("Missing completed KVServe frame before QSA distribution")
        if state[4]:
            self.qsa_replica.distribute(room, state[3])

    def distribute_qsa_many(self, rooms):
        items = []
        with self.lock:
            for room in rooms:
                state = self.rooms.get(room)
                if state is None or state[0] != state[1] or state[4] is None:
                    raise ValueError("Missing completed KVServe frame before QSA distribution")
                if state[4]:
                    items.append((room, state[3]))
        self.qsa_replica.distribute_many(items)

    def forget(self, room):
        # A queued task may observe the missing room. A running task must finish
        # and drain its GPU stream before the scheduler can recycle these pages.
        with self.restore_lock:
            with self.lock:
                state = self.rooms.pop(room, None)
                self.streamed_pairs.pop(room, None)
        if state is not None and state[2] is not None:
            _, sequence, _, _, _, _, host, port = state[2][0][0][:8]
            self._send_control((host, port), ACK, [sequence, "cancelled"])
