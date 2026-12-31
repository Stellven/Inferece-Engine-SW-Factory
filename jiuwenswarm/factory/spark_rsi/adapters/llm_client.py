"""Phase A global serial LLM RPC mutex & client (adapters/llm_client.py).

Forces strictly serial execution across ``SVC_QWEN3_30B`` (qwen3-coder-30b-a3b) and
``SVC_LFM25_24B`` (lfm2.5-24b-a2b) using both an in-process threading lock and a
cross-process POSIX ``flock`` file lock so concurrent requests never contend for
DGX Spark's 273 GB/s unified memory bandwidth or overlap with SM121 compilation (F11).
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import threading
import urllib.error
import urllib.request
from typing import Any, Callable, Sequence

try:
    import fcntl
except ImportError:
    fcntl = None

_PROCESS_SERIAL_LOCK = threading.Lock()
_DEFAULT_QWEN3_URL = 'http://127.0.0.1:18081/v1'
_DEFAULT_LFM25_URL = 'http://127.0.0.1:18082/v1'


@contextmanager
def global_serial_inference_lock(lock_dir: str | Path | None = None):
    """Acquire process-wide + host-file mutex ensuring strictly 1 active Phase A RPC/build."""
    resolved_dir = Path(
        lock_dir
        or os.environ.get('SPARK_RSI_LOCK_DIR')
        or (Path(os.environ.get('FACTORY_HOME', '~/.jiuwenswarm-factory')).expanduser() / 'locks')
    )
    resolved_dir.mkdir(parents=True, exist_ok=True)
    lock_file = resolved_dir / 'spark_rsi_phase_a_serial.lock'
    with _PROCESS_SERIAL_LOCK:
        if fcntl is None:
            yield
            return
        with lock_file.open('a+b') as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


class SerialPhaseALlmClient:
    """Serialized HTTP OpenAI-compatible client for ``SVC_QWEN3_30B`` and ``SVC_LFM25_24B``."""

    def __init__(
        self,
        *,
        qwen3_base_url: str | None = None,
        lfm25_base_url: str | None = None,
        qwen3_model: str | None = None,
        lfm25_model: str | None = None,
        lock_dir: str | Path | None = None,
        timeout_s: float = 180.0,
        transport_fn: Callable[[str, dict[str, Any], float], dict[str, Any]] | None = None,
    ):
        self.qwen3_base_url = (
            qwen3_base_url
            or os.environ.get('SPARK_RSI_QWEN3_BASE_URL')
            or os.environ.get('FACTORY_ACTOR_OPENAI_BASE_URL')
            or _DEFAULT_QWEN3_URL
        ).rstrip('/')
        self.lfm25_base_url = (
            lfm25_base_url
            or os.environ.get('SPARK_RSI_LFM25_BASE_URL')
            or os.environ.get('FACTORY_REVIEW_OPENAI_BASE_URL')
            or _DEFAULT_LFM25_URL
        ).rstrip('/')
        self.qwen3_model = qwen3_model or os.environ.get('SPARK_RSI_QWEN3_MODEL') or 'qwen3-coder-30b-a3b'
        self.lfm25_model = lfm25_model or os.environ.get('SPARK_RSI_LFM25_MODEL') or 'lfm2.5-24b-a2b'
        self.lock_dir = lock_dir
        self.timeout_s = float(timeout_s)
        self._transport_fn = transport_fn

    def _post_chat(self, base_url: str, body: dict[str, Any]) -> dict[str, Any]:
        endpoint = f'{base_url}/chat/completions'
        if self._transport_fn is not None:
            return self._transport_fn(endpoint, body, self.timeout_s)
        raw = json.dumps(body, ensure_ascii=False).encode('utf-8')
        req = urllib.request.Request(
            endpoint,
            data=raw,
            headers={'Content-Type': 'application/json'},
            method='POST',
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode('utf-8'))

    @staticmethod
    def _extract_content(response: dict[str, Any]) -> str:
        choices = response.get('choices') or []
        if not choices or not isinstance(choices[0], dict):
            raise ValueError('Malformed chat completion response: missing choices')
        msg = choices[0].get('message') or {}
        content = msg.get('content')
        if not isinstance(content, str):
            raise ValueError('Malformed chat completion response: non-string content')
        return content

    def call_qwen3_serial(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_tokens: int = 4096,
    ) -> str:
        """Execute a globally serialized RPC against ``SVC_QWEN3_30B`` ([E11a], [E11b])."""
        body = {
            'model': self.qwen3_model,
            'messages': list(messages),
            'temperature': 0.0,
            'max_tokens': int(max_tokens),
        }
        with global_serial_inference_lock(self.lock_dir):
            resp = self._post_chat(self.qwen3_base_url, body)
        return self._extract_content(resp)

    def call_lfm25_serial(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_tokens: int = 3072,
    ) -> str:
        """Execute a globally serialized RPC against ``SVC_LFM25_24B`` ([E15a-d])."""
        body = {
            'model': self.lfm25_model,
            'messages': list(messages),
            'temperature': 0.0,
            'max_tokens': int(max_tokens),
        }
        with global_serial_inference_lock(self.lock_dir):
            resp = self._post_chat(self.lfm25_base_url, body)
        return self._extract_content(resp)

    def check_semantic_duplicate_lfm25(
        self,
        candidate_diff: str,
        historical_diff: str,
        ngram_similarity: float,
    ) -> bool:
        """Conditional heterogeneous L0 novelty adjudication via ``SVC_LFM25_24B`` ([E15a])."""
        prompt = (
            f'3-gram Jaccard similarity={ngram_similarity:.3f}.\n'
            'Compare CANDIDATE_DIFF against HISTORICAL_DIFF for llama.cpp on NVIDIA GB10 SM121.\n'
            'Reply with strict JSON: {"duplicate": true|false, "reason": "<short>"}.\n\n'
            f'=== CANDIDATE_DIFF ===\n{candidate_diff[:4000]}\n\n'
            f'=== HISTORICAL_DIFF ===\n{historical_diff[:4000]}'
        )
        reply = self.call_lfm25_serial(
            [
                {
                    'role': 'system',
                    'content': (
                        'You are a strict C++/CUDA patch deduplication judge. '
                        'Keep internal reasoning under 3 brief sentences, then output strict JSON only.'
                    ),
                },
                {'role': 'user', 'content': prompt},
            ],
            max_tokens=2048,
        )
        match = re.search(r'\{.*\}', reply, re.DOTALL)
        if not match:
            return True
        parsed = json.loads(match.group(0))
        return bool(parsed.get('duplicate', True))

    def review_patch_lfm25(
        self,
        candidate_diff: str,
        *,
        capsule_id: str,
        allowed_touches: Sequence[str],
    ) -> tuple[bool, str]:
        """Heterogeneous L1 pre-build diff review via ``SVC_LFM25_24B`` ([E15b], [E16a-b], F03)."""
        prompt = (
            f'Capsule: {capsule_id}\nAllowed files: {", ".join(allowed_touches)}\n'
            'Audit this llama.cpp SM121 C++/CUDA diff for out-of-bounds memory access, '
            'missing warp/block synchronization, or no-op/fake gaming.\n'
            'Reply with strict JSON: {"approved": true|false, "reason": "<concise finding>"}.\n\n'
            f'{candidate_diff[:8000]}'
        )
        reply = self.call_lfm25_serial(
            [
                {
                    'role': 'system',
                    'content': (
                        'You are a heterogeneous CUDA SM121 safety reviewer. '
                        'Keep internal reasoning under 3 brief sentences, then output strict JSON only.'
                    ),
                },
                {'role': 'user', 'content': prompt},
            ],
            max_tokens=3072,
        )
        match = re.search(r'\{.*\}', reply, re.DOTALL)
        if not match:
            return False, 'Reviewer returned non-JSON verdict'
        parsed = json.loads(match.group(0))
        approved = bool(parsed.get('approved', False))
        reason = str(parsed.get('reason') or ('approved' if approved else 'rejected by reviewer'))
        return approved, reason

    def extract_wave_tactics_lfm25(self, card_json: str, feedback: str | None = None) -> str:
        """Post-wave tactic distillation via ``SVC_LFM25_24B`` reading ONLY ``WaveAttributionCard`` ([E15d])."""
        user_msg = (
            'Distill 1 to 3 GB10 SM121 hardware optimization tactics from this WaveAttributionCard JSON.\n'
            'Output ONLY a JSON array of objects: '
            '[{"polarity": "DO"|"AVOID"|"CONSTRAINT", "capsule_id": "<cc>", '
            '"hypothesis": "<str>", "lesson": "<str>", "evidence_node_ids": ["<id_from_valid_evidence_ids>"]}].\n\n'
            f'WaveAttributionCard:\n{card_json}'
        )
        if feedback:
            user_msg += f'\n\nPREVIOUS_ATTEMPT_ERROR:\n{feedback}'
        return self.call_lfm25_serial(
            [
                {
                    'role': 'system',
                    'content': (
                        'You distill strictly evidence-grounded GPU kernel tactics. '
                        'Keep internal reasoning under 3 brief sentences, then output strict JSON array only.'
                    ),
                },
                {'role': 'user', 'content': user_msg},
            ],
            max_tokens=4096,
        )
