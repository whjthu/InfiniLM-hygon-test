"""Connect the Flash pipeline to InfiniLM's ordinary HTTP routes and request types."""

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
import time

from fastapi import FastAPI
from infinilm.llm import FinishReason
from infinilm.llm.request import InferenceRequest, TokenOutput
from infinilm.server.inference_server import InferenceServer
from transformers import AutoTokenizer


class FlashProvider:
    def __init__(self, model, pipeline, max_context, prefill_chunk=0):
        self.pipeline = pipeline
        self.tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
        template = Path(model) / "chat_template.jinja"
        if not self.tokenizer.chat_template and template.is_file():
            self.tokenizer.chat_template = template.read_text(encoding="utf-8")
        self.lock = asyncio.Lock()
        self.max_context = max_context
        self.prefill_chunk = prefill_chunk
        self.direct_return = False
        self.single_token_moe = False
        self.profile_submodules = False
        self.step_timeout = None
        self.request_timeout = None
        self.accepting = True

    def is_healthy(self):
        return self.accepting

    def add_chat_request(self, messages, sampling_params, request_id, request_data=None,
                         add_generation_prompt=True, chat_template_kwargs=None):
        if not self.accepting:
            raise RuntimeError("Flash provider is unavailable")
        if sampling_params.top_k != 1 and sampling_params.temperature != 0.0:
            raise ValueError("This Flash provider supports greedy decoding")
        if sampling_params.stop:
            raise ValueError("Stop strings are unavailable in the initial Flash provider")
        normalized = []
        for item in messages:
            content = item["content"]
            if isinstance(content, list):
                if any(not isinstance(part, dict) or part.get("type") != "text" for part in content):
                    raise ValueError("The Flash provider accepts text messages")
                content = "".join(part["text"] for part in content)
            if not isinstance(content, str):
                raise ValueError("Expected a text message")
            normalized.append({**item, "content": content})
        options = {"enable_thinking": False, **(chat_template_kwargs or {})}
        prompt = self.tokenizer.apply_chat_template(normalized, tokenize=False,
                                                    add_generation_prompt=add_generation_prompt, **options)
        ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        limit = sampling_params.max_tokens
        if not limit or limit < 1 or not ids or len(ids) + limit > self.max_context:
            raise ValueError(f"Prompt + max_tokens must fit {self.max_context} tokens")
        trace = self.pipeline.timeline
        trace.record("http_request_admitted", request=request_id, input_tokens=len(ids))
        return InferenceRequest(request_id, prompt=prompt, prompt_token_ids=ids,
                                sampling_params=sampling_params, eos_token_ids=sorted(self.pipeline.eos),
                                request_data=request_data)

    def add_aborted_req(self, request, reason):
        if not request.is_finished():
            request.mark_finished(reason)

    async def _exchange(self, ids, position, timeout, *, prefill=False):
        task = asyncio.create_task(asyncio.to_thread(self.pipeline.exchange, ids, position,
                                                     prefill=prefill, direct_return=self.direct_return,
                                                     single_token_moe=self.single_token_moe,
                                                     profile_submodules=self.profile_submodules))
        try:
            return await asyncio.wait_for(asyncio.shield(task), timeout)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            # A stage collective must finish before any other request can replace its cache.
            await asyncio.shield(task)
            raise

    async def stream_request(self, request, timeout, request_timeout):
        trace = self.pipeline.timeline
        timeout = self.step_timeout or timeout
        request_timeout = self.request_timeout or request_timeout
        deadline = time.monotonic() + request_timeout
        async with self.lock:
            if not self.accepting:
                raise RuntimeError("Flash provider is unavailable")
            trace.record("http_request_dispatched", request=request.request_id, first_call=self.pipeline.call + 1)
            token_ids = []
            emitted = ""
            prompt = list(request.prompt_token_ids)
            limit = request.get_max_tokens()
            try:
                chunk = self.prefill_chunk or len(prompt)
                for position in range(0, len(prompt), chunk):
                    remain = deadline - time.monotonic()
                    if remain <= 0:
                        raise asyncio.TimeoutError
                    token = await self._exchange(prompt[position:position + chunk], position,
                                                 min(timeout, remain), prefill=True)
                for index in range(limit):
                    remain = deadline - time.monotonic()
                    if remain <= 0:
                        raise asyncio.TimeoutError
                    if index:
                        token = await self._exchange([token_ids[-1]], len(prompt) + index - 1,
                                                     min(timeout, remain))
                    token_ids.append(token)
                    request.append_generated_token_id(token)
                    eos = token in self.pipeline.eos and not request.sampling_params.ignore_eos
                    reason = FinishReason.EOS_TOKEN if eos else (FinishReason.LENGTH if index + 1 == limit else None)
                    decoded = self.tokenizer.decode(token_ids, skip_special_tokens=True,
                                                    clean_up_tokenization_spaces=False)
                    if reason is None:
                        decoded = decoded.rstrip("\ufffd")
                    if not decoded.startswith(emitted):
                        raise RuntimeError("Flash tokenizer changed a committed text prefix")
                    delta = decoded[len(emitted):]
                    emitted = decoded
                    request.generated_text = decoded
                    if reason is not None:
                        request.mark_finished(reason)
                    trace.record("http_token_emit", request=request.request_id, token_index=index,
                                 token=token, call=self.pipeline.call)
                    yield TokenOutput(request.request_id, token, delta, reason is not None, reason, decoded)
                    if reason is not None:
                        break
            except asyncio.TimeoutError:
                request.mark_finished(FinishReason.TIMEOUT)
                yield TokenOutput(request.request_id, -1, "", True, FinishReason.TIMEOUT, emitted)
            except asyncio.CancelledError:
                request.mark_finished(FinishReason.CANCELED)
                raise
            except Exception:
                self.accepting = False
                request.mark_finished(FinishReason.ERROR)
                raise
            finally:
                if not request.is_finished():
                    request.mark_finished(FinishReason.CANCELED)
                trace.record("http_request_return", request=request.request_id,
                             finish=request.finish_reason.value, output_tokens=len(token_ids),
                             last_call=self.pipeline.call)


class FlashInferenceServer(InferenceServer):
    def __init__(self, model, pipeline, *, port, max_context=128, max_tokens=16, prefill_chunk=0):
        super().__init__(model_path=str(model), device="hygon", dtype="bfloat16", max_tokens=max_tokens,
                         top_k=1, top_p=1.0, temperature=0.0, port=port, host="127.0.0.1")
        self.engine = FlashProvider(model, pipeline, max_context, prefill_chunk)
        self.model_id = "GLM-5.3-Flash-BF16"

    def _create_app(self):
        @asynccontextmanager
        async def lifespan(app):
            try:
                yield
            finally:
                self.engine.accepting = False

        app = FastAPI(lifespan=lifespan)
        self._register_routes(app)
        return app
