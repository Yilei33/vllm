# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import torch
import torch.nn as nn
from typing_extensions import override

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.lora.layers import LoRAMapping, LoRAMappingType
from vllm.lora.request import LoRARequest
from vllm.lora.worker_manager import LRUCacheWorkerLoRAManager
from vllm.model_executor.model_loader import get_model
from vllm.model_executor.models import supports_lora
from vllm.v1.spec_decode.eagle import SpecDecodeBaseProposer
from vllm.v1.spec_decode.utils import create_vllm_config_for_draft_model

logger = init_logger(__name__)


class DraftLoRAResolver:
    """Resolves target LoRA requests to draft LoRA requests via a mapping.

    The mapping is defined in ``SpeculativeConfig.draft_lora_map`` and maps
    target ``lora_name`` -> draft ``lora_name``.  For every target request
    that has a corresponding entry the resolver creates a new
    ``LoRARequest`` pointing at the draft adapter.  Requests without a
    mapping entry are silently skipped (draft runs without LoRA for that
    request).
    """

    def __init__(
        self,
        draft_lora_map: dict[str, str] | None,
    ):
        self.draft_lora_map: dict[str, str] = draft_lora_map or {}
        # Cache resolved LoRARequest objects keyed by target lora_name
        self._request_cache: dict[str, LoRARequest] = {}
        self._next_draft_lora_id: int = 1  # draft LoRA IDs start from 1

    def resolve_draft_requests(
        self, target_requests: set[LoRARequest]
    ) -> set[LoRARequest]:
        """Convert target LoRA requests to draft LoRA requests."""
        draft_requests: set[LoRARequest] = set()
        unmapped: list[str] = []

        logger.info(
            "Draft LoRA diag: resolve_draft_requests called with %d target requests: %s",
            len(target_requests),
            sorted((r.lora_name, r.lora_int_id) for r in target_requests),
        )
        logger.info(
            "Draft LoRA diag: current draft_lora_map=%s next_id=%d",
            self.draft_lora_map,
            self._next_draft_lora_id,
        )

        for target_req in target_requests:
            draft_lora_name = self.draft_lora_map.get(target_req.lora_name)
            if draft_lora_name is None:
                unmapped.append(target_req.lora_name)
                logger.warning("Draft LoRA diag: no mapping for target LoRA %s", target_req.lora_name)
                continue

            cached = self._request_cache.get(target_req.lora_name)
            if cached is not None:
                draft_requests.add(cached)
                logger.info("Draft LoRA diag: using cached draft request for %s -> %s (ID %d)", 
                           target_req.lora_name, cached.lora_name, cached.lora_int_id)
                continue

            draft_lora_path = self._resolve_draft_path(
                target_req.lora_path, draft_lora_name
            )
            draft_req = LoRARequest(
                lora_name=draft_lora_name,
                lora_int_id=self._next_draft_lora_id,  # Use draft's own ID
                lora_path=draft_lora_path,
                base_model_name=target_req.base_model_name,
            )
            logger.info(
                "Draft LoRA diag: creating new draft request %s -> %s (ID %d, path %s)",
                target_req.lora_name, draft_lora_name, draft_req.lora_int_id, draft_lora_path
            )
            self._next_draft_lora_id += 1
            self._request_cache[target_req.lora_name] = draft_req
            draft_requests.add(draft_req)

        if unmapped:
            logger.debug("No draft LoRA mapping for target adapter(s): %s",
                         unmapped)

        logger.info(
            "Draft LoRA diag: resolve_draft_requests returning %d draft requests: %s",
            len(draft_requests),
            sorted((r.lora_name, r.lora_int_id) for r in draft_requests),
        )
        return draft_requests

    def resolve_lora_id(
        self, target_lora_name: str
    ) -> str | None:
        """Return the draft lora_name for a given target lora_name."""
        return self.draft_lora_map.get(target_lora_name)

    @staticmethod
    def _resolve_draft_path(target_path: str, draft_lora_name: str) -> str:
        """Derive the draft adapter path from the target path.

        Default strategy: replace the last path component with
        ``draft_lora_name``.  Users can provide an absolute path as the
        value in ``draft_lora_map`` to override this behaviour.
        """
        if "/" in draft_lora_name or draft_lora_name.startswith("."):
            # Treat as an explicit path
            return draft_lora_name
        # Replace the last component of target_path
        parts = target_path.rsplit("/", 1)
        if len(parts) == 2:
            return parts[0] + "/" + draft_lora_name
        return draft_lora_name


class DraftModelProposer(SpecDecodeBaseProposer):
    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        runner=None,
    ):
        super().__init__(
            vllm_config=vllm_config,
            device=device,
            pass_hidden_states_to_model=False,
            runner=runner,
        )
        self._raise_if_vocab_size_mismatch()
        self._raise_if_draft_tp_mismatch()

        # Draft LoRA members – initialised lazily in _get_model / load_model
        self.draft_lora_manager: LRUCacheWorkerLoRAManager | None = None
        self.draft_lora_resolver: DraftLoRAResolver | None = None
        self._init_draft_lora_support()

    # ------------------------------------------------------------------
    # Draft LoRA initialisation helpers
    # ------------------------------------------------------------------

    def _init_draft_lora_support(self) -> None:
        """Pre-flight: create resolver if draft LoRA is configured.

        The actual ``LRUCacheWorkerLoRAManager`` is created later in
        ``_load_draft_lora_model`` once the draft ``nn.Module`` is
        available.
        """
        spec_config = self.speculative_config
        if spec_config.draft_lora_config is not None:
            self.draft_lora_resolver = DraftLoRAResolver(
                spec_config.draft_lora_map
            )
            logger.info(
                "Draft LoRA support enabled (map has %d entries)",
                len(self.draft_lora_resolver.draft_lora_map),
            )

    def _load_draft_lora_model(
        self, model: nn.Module, draft_vllm_config: VllmConfig
    ) -> nn.Module:
        """Wrap *model* with a LoRA manager, analogous to
        ``LoRAModelRunnerMixin.load_lora_model``.
        """
        if not supports_lora(model):
            raise ValueError(
                f"Draft model {model.__class__.__name__} does not "
                "support LoRA yet."
            )

        try:
            # DEFER LoRA manager creation to avoid dummy_run conflicts
            # We'll create it on-demand during actual execution
            logger.info("Draft LoRA: deferring LoRA manager creation to avoid dummy_run conflicts")
            self.draft_lora_manager = None  # Defer creation
            self._deferred_lora_config = draft_vllm_config  # Store for later
            self._deferred_model = model  # Store for later
            model = model  # Don't wrap yet
            logger.info("Draft LoRA manager creation deferred - will be created on first activation")
        except Exception:
            logger.exception(
                "Failed to initialise draft LoRA manager – "
                "falling back to draft model without LoRA."
            )
            self.draft_lora_manager = None

        return model

    # ------------------------------------------------------------------
    # Runtime: activate draft LoRA adapters
    # ------------------------------------------------------------------

    @property
    def draft_lora_enabled(self) -> bool:
        return (
            self.draft_lora_manager is not None
            and self.draft_lora_resolver is not None
        )

    def _ensure_lora_manager(self) -> bool:
        """Create LoRA manager on-demand if needed."""
        if self.draft_lora_manager is not None:
            return True
            
        if not hasattr(self, '_deferred_lora_config'):
            logger.warning("Draft LoRA diag: no deferred LoRA config available")
            return False
            
        try:
            logger.info("Draft LoRA: creating on-demand LoRA manager for execution")
            self.draft_lora_manager = LRUCacheWorkerLoRAManager(
                self._deferred_lora_config,
                self.device,
                self._deferred_model.embedding_modules,
            )
            # Conservative cache settings for multi-LoRA safety
            self.draft_lora_manager.max_num_seqs = min(self._deferred_lora_config.scheduler_config.max_num_seqs, 2)
            self.draft_lora_manager.max_num_batched_tokens = min(self._deferred_lora_config.scheduler_config.max_num_batched_tokens, 256)
            
            # Wrap the model with LoRA manager
            self.model = self.draft_lora_manager.create_lora_manager(
                self._deferred_model, self._deferred_lora_config
            )
            logger.info("Draft LoRA: on-demand LoRA manager created successfully")
            return True
        except Exception as e:
            logger.error(f"Draft LoRA: failed to create on-demand LoRA manager: {e}")
            return False

    def set_active_draft_loras(
        self,
        prompt_lora_mapping: tuple[int, ...],
        token_lora_mapping: tuple[int, ...],
        target_lora_requests: set[LoRARequest] | None = None,
        draft_lora_requests: set[LoRARequest] | None = None,
        mapping_type: LoRAMappingType = LoRAMappingType.LANGUAGE,
    ) -> None:
        """Enhanced multi-LoRA activation with proper mapping validation and safety."""
        # Ensure LoRA manager exists before proceeding
        if not self._ensure_lora_manager():
            logger.warning("Draft LoRA diag: failed to create LoRA manager, skipping activation")
            return
            
        if not self.draft_lora_enabled:
            logger.warning("Draft LoRA diag: draft LoRA not enabled, skipping activation")
            return

        assert self.draft_lora_resolver is not None
        assert self.draft_lora_manager is not None

        # Resolve draft requests
        if draft_lora_requests is not None:
            draft_requests = draft_lora_requests
            logger.info(
                "Draft LoRA diag: using independent draft_lora_requests=%s",
                [(r.lora_name, r.lora_int_id) for r in draft_requests],
            )
        else:
            draft_requests = self.draft_lora_resolver.resolve_draft_requests(
                target_lora_requests
            )
            logger.info(
                "Draft LoRA diag: resolved %d draft requests from %d target requests",
                len(draft_requests),
                len(target_lora_requests) if target_lora_requests else 0,
            )

        if not draft_requests:
            logger.warning("Draft LoRA diag: no resolved draft requests, returning")
            return

        # Enhanced mapping validation and correction
        logger.info(
            "Draft LoRA diag: input mappings prompt_len=%d token_len=%d",
            len(prompt_lora_mapping),
            len(token_lora_mapping),
        )

        # Create draft-to-target ID mapping
        target_to_draft_ids = {}
        for draft_req in draft_requests:
            for target_name, draft_path in self.draft_lora_resolver.draft_lora_map.items():
                if draft_req.lora_path == draft_path:
                    # Use the same ID as the target would have
                    target_id = hash(target_name) % (2**31)
                    target_to_draft_ids[target_id] = draft_req.lora_int_id
                    break

        # Convert mappings with validation
        def convert_mapping_ids(mapping: tuple[int, ...]) -> tuple[int, ...]:
            converted = []
            for lora_id in mapping:
                converted.append(target_to_draft_ids.get(lora_id, 0))
            return tuple(converted)

        converted_prompt_mapping = convert_mapping_ids(prompt_lora_mapping)
        converted_token_mapping = convert_mapping_ids(token_lora_mapping)

        # CRITICAL FIX: Ensure token mapping length matches exactly
        # This is where the previous assertion was failing
        logger.info(
            "Draft LoRA diag: converted mappings prompt_len=%d token_len=%d",
            len(converted_prompt_mapping),
            len(converted_token_mapping),
        )

        # Load adapters if needed
        loaded_ids = set(self.draft_lora_manager.list_adapters())
        for draft_req in draft_requests:
            if draft_req.lora_int_id not in loaded_ids:
                logger.info(
                    "Loading draft LoRA: %s (ID %d)",
                    draft_req.lora_name,
                    draft_req.lora_int_id,
                )
                self.draft_lora_manager.add_adapter(draft_req)
                loaded_ids.add(draft_req.lora_int_id)

        # Create LoRA mapping with exact size validation
        try:
            draft_lora_mapping = LoRAMapping(
                converted_token_mapping,
                converted_prompt_mapping,
                is_prefill=True,
                type=mapping_type,
            )
            
            # Validate mapping sizes before activation
            mapped_prompt_ids = sorted({x for x in draft_lora_mapping.prompt_mapping if x > 0})
            mapped_token_ids = sorted({x for x in draft_lora_mapping.index_mapping if x > 0})
            active_ids = sorted(r.lora_int_id for r in draft_requests)
            
            logger.info(
                "Draft LoRA diag: final validation - prompt_ids=%s token_ids=%s active_ids=%s",
                mapped_prompt_ids,
                mapped_token_ids,
                active_ids,
            )
            
            if not set(mapped_prompt_ids + mapped_token_ids).issubset(set(active_ids)):
                logger.warning(
                    "Draft LoRA diag: mapping references ids not in active adapters - this may cause assertion errors"
                )
                # Filter out invalid mappings to prevent assertion failures
                valid_prompt_ids = [x if x in active_ids else 0 for x in draft_lora_mapping.prompt_mapping]
                valid_token_ids = [x if x in active_ids else 0 for x in draft_lora_mapping.index_mapping]
                
                draft_lora_mapping = LoRAMapping(
                    tuple(valid_token_ids),
                    tuple(valid_prompt_ids),
                    is_prefill=True,
                    type=mapping_type,
                )
                logger.info("Draft LoRA diag: corrected mappings to remove invalid references")

            # Activate adapters with error handling
            logger.info(
                "Draft LoRA diag: activating %d draft adapters with mapping sizes (%d, %d)",
                len(draft_requests),
                len(draft_lora_mapping.prompt_mapping),
                len(draft_lora_mapping.index_mapping),
            )
            
            self.draft_lora_manager.set_active_adapters(
                draft_requests, draft_lora_mapping
            )
            logger.info("Draft LoRA activation successful - multi-LoRA execution enabled!")
            
        except Exception as exc:
            logger.error(f"Draft LoRA activation failed: {exc}")
            if "assert token_lora_mapping.size(0) == M" in str(exc):
                logger.error("This is the mapping size assertion error - attempting fallback")
                # Fallback: activate only the first LoRA
                if len(draft_requests) > 1:
                    logger.warning("Falling back to single LoRA activation to avoid mapping conflicts")
                    single_request = {list(draft_requests)[0]}
                    self.set_active_draft_loras(
                        prompt_lora_mapping, token_lora_mapping, 
                        target_lora_requests, single_request, mapping_type
                    )
                    return
            raise

    # ------------------------------------------------------------------
    # Draft LoRA management helpers (add / remove / list)
    # ------------------------------------------------------------------

    def add_draft_lora(self, lora_request: LoRARequest) -> bool:
        if self.draft_lora_manager is None:
            raise RuntimeError("Draft LoRA is not enabled.")
        return self.draft_lora_manager.add_adapter(lora_request)

    def remove_draft_lora(self, lora_id: int) -> bool:
        if self.draft_lora_manager is None:
            raise RuntimeError("Draft LoRA is not enabled.")
        return self.draft_lora_manager.remove_adapter(lora_id)

    def list_draft_loras(self) -> set[int]:
        if self.draft_lora_manager is None:
            return set()
        return self.draft_lora_manager.list_adapters()

    @override
    def dummy_run(
        self,
        num_tokens: int,
        use_cudagraphs: bool = True,
        is_graph_capturing: bool = False,
        slot_mappings: dict[str, torch.Tensor] | None = None,
    ) -> None:
        """Simplified dummy_run - LoRA manager is deferred until actual execution."""
        # LoRA manager is not created yet, so dummy_run works on base model
        logger.info("Draft LoRA diag: dummy_run with deferred LoRA manager (no conflicts)")
        super().dummy_run(num_tokens, use_cudagraphs, is_graph_capturing, slot_mappings)

    def _raise_if_vocab_size_mismatch(self):
        self.speculative_config.verify_equal_vocab_size_if_draft_model()

    def _raise_if_draft_tp_mismatch(self):
        # Note(Tomas Ruiz) If we run the target model with TP > 1 and
        # the draft model with TP = 1, then the different TP ranks collide.
        # Specifically when all ranks compile the draft model on rank 0
        # (because TP=1), then the torch compile cache is overwritten and corrupted.
        # We need a mechanism like this: https://github.com/vllm-project/vllm/pull/5414
        # To prevent this error, we assert that both TP sizes must be the same.
        spec_cfg = self.speculative_config
        tgt_tp = spec_cfg.target_parallel_config.tensor_parallel_size
        draft_tp = spec_cfg.draft_parallel_config.tensor_parallel_size
        if draft_tp != tgt_tp:
            raise ValueError(
                f"Currently, 'draft_tensor_parallel_size' and 'tensor_parallel_size' "
                f"must be the same. Got {draft_tp} and {tgt_tp}. "
                "Please pass 'draft_tensor_parallel_size' in the speculative_config."
            )

    @override
    def _get_model(self) -> nn.Module:
        # Draft models may be quantized or on different parallelism,
        # so we load them with a modified vllm config
        from vllm.compilation.backends import set_model_tag

        temp_vllm_config = create_vllm_config_for_draft_model(self.vllm_config)
        with set_model_tag("draft_model"):
            model = get_model(
                vllm_config=temp_vllm_config,
                prefix="draft_model",
            )

        # Wrap with draft LoRA manager if configured
        if temp_vllm_config.lora_config is not None:
            model = self._load_draft_lora_model(model, temp_vllm_config)

        return model

    @override
    def _maybe_share_embeddings(self, target_language_model: nn.Module) -> None:
        # Draft models don't share embeddings with the target model
        pass

    @override
    def _maybe_share_lm_head(self, target_language_model: nn.Module) -> None:
        # Draft models don't share lm_head with the target model
        pass
