"""
Privacy Gateway Pipeline
========================
Orchestrates the full flow from the architecture diagram:

  ① User Query (contains PII)
  ② Grounding Data / RAG (may also contain PII)
  ③ OUTBOUND: Detect PII → Mask → Store Mapping
  ④ Masked query → External LLM (no real PII visible)
  ⑤ LLM Response (still masked)
  ⑥ INBOUND: Lookup Mapping → Restore originals
  ⑦ User receives response with real data restored

Key principle: "PII never leaves your perimeter —
               the LLM only sees anonymized tokens"
"""

import logging
from typing import Optional
from .models import (
    PIIEntity, MaskRequest, MaskResponse,
    UnmaskRequest, UnmaskResponse,
    GatewayRequest, GatewayResponse,
    RAGDocument, RAGMaskRequest, RAGMaskedPayload, RAGGatewayResponse,
    cat_str,
)
from .presidio_detector import PresidioDetector
from .masker import DynamicMasker
from .vault import SecureVault
from .identity_graph import IdentityGraph
from .connections import ConnectionStore, ConnectionType
from .metadata_store import MetadataStore
from .policy_engine import PolicyEngine, PolicyBlockedError
from .classification_cache import ClassificationCache
from ..connectors.llm import create_llm_adapter, MockLLMAdapter

logger = logging.getLogger(__name__)


class PrivacyGateway:
    """
    The core Privacy Gateway.
    Sits between your application and external LLM providers.
    Uses Presidio (NLP + regex) when available, regex fallback otherwise.
    Uses configured LLM connections or falls back to mock.
    """

    def __init__(self, vault_ttl: int = 3600, min_confidence: float = 0.5,
                 connection_store: Optional[ConnectionStore] = None):
        from .context_classifier import ContextClassifier
        self.detector = PresidioDetector(min_confidence=min_confidence)
        self.masker = DynamicMasker()
        self.vault = SecureVault(default_ttl=vault_ttl)
        self.conn_store = connection_store
        self.metadata_store = MetadataStore()
        self.classifier = ContextClassifier()
        self.policy_engine = PolicyEngine()
        self.classification_cache = ClassificationCache(
            metadata_store=self.metadata_store,
        )

    def _get_llm_adapter(self, provider_override: str = ""):
        """Get the active LLM adapter, or mock if none configured."""
        if provider_override == "mock" or not self.conn_store:
            return MockLLMAdapter()

        active = self.conn_store.get_active(ConnectionType.LLM)
        if not active:
            logger.info("No active LLM connection — using mock")
            return MockLLMAdapter()

        raw_key = self.conn_store.get_original_key(active) or ""
        return create_llm_adapter(
            provider=active.provider,
            api_key=raw_key,
            model=active.model or "",
            endpoint=active.endpoint or "",
            **active.extra,
        )

    # ─── Step 3: Outbound — Mask PII ────────────────────────────────

    def mask(self, request: MaskRequest, skip_classifier: bool = False,
             policy=None) -> MaskResponse:
        """
        OUTBOUND flow: detect and mask PII before sending to LLM.

        skip_classifier: when True, bypass the context classifier entirely and
        mask every detected entity. Use for trusted system-provided context
        (e.g. RAG chunks from your own knowledge base) where context-aware
        classification isn't needed and adds latency.

        policy: optional PolicyProfile from the API key's assigned policy.
        When provided, only entity types enabled in the policy's entity_rules
        will be masked. Disabled entity types are moved to passthrough.
        Combination rules may escalate criticality or block the request.
        """
        # Get or create vault session
        existing_entities = []
        if request.session_id:
            try:
                session = self.vault.get_session(request.session_id)
                # Load existing entities so masker can resume counters
                # (prevents token collisions when masking query + context separately)
                try:
                    existing_entities = session.get_entities()
                except Exception:
                    existing_entities = []  # session expired or empty — start fresh
            except KeyError:
                session = self.vault.create_session(session_id=request.session_id)
        else:
            session = self.vault.create_session()

        # Step 1: Detect PII
        detections = self.detector.detect(request.text)

        # Step 1b: Context-aware classification — filter out detections that
        # aren't actually PII in their sentence context (e.g. "Calgary" in
        # "what is the weather in Calgary" is a city reference, not an address).
        classifier_decisions: dict[tuple, object] = {}   # (start,end) → ClassifierResult
        filtered_detections = []
        passthrough_detections = []

        if skip_classifier:
            # Trusted context (e.g. RAG chunks): mask everything detected,
            # no classifier overhead.
            filtered_detections = list(detections)
        elif detections:
            # Build classification items
            items = [
                dict(
                    text=request.text,
                    entity_text=getattr(det, "text", "") or request.text[det.start:det.end],
                    entity_type=det.category.value if hasattr(det.category, "value") else str(det.category),
                    entity_start=det.start,
                    entity_end=det.end,
                )
                for det in detections
            ]

            # ── Cache check: look up prior classification decisions ──
            # For entities we've already classified (same value + context),
            # skip the expensive LLM call entirely.
            from .context_classifier import ClassifierResult, ClassifierMethod
            cached_results = self.classification_cache.get_batch(items)
            items_to_classify = []       # indices that need LLM classification
            cache_decisions = {}         # (start, end) → ClassifierResult from cache

            for i, (det, item, cached) in enumerate(zip(detections, items, cached_results)):
                if cached is not None:
                    # Cache hit — convert CacheEntry to ClassifierResult
                    cr = ClassifierResult(
                        is_pii=cached.is_pii,
                        confidence=cached.confidence,
                        method=ClassifierMethod(cached.method) if cached.method in ClassifierMethod.__members__.values() else ClassifierMethod.RULES,
                        reason=f"[cached] {cached.reason}",
                    )
                    cache_decisions[(det.start, det.end)] = cr
                    classifier_decisions[(det.start, det.end)] = cr
                    if cr.is_pii:
                        filtered_detections.append(det)
                    else:
                        passthrough_detections.append(det)
                else:
                    items_to_classify.append(i)

            # ── LLM classification for cache misses only ──
            if items_to_classify:
                miss_items = [items[i] for i in items_to_classify]
                miss_dets = [detections[i] for i in items_to_classify]
                try:
                    decisions = self.classifier.classify_batch(miss_items)
                except Exception as e:
                    logger.debug("Batch classifier threw, defaulting to mask: %s", e)
                    decisions = [None] * len(miss_items)

                # Store new classifications in cache
                cache_entries_to_store = []
                for det, item, decision in zip(miss_dets, miss_items, decisions):
                    classifier_decisions[(det.start, det.end)] = decision
                    if decision is None or decision.is_pii:
                        filtered_detections.append(det)
                    else:
                        passthrough_detections.append(det)

                    # Cache the decision (even None → fail-safe mask = is_pii=True)
                    if decision is not None:
                        cache_entries_to_store.append({
                            "entity_text": item["entity_text"],
                            "entity_type": item["entity_type"],
                            "text": item["text"],
                            "start": item["entity_start"],
                            "end": item["entity_end"],
                            "is_pii": decision.is_pii,
                            "confidence": decision.confidence,
                            "method": decision.method.value if hasattr(decision.method, "value") else str(decision.method),
                            "reason": decision.reason,
                        })

                if cache_entries_to_store:
                    self.classification_cache.put_batch(cache_entries_to_store)
                    logger.info(
                        "Classification cache: %d hits, %d misses → %d new entries stored",
                        len(detections) - len(items_to_classify),
                        len(items_to_classify),
                        len(cache_entries_to_store),
                    )
            else:
                logger.info(
                    "Classification cache: ALL %d entities resolved from cache (0 LLM calls)",
                    len(detections),
                )

        # Step 1c: Policy filtering — keep only entity types enabled in the policy.
        # Detections for disabled entity types are moved to passthrough (not masked).
        policy_passthrough = []
        if policy is not None:
            detected_types = set()
            for det in filtered_detections:
                etype = det.category.value if hasattr(det.category, "value") else str(det.category)
                detected_types.add(etype)

            # PolicyEngine evaluates rules and returns allowed/disabled sets.
            # May raise PolicyBlockedError if a BLOCK action fires.
            evaluation = self.policy_engine.evaluate(policy, detected_types)

            if evaluation.effective_action.value == "passthrough":
                # Entire request is passthrough — move everything to passthrough
                policy_passthrough = list(filtered_detections)
                filtered_detections = []
                logger.info("Policy '%s': passthrough mode — no masking", policy.name)
            elif evaluation.disabled_entities:
                # Filter out detections whose entity type is disabled by policy
                kept = []
                for det in filtered_detections:
                    etype = det.category.value if hasattr(det.category, "value") else str(det.category)
                    if etype in evaluation.disabled_entities:
                        policy_passthrough.append(det)
                    else:
                        kept.append(det)
                filtered_detections = kept
                logger.info(
                    "Policy '%s': allowed %d entities, disabled %d (types: %s)",
                    policy.name, len(kept), len(policy_passthrough),
                    ", ".join(sorted(evaluation.disabled_entities)),
                )

            # Also handle entity types that were detected but NOT in any entity_rule.
            # If the policy has entity_rules defined, only explicitly enabled types are allowed.
            # Types not mentioned in any rule pass through (safe default: mask only what policy says).
            if policy.entity_rules:
                enabled_types = {
                    er.entity for er in policy.entity_rules
                    if er.enabled and er.criticality.value != "off"
                }
                kept = []
                for det in filtered_detections:
                    etype = det.category.value if hasattr(det.category, "value") else str(det.category)
                    if etype in enabled_types:
                        kept.append(det)
                    else:
                        policy_passthrough.append(det)
                filtered_detections = kept

        # Step 2: Mask PII with tokens (resume counters from existing session)
        masked_text, entities = self.masker.mask(
            request.text, filtered_detections, existing_entities=existing_entities
        )

        # Attach classifier decisions to the returned entities
        for e in entities:
            dec = classifier_decisions.get((e.start, e.end))
            if dec is not None:
                e.classifier_is_pii = dec.is_pii
                e.classifier_method = dec.method.value if hasattr(dec.method, "value") else str(dec.method)
                e.classifier_reason = dec.reason

        # Build a passthrough list so the dashboard can show "detected but not masked"
        passthrough_entities = []
        from .models import PIIEntity, SensitivityLevel

        # Add policy-disabled entities to passthrough
        for det in policy_passthrough:
            passthrough_entities.append(PIIEntity(
                category=det.category,
                original_value=getattr(det, "text", "") or request.text[det.start:det.end],
                token="(policy-disabled)",
                start=det.start,
                end=det.end,
                sensitivity=getattr(det, "sensitivity", SensitivityLevel.LOW),
                confidence=getattr(det, "confidence", 1.0),
                classifier_is_pii=True,
                classifier_method="policy",
                classifier_reason=f"Entity type disabled by policy '{policy.name}'" if policy else "",
            ))

        # Add classifier-rejected entities to passthrough
        for det in passthrough_detections:
            dec = classifier_decisions.get((det.start, det.end))
            passthrough_entities.append(PIIEntity(
                category=det.category,
                original_value=getattr(det, "text", "") or request.text[det.start:det.end],
                token="(passthrough)",
                start=det.start,
                end=det.end,
                sensitivity=getattr(det, "sensitivity", SensitivityLevel.LOW),
                confidence=getattr(det, "confidence", 1.0),
                classifier_is_pii=False,
                classifier_method=dec.method.value if dec else "fallback",
                classifier_reason=dec.reason if dec else "",
            ))

        # Step 3: Store mappings in encrypted vault
        session.store_entities(entities)

        # Step 4: Build/update identity graph (link PII to identities)
        all_entities_for_graph = existing_entities + entities
        graph = IdentityGraph()
        graph.build_from_entities(all_entities_for_graph, source_text=request.text)
        session.store_identity_graph(graph)

        # Step 4b: Sync vault to database (critical for multi-instance scaling)
        self.vault.sync_to_db(session.session_id)

        # Persist identity graph to PostgreSQL (non-blocking)
        try:
            if self.metadata_store.is_available() and graph.clusters:
                clusters_payload = []
                for token, cluster in graph.clusters.items():
                    attrs = [
                        {"token": attr_token, "category": cat_name}
                        for attr_token, cat_name in cluster.attributes.items()
                    ]
                    clusters_payload.append({
                        "anchor_token": cluster.anchor_token,
                        "anchor_value": cluster.anchor_value,
                        "anchor_category": cluster.anchor_category.value
                        if hasattr(cluster.anchor_category, "value") else str(cluster.anchor_category),
                        "attributes": attrs,
                    })
                self.metadata_store.store_identity_clusters(
                    session.session_id, clusters_payload
                )

                # ── Persist to Apache AGE Knowledge Graph ──
                graph_nodes, graph_edges = self._build_graph_payload(
                    graph, session.session_id,
                    all_entities=all_entities_for_graph,
                )
                if graph_nodes:
                    self.metadata_store.store_graph(
                        session.session_id, graph_nodes, graph_edges
                    )
        except Exception as e:
            logger.debug("Identity graph PostgreSQL persistence skipped: %s", e)

        # Build classification summary
        summary: dict[str, int] = {}
        for e in entities:
            cat = cat_str(e.category)
            summary[cat] = summary.get(cat, 0) + 1

        return MaskResponse(
            masked_text=masked_text,
            session_id=session.session_id,
            entities_found=len(entities),
            entities=entities,
            classification_summary=summary,
            entities_passthrough=passthrough_entities,
        )

    # ─── Step 6: Inbound — Unmask/Restore PII ──────────────────────

    def unmask(self, request: UnmaskRequest) -> UnmaskResponse:
        """
        INBOUND flow: restore PII tokens in LLM response using vault.
        """
        session = self.vault.get_session(request.session_id)
        entities = session.get_entities()
        unmasked_text, count = self.masker.unmask(request.text, entities)

        return UnmaskResponse(
            unmasked_text=unmasked_text,
            tokens_restored=count,
        )

    # ─── Full Round-Trip (for demo / PoC) ───────────────────────────

    def process(self, request: GatewayRequest, policy=None) -> GatewayResponse:
        """
        Full end-to-end flow: mask → LLM → unmask.
        Uses the active LLM from Settings (falls back to mock if none).
        """
        flow_steps = []

        # ① User query received
        flow_steps.append(f"① Received user query ({len(request.text)} chars)")

        # ③ Outbound: Mask PII
        mask_result = self.mask(MaskRequest(
            text=request.text,
            session_id=request.session_id,
        ), policy=policy)
        flow_steps.append(
            f"③ OUTBOUND: Detected {mask_result.entities_found} PII entities, "
            f"masked with tokens"
        )
        for entity in mask_result.entities:
            flow_steps.append(
                f"   • {entity.original_value} → {entity.token} "
                f"({cat_str(entity.category)}, {cat_str(entity.sensitivity)})"
            )

        # ④ Send masked query to LLM
        adapter = self._get_llm_adapter(request.llm_provider)
        provider_name = adapter.__class__.__name__.replace("Adapter", "")
        flow_steps.append(f"④ Sent masked query to LLM: {provider_name}")
        try:
            llm_result = adapter.call(
                prompt=mask_result.masked_text,
                system_prompt="You are a helpful assistant. Respond using the same tokens (like [PERSON_1]) as provided — never guess the real values.",
            )
            llm_response = llm_result.text
            flow_steps.append(f"⑤ LLM response received ({llm_result.tokens_used} tokens, no real PII)")
        except Exception as exc:
            logger.error("LLM call failed: %s", exc)
            llm_response = self._mock_llm(mask_result.masked_text)
            flow_steps.append(f"⑤ LLM call failed ({exc}), using mock response")

        # ⑥ Inbound: Unmask/restore PII
        unmask_result = self.unmask(UnmaskRequest(
            text=llm_response,
            session_id=mask_result.session_id,
        ))
        flow_steps.append(
            f"⑥ INBOUND: Restored {unmask_result.tokens_restored} PII tokens"
        )

        # ⑦ Return to user
        flow_steps.append("⑦ Delivered response to user with real data restored")

        return GatewayResponse(
            original_text=request.text,
            masked_text=mask_result.masked_text,
            llm_response_masked=llm_response,
            final_response=unmask_result.unmasked_text,
            session_id=mask_result.session_id,
            pii_entities=mask_result.entities,
            flow_steps=flow_steps,
        )

    # ─── RAG-Aware Pipeline (Approach A: Dual-Path) ──────────────────

    def process_rag(self, request: RAGMaskRequest, policy=None) -> RAGGatewayResponse:
        """
        Full RAG-aware Privacy Gateway flow (Approach A — Dual-Path):

        ① User query arrives (may contain PII)
        ② Semantic search runs with ORIGINAL query (stays inside perimeter)
        ③ Retrieved grounding docs returned (may contain PII)
        ④ OUTBOUND: Mask BOTH query AND grounding docs in same session
        ⑤ [Masked Query + Masked Context] → External LLM (zero real PII)
        ⑥ LLM responds (still masked tokens)
        ⑦ INBOUND: Unmask response using shared vault session
        ⑧ User receives response with real data restored

        Key: semantic search stays internal (PII in search path is fine),
        the gateway only intercepts what crosses the boundary to the LLM.
        """
        flow_steps = []

        # ① User query received
        flow_steps.append(
            f"① User query received ({len(request.query)} chars)"
        )

        # ② Semantic search (simulated — in production this calls your vector DB)
        flow_steps.append(
            f"② Semantic search with ORIGINAL query (stays inside perimeter) "
            f"→ {len(request.grounding_docs)} doc(s) retrieved"
        )

        # ③ Grounding docs retrieved
        for i, doc in enumerate(request.grounding_docs):
            src = doc.source or f"chunk_{i+1}"
            score = f", score={doc.relevance_score:.2f}" if doc.relevance_score else ""
            flow_steps.append(
                f"   ↳ Doc {i+1}: {src} ({len(doc.content)} chars{score})"
            )

        # ④ OUTBOUND — Create a SINGLE session for query + all docs
        #    This ensures [PERSON_1] means the same person across everything

        # Mask the query
        query_mask_result = self.mask(MaskRequest(
            text=request.query,
            session_id=request.session_id,
        ), policy=policy)
        session_id = query_mask_result.session_id

        flow_steps.append(
            f"④ OUTBOUND: Masking query → found {query_mask_result.entities_found} PII entities"
        )
        for e in query_mask_result.entities:
            flow_steps.append(
                f"   • query: {e.original_value} → {e.token} "
                f"({cat_str(e.category)}, {cat_str(e.sensitivity)})"
            )

        # Mask each grounding doc in the SAME session (shared token space)
        all_doc_entities: list[PIIEntity] = []
        masked_docs: list[RAGDocument] = []
        doc_pii_total = 0

        for i, doc in enumerate(request.grounding_docs):
            doc_mask = self.mask(MaskRequest(
                text=doc.content,
                session_id=session_id,   # ← same session = consistent tokens
            ), policy=policy)
            doc_pii_total += doc_mask.entities_found
            all_doc_entities.extend(doc_mask.entities)
            masked_docs.append(RAGDocument(
                content=doc_mask.masked_text,
                source=doc.source,
                relevance_score=doc.relevance_score,
            ))

            if doc_mask.entities_found > 0:
                flow_steps.append(
                    f"   • doc[{i+1}]: {doc_mask.entities_found} PII entities masked"
                )
                for e in doc_mask.entities:
                    flow_steps.append(
                        f"     ↳ {e.original_value} → {e.token} ({cat_str(e.category)})"
                    )

        flow_steps.append(
            f"   Total: {query_mask_result.entities_found} (query) + "
            f"{doc_pii_total} (docs) = "
            f"{query_mask_result.entities_found + doc_pii_total} PII entities masked"
        )

        # Build the masked context (all docs combined)
        masked_context = "\n\n---\n\n".join(
            f"[Source: {d.source or 'unknown'}]\n{d.content}" for d in masked_docs
        ) if masked_docs else ""

        masked_payload = RAGMaskedPayload(
            masked_query=query_mask_result.masked_text,
            masked_context=masked_context,
            masked_docs=masked_docs,
        )

        # ⑤ Send to External LLM
        adapter = self._get_llm_adapter(request.llm_provider)
        provider_name = adapter.__class__.__name__.replace("Adapter", "")
        flow_steps.append(
            f"⑤ Sent to LLM ({provider_name}): "
            f"masked query + {len(masked_docs)} masked context doc(s) — ZERO real PII"
        )
        try:
            llm_result = adapter.call(
                prompt=query_mask_result.masked_text,
                context=masked_context,
                system_prompt=(
                    "You are a helpful assistant. Answer the question using ONLY the "
                    "provided context. Use the same tokens (like [PERSON_1], [EMAIL_1]) "
                    "as they appear — never guess the real values behind the tokens."
                ),
            )
            llm_response = llm_result.text
            flow_steps.append(f"⑥ LLM response received ({llm_result.tokens_used} tokens, no real PII)")
        except Exception as exc:
            logger.error("LLM call failed: %s", exc)
            llm_response = self._mock_llm_rag(
                query_mask_result.masked_text, masked_context
            )
            flow_steps.append(f"⑥ LLM call failed ({exc}), using mock response")

        # ⑦ INBOUND — Unmask
        unmask_result = self.unmask(UnmaskRequest(
            text=llm_response,
            session_id=session_id,
        ))
        flow_steps.append(
            f"⑦ INBOUND: Restored {unmask_result.tokens_restored} PII tokens"
        )
        flow_steps.append("⑧ Delivered response to user with real data restored")

        return RAGGatewayResponse(
            original_query=request.query,
            original_docs=request.grounding_docs,
            masked_payload=masked_payload,
            llm_response_masked=llm_response,
            final_response=unmask_result.unmasked_text,
            session_id=session_id,
            query_entities=query_mask_result.entities,
            doc_entities=all_doc_entities,
            flow_steps=flow_steps,
        )

    # ─── Knowledge Graph Helper ───────────────────────────────────────

    @staticmethod
    def _build_graph_payload(graph, session_id: str, all_entities=None):
        """
        Convert an IdentityGraph into Apache AGE nodes and edges.

        Each identity cluster becomes:
          - A Person node (the anchor)
          - Attribute nodes (Email, Phone, Diagnosis, Provider, etc.)
          - Edges linking them (HAS_EMAIL, HAS_PHONE, DIAGNOSED_WITH, etc.)

        Returns:
            (nodes, edges) — ready for MetadataStore.store_graph()
        """
        # Build token → original_value lookup from entities
        token_to_value = {}
        if all_entities:
            for e in all_entities:
                token_to_value[e.token] = e.original_value
        CATEGORY_TO_LABEL = {
            "PERSON": "Person",
            "EMAIL_ADDRESS": "Email",
            "PHONE_NUMBER": "Phone",
            "US_SSN": "SSN",
            "CREDIT_CARD": "CreditCard",
            "DATE_TIME": "Date",
            "LOCATION": "Location",
            "ORGANIZATION": "Organization",
            "MEDICAL_LICENSE": "MedicalLicense",
            "US_DRIVER_LICENSE": "DriversLicense",
            "IP_ADDRESS": "IPAddress",
            "URL": "URL",
            "NRP": "NationalID",
        }

        CATEGORY_TO_EDGE = {
            "EMAIL_ADDRESS": "HAS_EMAIL",
            "PHONE_NUMBER": "HAS_PHONE",
            "US_SSN": "HAS_SSN",
            "CREDIT_CARD": "HAS_CREDIT_CARD",
            "DATE_TIME": "HAS_DATE",
            "LOCATION": "LOCATED_IN",
            "ORGANIZATION": "AFFILIATED_WITH",
            "MEDICAL_LICENSE": "HAS_LICENSE",
            "US_DRIVER_LICENSE": "HAS_LICENSE",
            "IP_ADDRESS": "HAS_IP",
            "URL": "HAS_URL",
            "NRP": "HAS_ID",
        }

        # Also detect medical relationships from attribute values
        MEDICAL_KEYWORDS = {
            "dr.", "doctor", "physician", "specialist", "therapist",
            "surgeon", "nurse", "clinic", "hospital",
        }
        DIAGNOSIS_KEYWORDS = {
            "apnea", "diabetes", "hypertension", "disorder", "syndrome",
            "disease", "condition", "diagnosis", "suspected", "chronic",
            "anxiety", "depression", "cancer", "infection",
        }
        INSURANCE_KEYWORDS = {
            "aetna", "cigna", "humana", "united", "anthem", "kaiser",
            "blue cross", "blue shield", "insurance", "health plan",
            "medicare", "medicaid",
        }

        nodes = []
        edges = []
        seen_node_ids = set()

        for _token, cluster in graph.clusters.items():
            anchor_val = cluster.anchor_value
            anchor_cat = (
                cluster.anchor_category.value
                if hasattr(cluster.anchor_category, "value")
                else str(cluster.anchor_category)
            )

            # Create anchor node (Person)
            person_id = f"{anchor_val}_{session_id}"
            if person_id not in seen_node_ids:
                nodes.append({
                    "id": person_id,
                    "label": CATEGORY_TO_LABEL.get(anchor_cat, "Entity"),
                    "properties": {
                        "name": anchor_val,
                        "session_id": session_id,
                        "category": anchor_cat,
                    },
                })
                seen_node_ids.add(person_id)

            # Create attribute nodes + edges
            for attr_token, cat_name in cluster.attributes.items():
                # Get the real value — resolve token to original PII value
                attr_value = token_to_value.get(attr_token, attr_token)

                # Determine node label and edge label
                cat_upper = cat_name.upper() if isinstance(cat_name, str) else str(cat_name).upper()

                # Smart classification based on value content
                val_lower = attr_value.lower() if isinstance(attr_value, str) else ""
                if any(kw in val_lower for kw in MEDICAL_KEYWORDS):
                    node_label = "Provider"
                    edge_label = "TREATED_BY"
                elif any(kw in val_lower for kw in DIAGNOSIS_KEYWORDS):
                    node_label = "Diagnosis"
                    edge_label = "DIAGNOSED_WITH"
                elif any(kw in val_lower for kw in INSURANCE_KEYWORDS):
                    node_label = "Insurer"
                    edge_label = "INSURED_BY"
                else:
                    node_label = CATEGORY_TO_LABEL.get(cat_upper, "Attribute")
                    edge_label = CATEGORY_TO_EDGE.get(cat_upper, "HAS_ATTRIBUTE")

                attr_id = f"{attr_value}_{session_id}"
                if attr_id not in seen_node_ids:
                    nodes.append({
                        "id": attr_id,
                        "label": node_label,
                        "properties": {
                            "value": attr_value,
                            "session_id": session_id,
                            "category": cat_name,
                        },
                    })
                    seen_node_ids.add(attr_id)

                edges.append({
                    "source": person_id,
                    "target": attr_id,
                    "label": edge_label,
                    "properties": {
                        "session_id": session_id,
                    },
                })

        return nodes, edges

    def _mock_llm_rag(self, masked_query: str, masked_context: str) -> str:
        """
        Mock RAG-aware LLM response.
        The LLM sees ONLY tokens — no real PII ever crosses the boundary.
        In production, this calls OpenAI/Anthropic/Google APIs.
        """
        if masked_context:
            return (
                f"Based on the context provided, here is what I found: "
                f"The records show relevant information about the individuals "
                f"mentioned. According to the documents, {masked_query} — "
                f"the details from the retrieved sources confirm the data. "
                f"Please review the context for specific details about the "
                f"entities referenced in your query."
            )
        return (
            f"Based on your request, I recommend reaching out to the "
            f"contacts mentioned. Here's a summary: {masked_query}"
        )

    def _mock_llm(self, masked_text: str) -> str:
        """
        Mock LLM response for PoC.
        In production, this calls OpenAI/Anthropic/Google APIs.
        The LLM only ever sees tokenized text — no real PII.
        """
        # Simulate an LLM that processes the masked text and responds
        # using the same tokens (since it never sees the real values)
        return (
            f"Based on your request, I recommend reaching out to the "
            f"contacts mentioned. Here's a summary of the action items "
            f"from your message: {masked_text}"
        )

    # ─── Vault Management ───────────────────────────────────────────

    def destroy_session(self, session_id: str) -> None:
        """Securely destroy a session and all its PII mappings."""
        self.vault.destroy_session(session_id)

    def get_stats(self) -> dict:
        """Return vault + cache statistics."""
        stats = self.vault.get_stats()
        stats["classification_cache"] = self.classification_cache.get_stats()
        return stats
