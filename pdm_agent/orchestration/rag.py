"""
RAG-enriched explanation (§4.9) [v2].

Retrieves from the Kinesis knowledge graph (Neo4j + Qdrant Graph RAG):
  - Similar past failures
  - This asset's maintenance history
  - Relevant manual sections

So the LLM output is: "elevated BPFO on Mill-3 DE motor bearing, trending 3 weeks,
matches 6 of 9 prior outer-race cases; inspect at next changeover" — not a bare score.

This module is a thin wrapper that reuses Kinesis's existing RAG infrastructure.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)


class RAGEnricher:
    """
    Fetches relevant context for a prediction from the knowledge graph.
    Falls back gracefully when Neo4j / Qdrant are unavailable.
    """

    def __init__(
        self,
        neo4j_uri: str = "bolt://localhost:7687",
        neo4j_user: str = "neo4j",
        neo4j_password: str = "",
        qdrant_url: str = "http://localhost:6333",
        top_k: int = 5,
    ) -> None:
        self._neo4j_uri = neo4j_uri
        self._neo4j_user = neo4j_user
        self._neo4j_password = neo4j_password
        self._qdrant_url = qdrant_url
        self._top_k = top_k
        self._neo4j_driver = None
        self._qdrant_client = None

    def _get_neo4j(self):
        if self._neo4j_driver is None:
            try:
                from neo4j import GraphDatabase  # type: ignore
                self._neo4j_driver = GraphDatabase.driver(
                    self._neo4j_uri,
                    auth=(self._neo4j_user, self._neo4j_password),
                )
            except ImportError:
                log.warning("neo4j-python-driver not installed. Graph context unavailable.")
            except Exception as exc:
                log.warning("Neo4j connection failed: %s", exc)
        return self._neo4j_driver

    def _get_qdrant(self):
        if self._qdrant_client is None:
            try:
                from qdrant_client import QdrantClient  # type: ignore
                self._qdrant_client = QdrantClient(url=self._qdrant_url)
            except ImportError:
                log.warning("qdrant-client not installed. Vector context unavailable.")
            except Exception as exc:
                log.warning("Qdrant connection failed: %s", exc)
        return self._qdrant_client

    def fetch_context(
        self,
        machine_id: str,
        equipment_class: str,
        fault_modes: List[str],
        prediction_value: float,
    ) -> Dict[str, Any]:
        """
        Returns a context dict that the LLM can use to enrich its recommendation.
        Never raises — returns empty context on any connectivity failure.
        """
        context: Dict[str, Any] = {
            "similar_past_failures": [],
            "asset_maintenance_history": [],
            "relevant_manual_sections": [],
        }

        # 1. Past failures via Neo4j
        try:
            driver = self._get_neo4j()
            if driver:
                with driver.session() as session:
                    result = session.run(
                        """
                        MATCH (a:Asset {id: $machine_id})-[:HAD_FAILURE]->(f:Failure)
                        WHERE f.failure_mode IN $fault_modes
                        RETURN f.event_time AS event_time, f.failure_mode AS mode,
                               f.lead_time_days AS lead_days, f.resolution AS resolution
                        ORDER BY f.event_time DESC LIMIT $k
                        """,
                        machine_id=machine_id,
                        fault_modes=fault_modes,
                        k=self._top_k,
                    )
                    context["similar_past_failures"] = [
                        {
                            "event_time": str(r["event_time"]),
                            "mode": r["mode"],
                            "lead_days": r["lead_days"],
                            "resolution": r["resolution"],
                        }
                        for r in result
                    ]
        except Exception as exc:
            log.debug("Neo4j query failed: %s", exc)

        # 2. Maintenance history
        try:
            driver = self._get_neo4j()
            if driver:
                with driver.session() as session:
                    result = session.run(
                        """
                        MATCH (a:Asset {id: $machine_id})-[:HAD_MAINTENANCE]->(m:Maintenance)
                        RETURN m.date AS date, m.type AS type, m.parts AS parts
                        ORDER BY m.date DESC LIMIT $k
                        """,
                        machine_id=machine_id,
                        k=self._top_k,
                    )
                    context["asset_maintenance_history"] = [
                        {"date": str(r["date"]), "type": r["type"], "parts": r["parts"]}
                        for r in result
                    ]
        except Exception as exc:
            log.debug("Neo4j maintenance query failed: %s", exc)

        # 3. Manual sections via Qdrant semantic search
        try:
            qdrant = self._get_qdrant()
            if qdrant:
                query_text = f"{equipment_class} {' '.join(fault_modes)} maintenance"
                results = qdrant.search(
                    collection_name="equipment_manuals",
                    query_vector=self._embed(query_text),
                    limit=self._top_k,
                )
                context["relevant_manual_sections"] = [
                    {
                        "section": r.payload.get("section", ""),
                        "text": r.payload.get("text", "")[:300],
                        "score": r.score,
                    }
                    for r in results
                ]
        except Exception as exc:
            log.debug("Qdrant query failed: %s", exc)

        return context

    def _embed(self, text: str) -> List[float]:
        """Simple embedding via LiteLLM — swap for a dedicated embedding model."""
        try:
            import litellm  # type: ignore
            resp = litellm.embedding(model="text-embedding-3-small", input=[text])
            return resp.data[0]["embedding"]
        except Exception:
            # Return zero vector as fallback (Qdrant will return low-scoring results)
            return [0.0] * 1536
