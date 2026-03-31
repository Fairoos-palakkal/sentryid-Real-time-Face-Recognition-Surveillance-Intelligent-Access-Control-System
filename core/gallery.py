"""
SentryID Embedding Gallery — FAISS Vector Search
==================================================
Manages the identity gallery (face embeddings + labels) with FAISS
IndexFlatIP for fast cosine similarity lookup. Embeddings are
L2-normalized, so inner product equals cosine similarity.

Usage:
    gallery = EmbeddingGallery("data/gallery")
    gallery.add_person("Alice", [emb1, emb2, emb3])
    name, score = gallery.search(query_embedding)
"""

import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("sentryid.gallery")

# Similarity threshold: above this = match, below = Unknown
DEFAULT_SIMILARITY_THRESHOLD = 0.65


# ── Data Classes ─────────────────────────────────────────────────────────────
@dataclass
class GalleryEntry:
    """A registered person in the gallery."""
    name: str
    person_id: str = ""
    embedding: np.ndarray = field(default=None, repr=False)  # (512,) averaged
    num_samples: int = 0
    enrolled_at: str = ""


@dataclass
class SearchResult:
    """Result of a gallery search."""
    identity: str
    similarity: float
    is_match: bool              # True if similarity > threshold
    person_id: str = ""
    search_ms: float = 0.0


@dataclass
class GalleryStats:
    """Gallery usage statistics."""
    total_persons: int = 0
    total_searches: int = 0
    total_matches: int = 0
    total_unknowns: int = 0
    avg_search_ms: float = 0.0
    _search_times: list = field(default_factory=list, repr=False)

    def record_search(self, search_ms: float, matched: bool) -> None:
        self._search_times.append(search_ms)
        if len(self._search_times) > 100:
            self._search_times = self._search_times[-100:]
        self.avg_search_ms = sum(self._search_times) / len(self._search_times)
        self.total_searches += 1
        if matched:
            self.total_matches += 1
        else:
            self.total_unknowns += 1


# ── Embedding Gallery ────────────────────────────────────────────────────────
class EmbeddingGallery:
    """
    Face embedding gallery backed by FAISS IndexFlatIP.

    Stores L2-normalized 512-d embeddings indexed by person name.
    Search returns the nearest identity by cosine similarity
    (equivalent to inner product after L2 normalization).

    Parameters
    ----------
    gallery_dir : str or Path
        Directory to store/load gallery files (gallery.npz, labels.json).
    similarity_threshold : float
        Minimum cosine similarity to consider a match.
    embedding_dim : int
        Dimensionality of face embeddings.
    """

    def __init__(
        self,
        gallery_dir: str = "data/gallery",
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        embedding_dim: int = 512,
    ) -> None:
        self._gallery_dir = Path(gallery_dir)
        self._gallery_dir.mkdir(parents=True, exist_ok=True)

        self._threshold = similarity_threshold
        self._embedding_dim = embedding_dim

        # Gallery data
        self._embeddings: Optional[np.ndarray] = None  # (N, 512)
        self._labels: List[str] = []                    # person names
        self._person_ids: List[str] = []                # person IDs
        self._entries: Dict[str, GalleryEntry] = {}     # name → metadata

        # FAISS index
        self._index = None

        # Stats
        self.stats = GalleryStats()

        # File paths
        self._npz_path = self._gallery_dir / "gallery.npz"
        self._labels_path = self._gallery_dir / "labels.json"

        # Load existing gallery if present
        self._load_gallery()

    # ── Gallery I/O ──────────────────────────────────────────────────────
    def _load_gallery(self) -> None:
        """Load gallery from disk if files exist."""
        if not self._npz_path.exists() or not self._labels_path.exists():
            logger.info("No existing gallery found at %s", self._gallery_dir)
            self._build_empty_index()
            return

        try:
            # Load embeddings
            data = np.load(str(self._npz_path))
            self._embeddings = data["embeddings"].astype(np.float32)

            # Load labels and metadata
            with open(self._labels_path, "r") as f:
                meta = json.load(f)

            self._labels = meta["labels"]
            self._person_ids = meta.get("person_ids", [""] * len(self._labels))
            entries = meta.get("entries", {})

            for name in self._labels:
                if name in entries:
                    e = entries[name]
                    self._entries[name] = GalleryEntry(
                        name=name,
                        person_id=e.get("person_id", ""),
                        num_samples=e.get("num_samples", 1),
                        enrolled_at=e.get("enrolled_at", ""),
                    )

            # Rebuild FAISS index
            self._build_index()

            self.stats.total_persons = len(set(self._labels))
            logger.info(
                "Gallery loaded: %d embeddings, %d persons from %s",
                len(self._embeddings), len(set(self._labels)), self._npz_path,
            )

        except Exception as e:
            logger.error("Failed to load gallery: %s", e)
            self._build_empty_index()

    def _save_gallery(self) -> None:
        """Persist gallery to disk."""
        self._gallery_dir.mkdir(parents=True, exist_ok=True)

        if self._embeddings is None or len(self._embeddings) == 0:
            logger.warning("No embeddings to save")
            return

        # Save embeddings
        np.savez_compressed(
            str(self._npz_path),
            embeddings=self._embeddings,
        )

        # Save labels and metadata
        entries_dict = {}
        for name, entry in self._entries.items():
            entries_dict[name] = {
                "person_id": entry.person_id,
                "num_samples": entry.num_samples,
                "enrolled_at": entry.enrolled_at,
            }

        meta = {
            "labels": self._labels,
            "person_ids": self._person_ids,
            "entries": entries_dict,
            "total_persons": len(set(self._labels)),
            "embedding_dim": self._embedding_dim,
        }

        with open(self._labels_path, "w") as f:
            json.dump(meta, f, indent=2)

        logger.info(
            "Gallery saved: %d embeddings, %d persons → %s",
            len(self._embeddings), len(set(self._labels)), self._npz_path,
        )

    # ── FAISS Index Management ───────────────────────────────────────────
    def _build_empty_index(self) -> None:
        """Create an empty FAISS index."""
        import faiss

        self._index = faiss.IndexFlatIP(self._embedding_dim)
        self._embeddings = np.empty((0, self._embedding_dim), dtype=np.float32)
        self._labels = []
        self._person_ids = []
        logger.debug("Empty FAISS index created (dim=%d)", self._embedding_dim)

    def _build_index(self) -> None:
        """Build FAISS index from loaded embeddings."""
        import faiss

        self._index = faiss.IndexFlatIP(self._embedding_dim)

        if self._embeddings is not None and len(self._embeddings) > 0:
            # Ensure L2 normalization
            norms = np.linalg.norm(self._embeddings, axis=1, keepdims=True)
            norms = np.maximum(norms, 1e-10)
            normalized = (self._embeddings / norms).astype(np.float32)
            self._embeddings = normalized

            self._index.add(normalized)
            logger.info(
                "FAISS index built: %d vectors, dim=%d",
                self._index.ntotal, self._embedding_dim,
            )

    def _rebuild_index(self) -> None:
        """Rebuild the FAISS index from current embeddings."""
        import faiss

        self._index = faiss.IndexFlatIP(self._embedding_dim)
        if self._embeddings is not None and len(self._embeddings) > 0:
            self._index.add(self._embeddings.astype(np.float32))

    # ── Search ───────────────────────────────────────────────────────────
    def search(
        self,
        embedding: np.ndarray,
        k: int = 1,
    ) -> SearchResult:
        """
        Search the gallery for the closest matching identity.

        Parameters
        ----------
        embedding : np.ndarray, shape (512,)
            L2-normalized query embedding.
        k : int
            Number of nearest neighbors to retrieve.

        Returns
        -------
        SearchResult
            The best match (or "Unknown" if below threshold).
        """
        t0 = time.perf_counter()

        if self._index is None or self._index.ntotal == 0:
            search_ms = (time.perf_counter() - t0) * 1000
            self.stats.record_search(search_ms, matched=False)
            return SearchResult(
                identity="Unknown",
                similarity=0.0,
                is_match=False,
                search_ms=search_ms,
            )

        # Ensure query is L2-normalized and shaped correctly
        query = embedding.astype(np.float32).reshape(1, -1)
        norm = np.linalg.norm(query)
        if norm > 0:
            query = query / norm

        # FAISS search
        similarities, indices = self._index.search(query, k)
        search_ms = (time.perf_counter() - t0) * 1000

        best_sim = float(similarities[0][0])
        best_idx = int(indices[0][0])

        if best_idx < 0 or best_idx >= len(self._labels):
            self.stats.record_search(search_ms, matched=False)
            return SearchResult(
                identity="Unknown",
                similarity=0.0,
                is_match=False,
                search_ms=search_ms,
            )

        best_name = self._labels[best_idx]
        best_pid = self._person_ids[best_idx] if best_idx < len(self._person_ids) else ""
        is_match = best_sim >= self._threshold

        self.stats.record_search(search_ms, matched=is_match)

        logger.debug(
            "Gallery search: best=%s (sim=%.3f, %s) in %.1fms",
            best_name, best_sim,
            "MATCH" if is_match else "REJECT",
            search_ms,
        )

        return SearchResult(
            identity=best_name if is_match else "Unknown",
            similarity=best_sim,
            is_match=is_match,
            person_id=best_pid if is_match else "",
            search_ms=search_ms,
        )

    def search_top_k(
        self,
        embedding: np.ndarray,
        k: int = 5,
    ) -> List[SearchResult]:
        """
        Return the top-k nearest identities.

        Parameters
        ----------
        embedding : np.ndarray, shape (512,)
        k : int

        Returns
        -------
        list of SearchResult
        """
        if self._index is None or self._index.ntotal == 0:
            return []

        query = embedding.astype(np.float32).reshape(1, -1)
        norm = np.linalg.norm(query)
        if norm > 0:
            query = query / norm

        actual_k = min(k, self._index.ntotal)
        similarities, indices = self._index.search(query, actual_k)

        results = []
        for i in range(actual_k):
            idx = int(indices[0][i])
            sim = float(similarities[0][i])
            if idx < 0 or idx >= len(self._labels):
                continue

            name = self._labels[idx]
            pid = self._person_ids[idx] if idx < len(self._person_ids) else ""
            results.append(SearchResult(
                identity=name,
                similarity=sim,
                is_match=sim >= self._threshold,
                person_id=pid,
            ))

        return results

    # ── Enrollment ───────────────────────────────────────────────────────
    def add_person(
        self,
        name: str,
        embeddings: List[np.ndarray],
        person_id: str = "",
    ) -> GalleryEntry:
        """
        Enroll a new person by averaging multiple embeddings.

        Parameters
        ----------
        name : str
            Person's display name.
        embeddings : list of np.ndarray
            List of 512-d L2-normalized embeddings (typically 3–10 samples).
        person_id : str, optional
            Unique identifier (employee/student ID).

        Returns
        -------
        GalleryEntry
            Metadata for the enrolled person.
        """
        if not embeddings:
            raise ValueError("At least one embedding is required")

        # Stack and average
        stacked = np.stack(embeddings, axis=0).astype(np.float32)
        averaged = stacked.mean(axis=0)

        # L2-normalize the averaged embedding
        norm = np.linalg.norm(averaged)
        if norm > 0:
            averaged = averaged / norm
        averaged = averaged.astype(np.float32)

        # Check for duplicate name — update if exists
        if name in self._entries:
            logger.info("Updating existing gallery entry: %s", name)
            # Find and replace the existing embedding
            indices_to_remove = [
                i for i, l in enumerate(self._labels) if l == name
            ]
            # Remove old entries
            if indices_to_remove:
                mask = np.ones(len(self._labels), dtype=bool)
                mask[indices_to_remove] = False
                self._embeddings = self._embeddings[mask]
                self._labels = [l for i, l in enumerate(self._labels) if mask[i]]
                self._person_ids = [
                    p for i, p in enumerate(self._person_ids) if mask[i]
                ]

        # Add new entry
        if self._embeddings is None or len(self._embeddings) == 0:
            self._embeddings = averaged.reshape(1, -1)
        else:
            self._embeddings = np.vstack([self._embeddings, averaged.reshape(1, -1)])

        self._labels.append(name)
        self._person_ids.append(person_id)

        entry = GalleryEntry(
            name=name,
            person_id=person_id,
            embedding=averaged,
            num_samples=len(embeddings),
            enrolled_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        self._entries[name] = entry

        # Rebuild FAISS index
        self._rebuild_index()

        # Save to disk
        self._save_gallery()

        self.stats.total_persons = len(set(self._labels))

        logger.info(
            "✓ Enrolled '%s' (ID=%s) with %d samples. Gallery: %d persons.",
            name, person_id, len(embeddings), self.stats.total_persons,
        )

        return entry

    def remove_person(self, name: str) -> bool:
        """
        Remove a person from the gallery.

        Returns True if the person was found and removed.
        """
        if name not in self._entries:
            logger.warning("Person '%s' not found in gallery", name)
            return False

        indices_to_remove = [
            i for i, l in enumerate(self._labels) if l == name
        ]

        if indices_to_remove:
            mask = np.ones(len(self._labels), dtype=bool)
            mask[indices_to_remove] = False
            self._embeddings = self._embeddings[mask]
            self._labels = [l for i, l in enumerate(self._labels) if mask[i]]
            self._person_ids = [
                p for i, p in enumerate(self._person_ids) if mask[i]
            ]

        del self._entries[name]
        self._rebuild_index()
        self._save_gallery()

        self.stats.total_persons = len(set(self._labels))
        logger.info("Removed '%s' from gallery. %d persons remain.", name, self.stats.total_persons)
        return True

    # ── Properties & Utilities ───────────────────────────────────────────
    @property
    def num_persons(self) -> int:
        return len(set(self._labels))

    @property
    def num_embeddings(self) -> int:
        return self._index.ntotal if self._index else 0

    @property
    def person_names(self) -> List[str]:
        return sorted(set(self._labels))

    @property
    def threshold(self) -> float:
        return self._threshold

    @threshold.setter
    def threshold(self, value: float) -> None:
        self._threshold = value
        logger.info("Similarity threshold updated to %.3f", value)

    def get_entry(self, name: str) -> Optional[GalleryEntry]:
        return self._entries.get(name)

    def is_empty(self) -> bool:
        return self._index is None or self._index.ntotal == 0
