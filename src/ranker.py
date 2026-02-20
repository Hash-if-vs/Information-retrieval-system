"""Re-ranking and analytics for ChromaDB retrieval results."""


class Ranker:
    """Scores, sorts, and analyses a list of raw retrieval results.

    Takes the cosine-distance dicts produced by ``QueryEngine.retrieve()`` and
    applies keyword and recency boosts to produce a final 0-100 relevance score.
    Also provides analytics aggregations used by the Streamlit UI.
    """

    def rerank(self, results: list[dict], query: str) -> list[dict]:
        """Apply boosts to raw results and return them sorted by relevance.

        Each result dict is extended with ``base_score``, ``keyword_boost``,
        ``recency_boost``, ``relevance_score``, ``score_label``, and
        ``score_class`` keys.

        Args:
            results: Raw result dicts from ``QueryEngine.retrieve()``, each
                containing at minimum ``distance``, ``title``, and ``year``.
            query: The search query used to compute keyword overlap.

        Returns:
            The same dicts, enriched with scoring fields and sorted descending
            by ``relevance_score``.
        """
        query_terms = [t for t in query.lower().split() if len(t) > 2]
        ranked = []
        for r in results:
            base = self._cosine_to_relevance(r.get("distance", 2.0))
            kb = self._keyword_boost(r.get("title", ""), query_terms)
            rb = self._recency_boost(r.get("year", ""))
            final = min(99.9, base + kb + rb)
            label, css_class = self._score_label(final)
            ranked.append({
                **r,
                "base_score": round(base, 2),
                "keyword_boost": kb,
                "recency_boost": rb,
                "relevance_score": round(final, 2),
                "score_label": label,
                "score_class": css_class,
            })
        ranked.sort(key=lambda x: x["relevance_score"], reverse=True)
        return ranked

    def avg_relevance(self, results: list[dict]) -> float:
        """Return the mean ``relevance_score`` across all results.

        Args:
            results: Ranked result dicts (output of ``rerank``).

        Returns:
            Mean relevance score rounded to one decimal place, or ``0.0`` if
            ``results`` is empty.
        """
        if not results:
            return 0.0
        return round(sum(r.get("relevance_score", 0.0) for r in results) / len(results), 1)

    def category_distribution(self, results: list[dict]) -> dict[str, int]:
        """Count papers per arXiv CS sub-category across all results.

        Args:
            results: Ranked result dicts, each with a space-separated
                ``categories`` string.

        Returns:
            Dict mapping sub-category (e.g. ``"cs.LG"``) to paper count,
            sorted descending by count.
        """
        counts: dict[str, int] = {}
        for r in results:
            for cat in r.get("categories", "").split():
                if cat.startswith("cs."):
                    counts[cat] = counts.get(cat, 0) + 1
        return dict(sorted(counts.items(), key=lambda x: -x[1]))

    def year_distribution(self, results: list[dict]) -> dict[str, int]:
        """Count papers per publication year across all results.

        Args:
            results: Ranked result dicts, each with a ``year`` string.

        Returns:
            Dict mapping year string to paper count, sorted ascending by year.
        """
        counts: dict[str, int] = {}
        for r in results:
            y = r.get("year", "Unknown") or "Unknown"
            counts[y] = counts.get(y, 0) + 1
        return dict(sorted(counts.items()))

    @staticmethod
    def _cosine_to_relevance(distance: float) -> float:
        """Map a ChromaDB cosine distance [0, 2] to a relevance score [0, 100].

        Args:
            distance: Cosine distance where 0 is identical and 2 is opposite.

        Returns:
            Relevance percentage clamped to [0, 100].
        """
        return max(0.0, min(100.0, (1.0 - distance / 2.0) * 100.0))

    @staticmethod
    def _keyword_boost(title: str, query_terms: list[str]) -> float:
        """Award up to +5 points when query tokens appear in the paper title.

        Args:
            title: The paper title to search within.
            query_terms: Lowercase tokens from the search query (length > 2).

        Returns:
            Boost value in [0.0, 5.0], proportional to token hit rate.
        """
        if not query_terms:
            return 0.0
        hits = sum(1 for t in query_terms if t in title.lower())
        return round((hits / len(query_terms)) * 5.0, 2)

    @staticmethod
    def _recency_boost(year: str) -> float:
        """Award a small recency bonus based on publication year.

        Args:
            year: Publication year as a string (e.g. ``"2023"``).

        Returns:
            ``2.0`` for 2022+, ``1.0`` for 2020–2021, ``0.0`` otherwise.
        """
        try:
            y = int(year)
        except (ValueError, TypeError):
            return 0.0
        if y >= 2022:
            return 2.0
        if y >= 2020:
            return 1.0
        return 0.0

    @staticmethod
    def _score_label(score: float) -> tuple[str, str]:
        """Map a numeric relevance score to a human label and CSS class name.

        Args:
            score: Relevance score in [0, 100].

        Returns:
            A ``(label, css_class)`` tuple for use in the Streamlit UI.
        """
        if score >= 80:
            return "Excellent", "score-excellent"
        if score >= 65:
            return "High", "score-high"
        if score >= 50:
            return "Good", "score-good"
        if score >= 35:
            return "Fair", "score-fair"
        return "Low", "score-low"
