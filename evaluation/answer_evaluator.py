
import re


class AnswerEvaluator:
    """
    Evaluates answer grounding using rule-based heuristics.
    """

    STOPWORDS = {
        "the", "a", "an", "is", "are", "was", "were",
        "be", "been", "being", "to", "of", "in", "on",
        "for", "and", "or", "but", "with", "by",
        "your", "you", "my", "our", "their", "it",
        "this", "that", "these", "those"
    }

    PASS_THRESHOLD = 0.70

    UNSUPPORTED_CLAIM_PATTERNS = {
        "account_suspension": [
            r"\bsuspend(?:ed|sion|ing)?\b",
            r"\baccount will be suspended\b",
            r"\bservice will be suspended\b"
        ],
        "account_cancellation": [
            r"\bcancel(?:led|lation|ing)?\b",
            r"\baccount will be cancelled\b"
        ],
        "account_blocking": [
            r"\bblock(?:ed|ing)?\b",
            r"\baccount will be blocked\b"
        ],
        "invented_price": [
            r"\bmonthly price\b",
            r"\bprice is\b",
            r"\bcosts? \d+",
            r"\b\d+ dollars?\b",
            r"\bmonthly fee\b"
        ],
        "invented_fee": [
            r"\bfee is\b",
            r"\bcharge is\b",
            r"\bpenalty is\b",
            r"\blate payment fee of\b"
        ],
        "unsupported_relative_date": [
            r"\btomorrow\b",
            r"\byesterday\b",
            r"\btoday\b",
            r"\bnext week\b",
            r"\bnext month\b",
            r"\bin \d+ days?\b"
        ]
    }

    def _extract_words(self, text: str) -> set[str]:
        words = re.findall(r"\b\w+\b", text.lower())

        return {
            word for word in words
            if word not in self.STOPWORDS
        }

    def _extract_numbers(self, text: str) -> set[str]:
        return set(
            re.findall(r"\b\d+(?:[.,]\d+)?\b", text)
        )

    def _detect_unsupported_claims(
        self,
        answer: str,
        context: str
    ) -> list[str]:

        unsupported_claims = []

        for claim_type, patterns in (
            self.UNSUPPORTED_CLAIM_PATTERNS.items()
        ):

            answer_contains_claim = any(
                re.search(pattern, answer, re.IGNORECASE)
                for pattern in patterns
            )

            context_contains_claim = any(
                re.search(pattern, context, re.IGNORECASE)
                for pattern in patterns
            )

            if answer_contains_claim and not context_contains_claim:
                unsupported_claims.append(claim_type)

        return unsupported_claims

    def _build_result(
        self,
        has_answer: bool,
        grounded: bool,
        faithfulness: float,
        numbers_supported: bool,
        unsupported_numbers: list[str],
        unsupported_claims: list[str]
    ) -> dict:

        reasons = []

        if not has_answer:
            reasons.append("The answer is empty.")

        if not numbers_supported:
            reasons.append("The answer contains unsupported numbers.")

        if unsupported_claims:
            reasons.extend(
                f"Unsupported claim detected: {claim}"
                for claim in unsupported_claims
            )

        if has_answer and not grounded and not reasons:
            reasons.append(
                "The heuristic evaluator could not establish "
                "sufficient grounding."
            )

        if not has_answer or not numbers_supported or unsupported_claims:
            status = "FAIL"

        elif faithfulness >= self.PASS_THRESHOLD:
            status = "PASS"

        else:
            status = "UNCERTAIN"

        return {
            "has_answer": has_answer,
            "grounded": grounded,
            "faithfulness": round(faithfulness, 2),
            "numbers_supported": numbers_supported,
            "unsupported_numbers": sorted(unsupported_numbers),
            "unsupported_claims": unsupported_claims,
            "status": status,
            "score": round(faithfulness, 2),
            "reasons": reasons,
            "passed": grounded
        }

    def evaluate_answer(
        self,
        answer: str,
        context: str
    ) -> dict:

        answer = answer.strip()
        context = context.strip()

        if not answer:
            return self._build_result(
                has_answer=False,
                grounded=False,
                faithfulness=0.0,
                numbers_supported=False,
                unsupported_numbers=[],
                unsupported_claims=[]
            )

        if not context:
            return self._build_result(
                has_answer=True,
                grounded=False,
                faithfulness=0.0,
                numbers_supported=False,
                unsupported_numbers=[],
                unsupported_claims=[
                    "No supporting context available"
                ]
            )

        # 1. Calculate content-word overlap.
        answer_words = self._extract_words(answer)
        context_words = self._extract_words(context)

        supported_words = answer_words.intersection(
            context_words
        )

        faithfulness = (
            len(supported_words) / len(answer_words)
            if answer_words else 0.0
        )

        # 2. Validate numeric values.
        answer_numbers = self._extract_numbers(answer)
        context_numbers = self._extract_numbers(context)

        unsupported_numbers = answer_numbers - context_numbers

        numbers_supported = len(unsupported_numbers) == 0

        # 3. Detect unsupported claims.
        unsupported_claims = self._detect_unsupported_claims(
            answer,
            context
        )

        # 4. Preserve the original grounding rule.
        grounded = (
            faithfulness >= 0.5
            and numbers_supported
            and not unsupported_claims
        )

        return self._build_result(
            has_answer=True,
            grounded=grounded,
            faithfulness=faithfulness,
            numbers_supported=numbers_supported,
            unsupported_numbers=list(unsupported_numbers),
            unsupported_claims=unsupported_claims
        )
