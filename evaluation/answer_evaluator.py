

import re


class AnswerEvaluator:

    UNSUPPORTED_CLAIM_PATTERNS = {
        "account_suspension": [
            r"\bsuspend(?:ed|sion)?\b",
            r"\baccount will be suspended\b",
            r"\bservice will be suspended\b"
        ],
        "account_cancellation": [
            r"\bcancel(?:led|lation)?\b",
            r"\baccount will be cancelled\b"
        ],
        "account_blocking": [
            r"\bblock(?:ed|ing)?\b",
            r"\baccount will be blocked\b"
        ],
        "invented_price": [
            r"\bcosts?\b",
            r"\bprice\b",
            r"\bmonthly fee\b"
        ],
        "invented_fee": [
            r"\bfee is\b",
            r"\bcharge is\b",
            r"\bpenalty is\b"
        ]
    }

    def evaluate_answer(
        self,
        answer: str,
        context: str
    ) -> dict:

        answer = answer.strip()
        context = context.strip()

        if not answer:
            return {
                "has_answer": False,
                "grounded": False,
                "faithfulness": 0.0,
                "unsupported_numbers": [],
                "unsupported_claims": [],
                "passed": False
            }

        if not context:
            return {
                "has_answer": True,
                "grounded": False,
                "faithfulness": 0.0,
                "numbers_supported": False,
                "unsupported_numbers": [],
                "unsupported_claims": [
                    "No supporting context available"
                ],
                "passed": False
            }

        # 1. Calculate lexical overlap
        answer_words = set(
            re.findall(r"\b\w+\b", answer.lower())
        )

        context_words = set(
            re.findall(r"\b\w+\b", context.lower())
        )

        supported_words = answer_words.intersection(
            context_words
        )

        faithfulness = (
            len(supported_words) / len(answer_words)
            if answer_words else 0.0
        )

        # 2. Validate numeric values
        answer_numbers = set(
            re.findall(r"\b\d+(?:[.,]\d+)?\b", answer)
        )

        context_numbers = set(
            re.findall(r"\b\d+(?:[.,]\d+)?\b", context)
        )

        unsupported_numbers = answer_numbers - context_numbers

        numbers_supported = len(unsupported_numbers) == 0

        # 3. Detect unsupported claim patterns
        unsupported_claims = []

        for claim_type, patterns in (
            self.UNSUPPORTED_CLAIM_PATTERNS.items()
        ):

            answer_has_claim = any(
                re.search(pattern, answer.lower())
                for pattern in patterns
            )

            context_supports_claim = any(
                re.search(pattern, context.lower())
                for pattern in patterns
            )

            if answer_has_claim and not context_supports_claim:
                unsupported_claims.append(claim_type)

        # 4. Final grounding decision
        grounded = (
            faithfulness >= 0.5
            and numbers_supported
            and not unsupported_claims
        )

        return {
            "has_answer": True,
            "grounded": grounded,
            "faithfulness": round(faithfulness, 2),
            "numbers_supported": numbers_supported,
            "unsupported_numbers": sorted(
                unsupported_numbers
            ),
            "unsupported_claims": unsupported_claims,
            "passed": grounded
        }
