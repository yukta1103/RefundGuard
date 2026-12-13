"""Payment provider interface.

The executor only ever talks to this interface. Plugging in a real provider
(see app/payments/stripe.py) means writing one class that implements `refund`
and maps the provider's errors onto the three exception types below. Nothing
in the executor changes.

Error contract, which is what the executor's retry logic depends on:

  ProviderTimeout      retryable. The outcome is UNKNOWN: the provider may have
                       processed the refund and the response was lost. Retrying
                       is only safe because the idempotency key is reused.
  ProviderUnavailable  retryable. 5xx or rate limit; the provider did not process it.
  ProviderDeclined     permanent. Retrying the same request will never succeed.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


class ProviderError(Exception):
    retryable: bool = False

    def __init__(self, message: str, code: str = "provider_error"):
        super().__init__(message)
        self.code = code


class ProviderTimeout(ProviderError):
    retryable = True


class ProviderUnavailable(ProviderError):
    retryable = True


class ProviderDeclined(ProviderError):
    retryable = False


@dataclass(frozen=True)
class ProviderRefundResult:
    provider_refund_id: str
    charge_id: str
    amount_cents: int
    currency: str
    status: str  # "succeeded"
    replayed: bool = False  # true when this idempotency key was already used


class PaymentProvider(ABC):
    """A payment API that can refund (part of) an earlier charge."""

    name: str = "abstract"

    @abstractmethod
    def refund(
        self,
        *,
        charge_id: str,
        amount_cents: int,
        currency: str,
        idempotency_key: str,
        metadata: dict | None = None,
    ) -> ProviderRefundResult:
        """Refund `amount_cents` of `charge_id`.

        Implementations MUST honor `idempotency_key`: a second call with the same
        key and the same parameters returns the original result and moves no
        money. The same key with different parameters must raise ProviderDeclined.
        """

    @abstractmethod
    def find_refund(self, idempotency_key: str) -> ProviderRefundResult | None:
        """Look up a refund by the idempotency key it was created with.

        Used for reconciliation: after retries run out on timeouts, the executor
        must know whether money actually moved before it marks a refund failed.
        Returns None only if the provider is sure no such refund exists.
        May raise ProviderTimeout / ProviderUnavailable.
        """
