"""Stripe provider: NOT IMPLEMENTED. This file is the whole plug-in point.

The project runs on SimulatedProvider so it needs no account or API key. To
switch to Stripe test mode later, implement `refund` below, add `stripe` to the
dependencies, and set RG_PAYMENT_PROVIDER=stripe and RG_STRIPE_API_KEY. The
executor does not change.

Implementation sketch:

    import stripe

    def refund(self, *, charge_id, amount_cents, currency, idempotency_key, metadata=None):
        try:
            r = stripe.Refund.create(
                payment_intent=charge_id,          # Order.payment_ref holds the PaymentIntent id
                amount=amount_cents,               # Stripe also uses integer minor units
                metadata={**(metadata or {}), "idempotency_key": idempotency_key},
                idempotency_key=idempotency_key,   # Stripe enforces this for 24 hours
                api_key=self.api_key,
            )
        except stripe.error.APIConnectionError as e:   # includes timeouts: outcome unknown
            raise ProviderTimeout(str(e), code="timeout") from e
        except stripe.error.RateLimitError as e:
            raise ProviderUnavailable(str(e), code="rate_limited") from e
        except stripe.error.APIError as e:             # 5xx on Stripe's side
            raise ProviderUnavailable(str(e), code="server_error") from e
        except stripe.error.IdempotencyError as e:     # key reused with different params
            raise ProviderDeclined(str(e), code="idempotency_key_reused") from e
        except stripe.error.InvalidRequestError as e:  # e.g. amount exceeds charge
            raise ProviderDeclined(str(e), code=e.code or "invalid_request") from e
        if r.status == "failed":
            raise ProviderDeclined(r.failure_reason or "refund failed", code="refund_failed")
        return ProviderRefundResult(r.id, charge_id, r.amount, r.currency, r.status)

Things to handle that the simulator does not model:
- Stripe refunds can be "pending" and fail asynchronously. Listen for the
  `refund.updated` / `charge.refund.updated` webhooks and move the refund to
  `failed` if Stripe later reports failure.
- Stripe only keeps idempotency keys for 24 hours. Our key is deterministic
  (refund-<id>), and the executor never re-sends a refund that is already
  `executed`, but a refund stuck in retries for over a day should be
  reconciled against Stripe (list refunds by metadata.refund_id) before retrying.
"""

from __future__ import annotations

from app.payments.base import PaymentProvider, ProviderRefundResult


class StripeProvider(PaymentProvider):
    name = "stripe"

    def __init__(self, api_key: str):
        self.api_key = api_key

    def refund(
        self,
        *,
        charge_id: str,
        amount_cents: int,
        currency: str,
        idempotency_key: str,
        metadata: dict | None = None,
    ) -> ProviderRefundResult:
        raise NotImplementedError("StripeProvider is a stub. See the module docstring.")

    def find_refund(self, idempotency_key: str) -> ProviderRefundResult | None:
        # Sketch: stripe.Refund.list(payment_intent=...) and match metadata["idempotency_key"],
        # which refund() should set. Map errors as in refund().
        raise NotImplementedError("StripeProvider is a stub. See the module docstring.")
