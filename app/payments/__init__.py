"""Payment execution: provider interface, implementations, and (step 2) the executor."""

from __future__ import annotations

from app.payments.base import (
    PaymentProvider,
    ProviderDeclined,
    ProviderError,
    ProviderRefundResult,
    ProviderTimeout,
    ProviderUnavailable,
)
from app.payments.simulated import FailureConfig, SimulatedProvider


def get_provider(engine=None) -> PaymentProvider:
    """Build the provider selected by RG_PAYMENT_PROVIDER (default: simulated)."""
    from app.config import settings

    if settings.payment_provider == "simulated":
        if engine is None:
            from app.db import engine as app_engine

            engine = app_engine
        failures = FailureConfig(
            timeout_rate=settings.sim_timeout_rate,
            timeout_after_commit_rate=settings.sim_timeout_after_commit_rate,
            server_error_rate=settings.sim_server_error_rate,
            decline_rate=settings.sim_decline_rate,
            latency_ms=(0, settings.sim_latency_ms_max),
            seed=settings.sim_seed,
        )
        return SimulatedProvider(engine, failures)
    if settings.payment_provider == "stripe":
        from app.payments.stripe import StripeProvider

        if not settings.stripe_api_key:
            raise RuntimeError("RG_PAYMENT_PROVIDER=stripe requires RG_STRIPE_API_KEY")
        return StripeProvider(settings.stripe_api_key)
    raise RuntimeError(f"unknown RG_PAYMENT_PROVIDER: {settings.payment_provider!r}")


__all__ = [
    "FailureConfig",
    "PaymentProvider",
    "ProviderDeclined",
    "ProviderError",
    "ProviderRefundResult",
    "ProviderTimeout",
    "ProviderUnavailable",
    "SimulatedProvider",
    "get_provider",
]
