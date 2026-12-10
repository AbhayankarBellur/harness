"""Harness Lab P1 Model Gateway package."""

from .errors import (
    BudgetExceededError,
    ClassificationError,
    ErrorCategory,
    GatewayError,
    ProviderExecutionError,
    RoutingError,
    classify_provider_exception,
    redact_gateway_secrets,
    should_mark_unhealthy,
)
from .gateway import GatewayAgentResult, ModelGateway
from .observability import (
    GatewayCallbackHandler,
    GatewayExecutionRecord,
    GenerationBudget,
)
from .providers import (
    BaseModelProvider,
    LocalVLLMProvider,
    OpenRouterProvider,
    ProviderHealthReport,
    ProviderRegistry,
)
from .registry import (
    HealthStatus,
    ModelPricing,
    ModelRegistry,
    ModelSpec,
    ToolCallingStatus,
    build_default_registry,
)
from .routing import (
    DeterministicRouter,
    HybridRouter,
    RoutingDecision,
    RoutingStrategy,
    SemanticClassification,
    SemanticClassifier,
    SemanticRouter,
    TaskRequirements,
    evaluate_eligibility,
)

__all__ = [
    "BaseModelProvider",
    "BudgetExceededError",
    "ClassificationError",
    "DeterministicRouter",
    "ErrorCategory",
    "GatewayAgentResult",
    "GatewayCallbackHandler",
    "GatewayError",
    "GatewayExecutionRecord",
    "GenerationBudget",
    "HealthStatus",
    "HybridRouter",
    "LocalVLLMProvider",
    "ModelGateway",
    "ModelPricing",
    "ModelRegistry",
    "ModelSpec",
    "OpenRouterProvider",
    "ProviderExecutionError",
    "ProviderHealthReport",
    "ProviderRegistry",
    "RoutingDecision",
    "RoutingError",
    "RoutingStrategy",
    "SemanticClassification",
    "SemanticClassifier",
    "SemanticRouter",
    "TaskRequirements",
    "ToolCallingStatus",
    "build_default_registry",
    "classify_provider_exception",
    "evaluate_eligibility",
    "redact_gateway_secrets",
    "should_mark_unhealthy",
]
