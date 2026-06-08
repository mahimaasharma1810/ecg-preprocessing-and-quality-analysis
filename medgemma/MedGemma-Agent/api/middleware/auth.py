from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader
from config.settings import get_settings

settings = get_settings()

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def get_current_role(api_key: str = Security(api_key_header)) -> str:
    """Validate API key and return the role. Raises 401/403 on failure.

    When DEV_MODE=true in .env, auth is bypassed and all requests are treated
    as 'clinician'. This must never be enabled in production.
    """
    if settings.DEV_MODE:
        return "clinician"

    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key. Provide X-API-Key header.",
        )
    key_map = settings.all_valid_keys()
    role = key_map.get(api_key)
    if not role:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid API key.",
        )
    return role


def require_role(*allowed_roles: str):
    """Dependency factory — restricts endpoint to specific roles."""
    def _check(role: str = Security(get_current_role)) -> str:
        if role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{role}' is not permitted to access this endpoint.",
            )
        return role
    return _check


# Pre-built role dependencies
require_admin = require_role("admin")
require_clinician_or_above = require_role("admin", "clinician")
require_any = require_role("admin", "clinician", "readonly")
