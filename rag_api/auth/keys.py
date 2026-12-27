"""Static API keys for machines and trusted backends."""

import hmac


def validate_api_key(key: str, valid_keys: list[str]) -> bool:
    """Constant-time check of a submitted key against a list of valid keys."""
    return any(hmac.compare_digest(key.encode(), vk.encode()) for vk in valid_keys)
