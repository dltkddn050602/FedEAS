"""MissingOnly client.

Reuses the budgeted synthetic cache/replay protocol from DeficitPropClient.
The server sends per-class generation counts for each client.
"""

from src.client.deficit_prop import DeficitPropClient


class MissingOnlyClient(DeficitPropClient):
    config_key = "missing_only"
    log_prefix = "MissingOnly"
