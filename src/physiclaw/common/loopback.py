"""Define the loopback names and addresses accepted by host checks and proxy bypass
lists.
"""

# In NO_PROXY append order (pinned by tests). `[server] host = "::1"`
# is a supported bind, so IPv6 is not optional.
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")

LOOPBACK_IPS = frozenset(LOOPBACK_HOSTS) - {"localhost"}

LOOPBACK_HOST_HEADERS = frozenset(LOOPBACK_HOSTS) | {"[::1]"}
