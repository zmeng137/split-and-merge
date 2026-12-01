"""Extra preflight fields for the existing frozen rank-entry wrapper."""

import socket

from core_memory import sample


def domain_fields():
    return dict(kernel_hostname=socket.gethostname(), memory_domains=sample())
