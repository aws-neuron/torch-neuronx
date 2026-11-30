import os
import socket


def get_free_port():
    """Return an available ephemeral TCP port number.

    Returns:
        str: Port number selected by the operating system.
    """
    sock = socket.socket()
    sock.bind(("", 0))
    port = sock.getsockname()[1]
    sock.close()
    return str(port)


def host_id():
    """Return an identifier that is the same for all processes on one machine.

    Returns:
        str: The kernel boot ID, or the host name when the boot ID is not available.
            Containers on one machine share the boot ID, so they also share the ID.
    """
    try:
        with open("/proc/sys/kernel/random/boot_id") as f:
            return f.read().strip()
    except OSError:
        return socket.gethostname()


def local_agent_id():
    """Return an identifier that is the same for the local ranks of one launcher agent.

    Returns:
        str: :func:`host_id` plus ``GROUP_RANK`` (the torchrun node rank), or plus the
            host name when ``GROUP_RANK`` is not set. Two agents of one job on one
            machine, for example two pods on one node, get different IDs.
    """
    return f"{host_id()}/{os.environ.get('GROUP_RANK', socket.gethostname())}"
