"""GPU-ordered tickets for layer-owned attention requests."""

from sglang.kernels.jit.utils import cache_once, load_jit


@cache_once
def _module():
    return load_jit(
        "layer_owner_mailbox",
        cuda_files=["communication/owner_mailbox.cuh"],
        cuda_wrappers=[
            ("submit", "OwnerMailbox::submit"),
            ("submit_kv", "OwnerMailbox::submit_kv"),
            ("wait", "OwnerMailbox::wait"),
            ("wait_delay", "OwnerMailbox::wait_delay"),
            ("reply", "OwnerMailbox::reply"),
            ("signal", "OwnerMailbox::signal"),
            ("observe", "OwnerMailbox::observe"),
            ("publish_pages", "OwnerMailbox::publish_pages"),
        ],
    )


def warmup_owner_mailbox():
    """Load the SM100 mailbox kernels before model or owner graph capture."""
    _module()


def owner_mailbox_submit(q, slot, flags):
    """Copy Q into its peer-visible slot and release a new request ticket."""
    _module().submit(q, slot, flags)


def owner_mailbox_submit_kv(q, slot, k, v, cache_k, cache_v, indices, flags):
    """Commit one new BF16 row per request on its owner and release Q."""
    _module().submit_kv(q, slot, k, v, cache_k, cache_v, indices, flags)


def owner_mailbox_wait(flags, request: bool, timeout_ns: int):
    """Acquire a request or its matching reply, with a device-side timeout."""
    _module().wait(flags, request, timeout_ns)


def owner_mailbox_observe(progress, target, timeout_ns):
    """Wait for the preceding remote layer's publication of this step's ticket."""
    _module().observe(progress,target,timeout_ns)


def owner_mailbox_reply(flags):
    """Release the current output after the owner stream has written it."""
    _module().reply(flags)


def owner_mailbox_publish_pages(
    table, requests, lengths, blocks, published_lengths, context, page
):
    """Publish aligned physical page IDs and token lengths for the current batch."""
    _module().publish_pages(
        table, requests, lengths, blocks, published_lengths, context, page
    )
